"""Global nonlinear finite element solver with adaptive load-stepping and c-updates."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, List, Optional
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, SuperLU

from .config import MaterialConfig, NonlinearSolverConfig
from .element import ElementData
from .kernels import assemble_fe_system_uniform, scatter_add_1d
from .mesh import FEMesh


@dataclass
class NRIterRecord:
    """Convergence metrics for a single Newton-Raphson equilibrium iteration."""

    iteration: int
    energy_norm: float   # |du^T R|
    force_norm: float    # ||R||_2 on free DOFs
    du_norm: float       # ||du||_2 on free DOFs
    tol: float           # Active convergence metric compared against tol_cr


@dataclass
class LoadStepRecord:
    """Convergence history for a single load-control step (converged or failed)."""

    c_value: float
    step_index: int
    load_ratio: float
    delta_lambda: float
    converged: bool
    distorted: bool
    nr_iters: List[NRIterRecord] = field(default_factory=list)
    final_tol: float = 0.0
    message: str = ""


@dataclass
class FEASolution:
    """Converged nonlinear FEA solution state at full load (load_factor = 1.0)."""

    u: np.ndarray            # (ndof,) converged total displacements
    F_ext: np.ndarray        # (ndof,) applied external force vector (free DOFs)
    F_int: np.ndarray        # (ndof,) internal force vector
    Kg: sparse.csc_matrix    # (ndof, ndof) global tangent stiffness matrix
    Kff_lu: SuperLU          # Reusable sparse LU factorization of Kg[free, free]
    eleF: np.ndarray         # (nele, lint, 4) deformation gradients
    eleP: np.ndarray         # (nele, lint, 4) 1st PK stresses
    eleA: np.ndarray         # (nele, lint, 4, 4) material tangents
    eleEnergy: np.ndarray    # (nele,) element strain energies
    c_vec: np.ndarray        # (nele,) final Heaviside cutoff c values
    num_c_updates: int       # Number of adaptive c-updates performed
    num_load_steps: int      # Number of converged load steps
    total_nr_iters: int = 0  # Total Newton-Raphson iterations across all steps/retries
    solve_time: float = 0.0  # Wall time for this nonlinear FEA solve [s]
    step_history: List[LoadStepRecord] = field(default_factory=list)


def _assemble_global(
    u: np.ndarray,
    mesh: FEMesh,
    elem: ElementData,
    xPhys: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    mat: MaterialConfig,
    pE: float,
    pEL: float,
):
    """Assemble global F_int and sparse CSC tangent stiffness Kg."""
    Fint_ele, K_vals, eleF, eleP, eleA, eleEnergy, distorted = assemble_fe_system_uniform(
        u,
        mesh.lm,
        xPhys,
        c_vec,
        E0_vec,
        mat.E_min,
        mat.dminL,
        mat.nu,
        pE,
        pEL,
        mat.interp_flag,
        mat.beta0,
        mat.tolj_gauss,
        elem.Bm,
        elem.dvol,
        elem.Ktl_ele,
    )
    if np.any(distorted):
        return None, None, eleF, eleP, eleA, eleEnergy, True

    F_int = scatter_add_1d(mesh.lm, Fint_ele, mesh.ndof)
    Kg = sparse.coo_matrix(
        (K_vals.ravel(), (mesh.k_rows, mesh.k_cols)),
        shape=(mesh.ndof, mesh.ndof),
    ).tocsc()
    return F_int, Kg, eleF, eleP, eleA, eleEnergy, False


def _newton_raphson_step(
    u_prev: np.ndarray,
    Pf_step: np.ndarray,
    Us_step: np.ndarray,
    mesh: FEMesh,
    elem: ElementData,
    xPhys: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    mat: MaterialConfig,
    solver_cfg: NonlinearSolverConfig,
    pE: float,
    pEL: float,
):
    """Run Newton-Raphson iterations for a single load step, recording convergence metrics."""
    free_dof = mesh.free_dof
    supp_dof = mesh.supp_dof

    u_cur = u_prev.copy()
    u_cur[supp_dof] = Us_step

    F_ext = np.zeros(mesh.ndof, dtype=np.float64)
    F_ext[free_dof] = Pf_step

    nr_records: List[NRIterRecord] = []

    F_int, Kg, eleF, eleP, eleA, eleEnergy, bad = _assemble_global(
        u_cur, mesh, elem, xPhys, c_vec, E0_vec, mat, pE, pEL
    )
    if bad:
        return False, True, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, 0, np.inf, nr_records

    R = F_int - F_ext
    fext_norm = np.linalg.norm(F_ext[free_dof])
    r0_norm = float(np.linalg.norm(R[free_dof]))
    if fext_norm > 0.0 and r0_norm / fext_norm < 1e-12:
        return True, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, 0, 0.0, nr_records

    tol = np.inf
    for it in range(1, solver_cfg.max_iter + 1):
        Kff = Kg[free_dof, :][:, free_dof]
        try:
            lu = splu(Kff, permc_spec="MMD_AT_PLUS_A")
            duf = -lu.solve(R[free_dof])
        except RuntimeError:
            nr_records.append(NRIterRecord(it, np.inf, np.inf, np.inf, np.inf))
            return False, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, np.inf, nr_records

        if not np.all(np.isfinite(duf)):
            nr_records.append(NRIterRecord(it, np.inf, np.inf, np.inf, np.inf))
            return False, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, np.inf, nr_records

        du_norm = float(np.linalg.norm(duf))
        u_cur[free_dof] += duf

        F_int, Kg, eleF, eleP, eleA, eleEnergy, bad = _assemble_global(
            u_cur, mesh, elem, xPhys, c_vec, E0_vec, mat, pE, pEL
        )
        if bad:
            nr_records.append(NRIterRecord(it, np.inf, np.inf, du_norm, np.inf))
            return False, True, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, np.inf, nr_records

        R = F_int - F_ext
        Rf = R[free_dof]
        energy_norm = float(abs(np.dot(duf, Rf)))
        force_norm = float(np.linalg.norm(Rf))
        tol = force_norm if solver_cfg.tol_rforce else energy_norm
        nr_records.append(
            NRIterRecord(
                iteration=it,
                energy_norm=energy_norm,
                force_norm=force_norm,
                du_norm=du_norm,
                tol=tol,
            )
        )

        if tol < solver_cfg.tol_cr:
            return True, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, tol, nr_records

    return False, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, solver_cfg.max_iter, tol, nr_records


def _emit_step_nr_table(
    log_fn: Optional[Callable[[str], None]],
    rec: LoadStepRecord,
) -> None:
    """Stream per-step Newton-Raphson quadratic convergence table to log_fn."""
    if log_fn is None:
        return
    log_fn(
        f"  [FEM Step {rec.step_index:3d} | Load Ratio = {rec.load_ratio:7.5f} | "
        f"dLambda = {rec.delta_lambda:7.5f} | c = {rec.c_value:.3f}]"
    )
    if rec.nr_iters:
        log_fn(
            f"    {'NR Iter':>7s}  {'Energy Norm |du.R|':>20s}  "
            f"{'Force Norm ||R||_2':>20s}  {'Disp Incr ||du||_2':>20s}"
        )
        for nr in rec.nr_iters:
            log_fn(
                f"    {nr.iteration:7d}  {nr.energy_norm:20.6E}  "
                f"{nr.force_norm:20.6E}  {nr.du_norm:20.6E}"
            )
    if rec.converged:
        log_fn(
            f"    --> CONVERGED in {len(rec.nr_iters)} NR iters "
            f"(Final Tol = {rec.final_tol:.4E})"
        )
    else:
        reason = "element inversion (det F <= tolj)" if rec.distorted else "no convergence"
        extra = f" | {rec.message}" if rec.message else ""
        log_fn(
            f"    --> FAILED ({reason}) after {len(rec.nr_iters)} NR iters "
            f"(Last Tol = {rec.final_tol:.4E}){extra}"
        )


def solve_nonlinear_fea(
    mesh: FEMesh,
    elem: ElementData,
    xPhys: np.ndarray,
    E0_vec: np.ndarray,
    mat: MaterialConfig,
    solver_cfg: NonlinearSolverConfig,
    pE: float,
    pEL: float,
    Pf_override: Optional[np.ndarray] = None,
    c_start: Optional[float] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> FEASolution:
    """Solve nonlinear hyperelastic equilibrium with adaptive load-stepping & c-updates."""
    t_solve0 = time.perf_counter()
    Pf_total = mesh.Pf if Pf_override is None else Pf_override
    Us_total = mesh.Us
    c_init = mat.c0 if c_start is None else max(mat.c0, float(c_start))
    c_vec = np.full(mesh.nele, c_init, dtype=np.float64)

    max_c_updates = solver_cfg.max_c_updates if mat.interp_flag else 0
    total_nr_iters = 0

    for c_iter in range(max_c_updates + 1):
        u_prev = np.zeros(mesh.ndof, dtype=np.float64)
        load_ratio = 0.0
        step_count = 0
        converged_all = False
        step_history: List[LoadStepRecord] = []

        if solver_cfg.scheme_type == 1:
            # Fixed-step load control
            nsteps = solver_cfg.num_fixed_steps
            ok = True
            for s in range(1, nsteps + 1):
                lf = s / float(nsteps)
                dlf = 1.0 / float(nsteps)
                ok, distorted, u_new, F_int, Kg, eleF, eleP, eleA, eleEnergy, n_it, tol, nr_recs = _newton_raphson_step(
                    u_prev, Pf_total * lf, Us_total * lf,
                    mesh, elem, xPhys, c_vec, E0_vec, mat, solver_cfg, pE, pEL,
                )
                total_nr_iters += n_it
                rec = LoadStepRecord(
                    c_value=float(c_vec[0]),
                    step_index=s,
                    load_ratio=lf,
                    delta_lambda=dlf,
                    converged=ok,
                    distorted=distorted,
                    nr_iters=nr_recs,
                    final_tol=tol,
                )
                step_history.append(rec)
                _emit_step_nr_table(log_fn, rec)
                if not ok:
                    break
                u_prev = u_new
                step_count = s
            converged_all = ok
        else:
            # Variable-step adaptive load control (Scheme 2)
            incr = solver_cfg.ini_incr
            min_incr = solver_cfg.min_incr
            max_incr = solver_cfg.max_incr
            iter_d = solver_cfg.iter_d
            iter_buf = solver_cfg.iter_buffer
            incr_fac = solver_cfg.incr_factor

            while True:
                lf = min(1.0, load_ratio + incr)
                dlf = lf - load_ratio
                ok, distorted, u_new, F_int, Kg, eleF, eleP, eleA, eleEnergy, n_it, tol, nr_recs = _newton_raphson_step(
                    u_prev, Pf_total * lf, Us_total * lf,
                    mesh, elem, xPhys, c_vec, E0_vec, mat, solver_cfg, pE, pEL,
                )
                total_nr_iters += n_it
                if ok:
                    u_prev = u_new
                    load_ratio = lf
                    step_count += 1
                    rec = LoadStepRecord(
                        c_value=float(c_vec[0]),
                        step_index=step_count,
                        load_ratio=lf,
                        delta_lambda=dlf,
                        converged=True,
                        distorted=False,
                        nr_iters=nr_recs,
                        final_tol=tol,
                    )
                    step_history.append(rec)
                    _emit_step_nr_table(log_fn, rec)
                    if solver_cfg.verbose:
                        print(f"    step {step_count:3d} | lf={lf:.4f} | NR={n_it:2d} | tol={tol:.3e}")
                    if load_ratio >= 1.0 - 1e-14:
                        converged_all = True
                        break
                    if n_it > iter_d + iter_buf:
                        incr = incr * np.sqrt(iter_d / float(n_it))
                    else:
                        incr = min(incr * incr_fac, max_incr)
                    incr = max(incr, min_incr)
                else:
                    # Trigger c-update quickly while c is moderate; allow fine load steps near c_max
                    eff_min = (
                        min_incr
                        if (not mat.interp_flag or c_vec[0] >= 1.0)
                        else max(min_incr, 0.05)
                    )
                    if incr > eff_min * (1.0 + 1e-9):
                        next_incr = max(0.5 * incr, eff_min)
                        rec = LoadStepRecord(
                            c_value=float(c_vec[0]),
                            step_index=step_count + 1,
                            load_ratio=lf,
                            delta_lambda=dlf,
                            converged=False,
                            distorted=distorted,
                            nr_iters=nr_recs,
                            final_tol=tol,
                            message=f"Reducing step size: dLambda -> {next_incr:.5f}",
                        )
                        step_history.append(rec)
                        _emit_step_nr_table(log_fn, rec)
                        incr = next_incr
                        if solver_cfg.verbose:
                            print(f"    step retry | reducing incr -> {incr:.4e}")
                    else:
                        rec = LoadStepRecord(
                            c_value=float(c_vec[0]),
                            step_index=step_count + 1,
                            load_ratio=lf,
                            delta_lambda=dlf,
                            converged=False,
                            distorted=distorted,
                            nr_iters=nr_recs,
                            final_tol=tol,
                            message="Minimum step size reached",
                        )
                        step_history.append(rec)
                        _emit_step_nr_table(log_fn, rec)
                        # Minimum step size reached: trigger adaptive c-update
                        converged_all = False
                        break

        if converged_all:
            F_ext = np.zeros(mesh.ndof, dtype=np.float64)
            F_ext[mesh.free_dof] = Pf_total
            Kff = Kg[mesh.free_dof, :][:, mesh.free_dof]
            Kff_lu = splu(Kff, permc_spec="MMD_AT_PLUS_A")
            total_c_steps = int(round((c_vec[0] - mat.c0) / max(mat.dc, 1e-12))) if mat.interp_flag else 0
            return FEASolution(
                u=u_prev,
                F_ext=F_ext,
                F_int=F_int,
                Kg=Kg,
                Kff_lu=Kff_lu,
                eleF=eleF,
                eleP=eleP,
                eleA=eleA,
                eleEnergy=eleEnergy,
                c_vec=c_vec,
                num_c_updates=total_c_steps,
                num_load_steps=step_count,
                total_nr_iters=total_nr_iters,
                solve_time=time.perf_counter() - t_solve0,
                step_history=step_history,
            )

        # Increase cutoff parameter c for linear energy interpolation
        if not mat.interp_flag or c_iter >= max_c_updates:
            raise RuntimeError(
                f"Nonlinear FEA failed to converge after {c_iter} c-updates (c={c_vec[0]:.3f})."
            )
        c_old = float(c_vec[0])
        c_vec = c_vec + mat.dc
        if c_vec[0] > mat.c_max:
            raise RuntimeError(
                f"Heaviside parameter c={c_vec[0]:.3f} exceeded c_max={mat.c_max:.3f}."
            )
        if log_fn is not None:
            log_fn(
                f"  [Adaptive LEI] Updating Heaviside cutoff c: "
                f"{c_old:.3f} -> {float(c_vec[0]):.3f} (attempt {c_iter + 1}/{max_c_updates})"
            )
        if solver_cfg.verbose:
            print(f"  [Adaptive LEI] Updating cutoff c -> {c_vec[0]:.3f} (attempt {c_iter + 1})")

    raise RuntimeError("Nonlinear FEA failed to converge.")
