"""Global nonlinear finite element solver with adaptive load-stepping and c-updates.

Implements the total-Lagrangian finite-strain equilibrium solver for regularized
Neo-Hookean hyperelasticity with Linear Energy Interpolation (LEI):
  1. Element-level evaluation & global CSC sparse assembly of internal force F_int
     and tangent stiffness K_T.
  2. Newton-Raphson equilibrium iterations at a prescribed load factor (lambda)
     using SuperLU direct sparse factorization on free DOFs.
  3. Outer load-control loop supporting fixed-step (Scheme 1) and adaptive
     variable-step (Scheme 2) incremental loading with automatic step cutbacks.
  4. Adaptive Heaviside cutoff `c` escalation (LEI stabilization) whenever severe
     mesh distortion (det(F) <= tolj_gauss) or Newton divergence occurs in low-density
     void regions.
"""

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


# =============================================================================
# === DATA STRUCTURES: CONVERGENCE RECORDS & FEA SOLUTION CONTAINER ===
# =============================================================================


@dataclass
class NRIterRecord:
    """Convergence metrics for a single Newton-Raphson equilibrium iteration."""

    iteration: int       # 1-based Newton-Raphson iteration index within the load step
    energy_norm: float   # Incremental work/energy residual |du^T R| [N*mm]
    force_norm: float    # Euclidean residual force norm ||R||_2 on free DOFs [N]
    du_norm: float       # Euclidean displacement increment norm ||du||_2 on free DOFs [mm]
    tol: float           # Active convergence metric compared against solver_cfg.tol_cr


@dataclass
class LoadStepRecord:
    """Convergence history for a single load-control step (converged or failed)."""

    c_value: float       # Active LEI Heaviside cutoff c used during this step
    step_index: int      # 1-based load step counter
    load_ratio: float    # Cumulative load factor lambda in (0, 1]
    delta_lambda: float  # Incremental load step size dLambda = lambda_n - lambda_{n-1}
    converged: bool      # True if NR satisfied tol < tol_cr within max_iter
    distorted: bool      # True if any Gauss point violated det(F) <= tolj_gauss
    nr_iters: List[NRIterRecord] = field(default_factory=list)
    final_tol: float = 0.0
    message: str = ""


@dataclass
class FEASolution:
    """Converged nonlinear FEA solution state at full load (load_factor = 1.0)."""

    u: np.ndarray            # (ndof,) converged total nodal displacements [mm]
    F_ext: np.ndarray        # (ndof,) applied external nodal force vector [N]
    F_int: np.ndarray        # (ndof,) assembled internal nodal force vector [N]
    Kg: sparse.csc_matrix    # (ndof, ndof) global tangent stiffness matrix K_T
    Kff_lu: SuperLU          # Reusable sparse LU factorization of K_T[free, free] (reused in UQ/adjoint)
    eleF: np.ndarray         # (nele, lint, 4) deformation gradients F at Gauss points
    eleP: np.ndarray         # (nele, lint, 4) 1st Piola-Kirchhoff stresses P at Gauss points
    eleA: np.ndarray         # (nele, lint, 4, 4) material tangent moduli A = dP/dF at Gauss points
    eleEnergy: np.ndarray    # (nele,) element hyperelastic + LEI strain energies
    c_vec: np.ndarray        # (nele,) final LEI Heaviside cutoff c values per element
    num_c_updates: int       # Number of adaptive c-updates performed from c0
    num_load_steps: int      # Number of converged load steps to reach lambda = 1.0
    total_nr_iters: int = 0  # Total Newton-Raphson iterations across all steps and retries
    solve_time: float = 0.0  # Wall time for this nonlinear FEA solve [s]
    step_history: List[LoadStepRecord] = field(default_factory=list)


# =============================================================================
# === GLOBAL FINITE ELEMENT ASSEMBLY ===
# =============================================================================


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
    """Assemble global internal force vector F_int and sparse CSC tangent stiffness Kg.

    Delegates element-level kinematics (deformation gradient F, Jacobian J = det F),
    hyperelastic + LEI stress (1st PK stress P) and tangent modulus (A = dP/dF)
    integration to the Numba-compiled kernel, then scatters into global arrays.
    Returns ``bad = True`` immediately if any Gauss point is inverted (J <= tolj_gauss).
    """
    # --- Sub-step: Evaluate element internal forces, tangent matrices, and distortion flags ---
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
    # Abort assembly early if any element suffers severe distortion or inversion
    if np.any(distorted):
        return None, None, eleF, eleP, eleA, eleEnergy, True

    # --- Sub-step: Scatter element forces and assemble global sparse CSC tangent stiffness K_T ---
    F_int = scatter_add_1d(mesh.lm, Fint_ele, mesh.ndof)
    Kg = sparse.coo_matrix(
        (K_vals.ravel(), (mesh.k_rows, mesh.k_cols)),
        shape=(mesh.ndof, mesh.ndof),
    ).tocsc()
    return F_int, Kg, eleF, eleP, eleA, eleEnergy, False


# =============================================================================
# === SINGLE LOAD-STEP NEWTON-RAPHSON EQUILIBRIUM SOLVER ===
# =============================================================================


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
    """Run Newton-Raphson iterations for a single load step, recording convergence metrics.

    Solves the nonlinear balance equation R(u) = F_int(u) - F_ext = 0 on free DOFs
    starting from the previously converged displacement ``u_prev`` with prescribed
    Dirichlet displacements ``Us_step`` and nodal forces ``Pf_step``.
    """
    # --- Sub-step: Initialize trial displacement with prescribed Dirichlet BCs and external loads ---
    free_dof = mesh.free_dof
    supp_dof = mesh.supp_dof

    u_cur = u_prev.copy()
    u_cur[supp_dof] = Us_step

    F_ext = np.zeros(mesh.ndof, dtype=np.float64)
    F_ext[free_dof] = Pf_step

    nr_records: List[NRIterRecord] = []

    # --- Sub-step: Evaluate initial residual R = F_int(u_cur) - F_ext before NR updates ---
    F_int, Kg, eleF, eleP, eleA, eleEnergy, bad = _assemble_global(
        u_cur, mesh, elem, xPhys, c_vec, E0_vec, mat, pE, pEL
    )
    if bad:
        return False, True, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, 0, np.inf, nr_records

    R = F_int - F_ext
    fext_norm = np.linalg.norm(F_ext[free_dof])
    r0_norm = float(np.linalg.norm(R[free_dof]))
    # Early exit if already in equilibrium (e.g., zero load increment)
    if fext_norm > 0.0 and r0_norm / fext_norm < 1e-12:
        return True, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, 0, 0.0, nr_records

    # --- Sub-step: Main Newton-Raphson loop (solve K_ff * du_f = -R_f and update state) ---
    tol = np.inf
    for it in range(1, solver_cfg.max_iter + 1):
        # Extract free-DOF tangent stiffness block and factorize via SuperLU
        Kff = Kg[free_dof, :][:, free_dof]
        try:
            lu = splu(Kff, permc_spec="MMD_AT_PLUS_A")
            duf = -lu.solve(R[free_dof])
        except RuntimeError:
            # Singular tangent matrix (e.g., limit point / buckling instability)
            nr_records.append(NRIterRecord(it, np.inf, np.inf, np.inf, np.inf))
            return False, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, np.inf, nr_records

        if not np.all(np.isfinite(duf)):
            nr_records.append(NRIterRecord(it, np.inf, np.inf, np.inf, np.inf))
            return False, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, np.inf, nr_records

        # Apply displacement increment to free DOFs
        du_norm = float(np.linalg.norm(duf))
        u_cur[free_dof] += duf

        # Re-assemble internal forces and tangent stiffness at updated configuration
        F_int, Kg, eleF, eleP, eleA, eleEnergy, bad = _assemble_global(
            u_cur, mesh, elem, xPhys, c_vec, E0_vec, mat, pE, pEL
        )
        if bad:
            nr_records.append(NRIterRecord(it, np.inf, np.inf, du_norm, np.inf))
            return False, True, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, np.inf, nr_records

        # Compute updated residual and convergence metrics (energy norm |du^T R| vs force norm ||R||_2)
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

        # Check equilibrium convergence criterion
        if tol < solver_cfg.tol_cr:
            return True, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, tol, nr_records

    # Max NR iterations exhausted without convergence
    return False, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, solver_cfg.max_iter, tol, nr_records


# =============================================================================
# === LOGGING HELPER FOR PER-STEP NEWTON-RAPHSON TABLE ===
# =============================================================================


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


# =============================================================================
# === OUTER NONLINEAR FEA DRIVER (INCREMENTAL LOAD CONTROL + ADAPTIVE LEI) ===
# =============================================================================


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
    """Solve nonlinear hyperelastic equilibrium with adaptive load-stepping & c-updates.

    Ramps external nodal loads ``Pf_total`` and prescribed displacements ``Us_total``
    from load factor lambda = 0 to lambda = 1. If mesh distortion or NR failure prevents
    reaching full load even after load-step cutbacks, the Linear Energy Interpolation
    (LEI) Heaviside cutoff ``c`` is incremented by ``mat.dc`` and the solve restarts
    from the undeformed state until convergence or ``c_max`` is exceeded.
    """
    # --- Sub-step: Initialize external load vectors, starting LEI cutoff c, and counters ---
    t_solve0 = time.perf_counter()
    Pf_total = mesh.Pf if Pf_override is None else Pf_override
    Us_total = mesh.Us
    c_init = mat.c0 if c_start is None else max(mat.c0, float(c_start))
    c_vec = np.full(mesh.nele, c_init, dtype=np.float64)

    max_c_updates = solver_cfg.max_c_updates if mat.interp_flag else 0
    total_nr_iters = 0

    # --- Sub-step: Outer LEI c-adaptation loop (restarts load path with larger c on failure) ---
    for c_iter in range(max_c_updates + 1):
        u_prev = np.zeros(mesh.ndof, dtype=np.float64)
        load_ratio = 0.0
        step_count = 0
        converged_all = False
        step_history: List[LoadStepRecord] = []

        if solver_cfg.scheme_type == 1:
            # --- Scheme 1: Fixed-step uniform load control (dLambda = 1 / num_fixed_steps) ---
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
            # --- Scheme 2: Adaptive variable-step load control with automatic step cutbacks ---
            incr = solver_cfg.ini_incr
            min_incr = solver_cfg.min_incr
            max_incr = solver_cfg.max_incr
            iter_d = solver_cfg.iter_d
            iter_buf = solver_cfg.iter_buffer
            incr_fac = solver_cfg.incr_factor

            while True:
                # Advance target load ratio lambda, capped at 1.0 (full external load)
                lf = min(1.0, load_ratio + incr)
                dlf = lf - load_ratio
                ok, distorted, u_new, F_int, Kg, eleF, eleP, eleA, eleEnergy, n_it, tol, nr_recs = _newton_raphson_step(
                    u_prev, Pf_total * lf, Us_total * lf,
                    mesh, elem, xPhys, c_vec, E0_vec, mat, solver_cfg, pE, pEL,
                )
                total_nr_iters += n_it
                if ok:
                    # Step succeeded: accept displacement state and record convergence history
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
                    # Terminate load-stepping loop once full load (lambda = 1.0) is reached
                    if load_ratio >= 1.0 - 1e-14:
                        converged_all = True
                        break
                    # Adapt next step size based on NR iteration count relative to desired iter_d
                    if n_it > iter_d + iter_buf:
                        incr = incr * np.sqrt(iter_d / float(n_it))
                    else:
                        incr = min(incr * incr_fac, max_incr)
                    incr = max(incr, min_incr)
                else:
                    # Step failed: halve step size down to effective floor before triggering LEI c-update.
                    # Trigger c-update quickly while c is moderate; allow fine load steps near c_max.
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
                        # Minimum step size reached: exit load loop to trigger adaptive c-update
                        converged_all = False
                        break

        # --- Sub-step: Package converged solution & pre-factorize K_ff for adjoint/UQ solves ---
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

        # --- Sub-step: Adaptive LEI cutoff escalation (increase c -> c + dc to stabilize void mesh) ---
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
