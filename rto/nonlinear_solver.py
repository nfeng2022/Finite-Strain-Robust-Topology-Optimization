"""Global nonlinear finite element solver with adaptive load-stepping and c-updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, SuperLU

from .config import MaterialConfig, NonlinearSolverConfig
from .element import ElementData
from .kernels import assemble_fe_system_uniform, scatter_add_1d
from .mesh import FEMesh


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
    """Run Newton-Raphson iterations for a single load step."""
    free_dof = mesh.free_dof
    supp_dof = mesh.supp_dof

    u_cur = u_prev.copy()
    u_cur[supp_dof] = Us_step

    F_ext = np.zeros(mesh.ndof, dtype=np.float64)
    F_ext[free_dof] = Pf_step

    F_int, Kg, eleF, eleP, eleA, eleEnergy, bad = _assemble_global(
        u_cur, mesh, elem, xPhys, c_vec, E0_vec, mat, pE, pEL
    )
    if bad:
        return False, True, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, 0, np.inf

    R = F_int - F_ext
    fext_norm = np.linalg.norm(F_ext[free_dof])
    if fext_norm > 0.0 and np.linalg.norm(R[free_dof]) / fext_norm < 1e-12:
        return True, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, 0, 0.0

    tol = np.inf
    for it in range(1, solver_cfg.max_iter + 1):
        Kff = Kg[free_dof, :][:, free_dof]
        try:
            lu = splu(Kff, permc_spec="MMD_AT_PLUS_A")
            duf = -lu.solve(R[free_dof])
        except RuntimeError:
            return False, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, np.inf

        if not np.all(np.isfinite(duf)):
            return False, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, np.inf

        u_cur[free_dof] += duf

        F_int, Kg, eleF, eleP, eleA, eleEnergy, bad = _assemble_global(
            u_cur, mesh, elem, xPhys, c_vec, E0_vec, mat, pE, pEL
        )
        if bad:
            return False, True, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, np.inf

        R = F_int - F_ext
        if solver_cfg.tol_rforce:
            tol = float(np.linalg.norm(R[free_dof]))
        else:
            tol = float(abs(np.dot(duf, R[free_dof])))

        if tol < solver_cfg.tol_cr:
            return True, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, it, tol

    return False, False, u_cur, F_int, Kg, eleF, eleP, eleA, eleEnergy, solver_cfg.max_iter, tol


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
) -> FEASolution:
    """Solve nonlinear hyperelastic equilibrium with adaptive load-stepping & c-updates."""
    Pf_total = mesh.Pf if Pf_override is None else Pf_override
    Us_total = mesh.Us
    c_init = mat.c0 if c_start is None else max(mat.c0, float(c_start))
    c_vec = np.full(mesh.nele, c_init, dtype=np.float64)

    max_c_updates = solver_cfg.max_c_updates if mat.interp_flag else 0

    for c_iter in range(max_c_updates + 1):
        u_prev = np.zeros(mesh.ndof, dtype=np.float64)
        load_ratio = 0.0
        step_count = 0
        converged_all = False

        if solver_cfg.scheme_type == 1:
            # Fixed-step load control
            nsteps = solver_cfg.num_fixed_steps
            ok = True
            for s in range(1, nsteps + 1):
                lf = s / float(nsteps)
                ok, _, u_new, F_int, Kg, eleF, eleP, eleA, eleEnergy, n_it, tol = _newton_raphson_step(
                    u_prev, Pf_total * lf, Us_total * lf,
                    mesh, elem, xPhys, c_vec, E0_vec, mat, solver_cfg, pE, pEL,
                )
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
                ok, distorted, u_new, F_int, Kg, eleF, eleP, eleA, eleEnergy, n_it, tol = _newton_raphson_step(
                    u_prev, Pf_total * lf, Us_total * lf,
                    mesh, elem, xPhys, c_vec, E0_vec, mat, solver_cfg, pE, pEL,
                )
                if ok:
                    u_prev = u_new
                    load_ratio = lf
                    step_count += 1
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
                        incr = max(0.5 * incr, eff_min)
                        if solver_cfg.verbose:
                            print(f"    step retry | reducing incr -> {incr:.4e}")
                    else:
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
            )

        # Increase cutoff parameter c for linear energy interpolation
        if not mat.interp_flag or c_iter >= max_c_updates:
            raise RuntimeError(
                f"Nonlinear FEA failed to converge after {c_iter} c-updates (c={c_vec[0]:.3f})."
            )
        c_vec = c_vec + mat.dc
        if c_vec[0] > mat.c_max:
            raise RuntimeError(
                f"Heaviside parameter c={c_vec[0]:.3f} exceeded c_max={mat.c_max:.3f}."
            )
        if solver_cfg.verbose:
            print(f"  [Adaptive LEI] Updating cutoff c -> {c_vec[0]:.3f} (attempt {c_iter + 1})")

    raise RuntimeError("Nonlinear FEA failed to converge.")
