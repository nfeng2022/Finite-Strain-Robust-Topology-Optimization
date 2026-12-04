"""Second-order stochastic perturbation UQ and analytical adjoint sensitivity analysis.

Implements the deterministic and robust compliance evaluators from:
    N. Feng, G. Zhang, and K. Khandelwal, IJNME 2025; 126:e70143 (Sections 5 & 6).

For robust problems with standard-normal random variables xi in R^m (combining
loading, lognormal material KL modes, and uniform geometric KL modes):
  - Forward UQ propagates 1st- and 2nd-order displacement derivatives (du/dxi, d2u/dxi2)
    by reusing the already-factorized nominal tangent stiffness K_T(u_0).
  - Statistical moments E[f] and Std[f] follow from the 2nd-order Taylor expansion
    of end-compliance f(xi) = F_ext(xi)^T u(xi).
  - Exact analytical sensitivities d(E[f] + alpha*Std[f]) / dx_phys are obtained via
    the coupled 3-level adjoint system (mu_{kl} -> lambda_k -> lambda_0), again reusing
    the single LU factorization of K_T(u_0).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Optional
import numpy as np

from .config import MaterialConfig, NonlinearSolverConfig, UQConfig
from .element import ElementData
from .kernels import (
    assemble_adjoint_uq1_kernel,
    assemble_adjoint_uq2_kernel,
    assemble_uq1_kernel,
    assemble_uq2_kernel,
    compute_det_sensitivity_kernel,
    scatter_add_1d,
    scatter_add_2d,
)
from .mesh import FEMesh
from .nonlinear_solver import FEASolution, solve_nonlinear_fea
from .random_field import UQData


# =============================================================================
# === EVALUATION RESULT DATA CONTAINER ===
# =============================================================================


@dataclass
class EvaluationResult:
    """Output of a deterministic or robust FEA + UQ + adjoint sensitivity evaluation."""

    objective: float           # Scalar objective: f0 (det) or E[f] + alpha*Std[f] (robust)
    df0_dxPhys: np.ndarray     # (nele,) analytical sensitivity w.r.t. physical density xPhys
    mean_f: float              # Mean end-compliance E[f] (equals f0 for deterministic)
    std_f: float               # Standard deviation Std[f] (0.0 for deterministic)
    f0_nominal: float          # Nominal end-compliance f(xi = 0) = F_ext^T u_0
    fea: FEASolution           # Converged nominal nonlinear FEA state and LU factorization
    df_dxi: np.ndarray | None = None      # (m,) 1st-order compliance derivatives df/dxi_i
    d2f_dxi2: np.ndarray | None = None    # (m, m) 2nd-order compliance Hessian d2f/(dxi_i dxi_j)
    fea_time: float = 0.0                 # Wall time spent in nonlinear FEA solve [s]
    uq_adj_time: float = 0.0              # Wall time spent in UQ + adjoint sensitivity [s]


# =============================================================================
# === DETERMINISTIC COMPLIANCE & ADJOINT SENSITIVITY EVALUATOR ===
# =============================================================================


def evaluate_deterministic(
    xPhys: np.ndarray,
    mesh: FEMesh,
    elem: ElementData,
    mat: MaterialConfig,
    solver_cfg: NonlinearSolverConfig,
    pE: float,
    pEL: float,
    c_start: float | None = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> EvaluationResult:
    """Evaluate deterministic end-compliance and its analytical adjoint sensitivity."""
    # --- Sub-step 1: Solve nonlinear finite-strain equilibrium with uniform modulus E ---
    E0_vec = np.full(mesh.nele, mat.E, dtype=np.float64)
    t_fea0 = time.perf_counter()
    fea = solve_nonlinear_fea(
        mesh, elem, xPhys, E0_vec, mat, solver_cfg, pE, pEL,
        c_start=c_start, log_fn=log_fn,
    )
    fea_time = time.perf_counter() - t_fea0

    # --- Sub-step 2: Evaluate end-compliance f0 = F_ext^T u and solve adjoint K_T * lambda = -F_ext ---
    t_adj0 = time.perf_counter()
    f0 = float(np.dot(fea.F_ext, fea.u))

    # Adjoint equation: K_T^T lambda = -F_ext (K_T is symmetric; reuse LU factorization from FEA)
    lam = np.zeros(mesh.ndof, dtype=np.float64)
    lam[mesh.free_dof] = -fea.Kff_lu.solve(fea.F_ext[mesh.free_dof])

    # --- Sub-step 3: Assemble analytical element sensitivities df0/dxPhys = lambda^T (dR/dxPhys) ---
    df0 = compute_det_sensitivity_kernel(
        fea.u,
        lam,
        mesh.lm,
        xPhys,
        fea.c_vec,
        E0_vec,
        mat.E_min,
        mat.dminL,
        pE,
        pEL,
        mat.interp_flag,
        mat.beta0,
        elem.Bm,
        elem.dvol,
        elem.Ktl_ele,
        fea.eleP,
        fea.eleA,
    )
    adj_time = time.perf_counter() - t_adj0

    return EvaluationResult(
        objective=f0,
        df0_dxPhys=df0,
        mean_f=f0,
        std_f=0.0,
        f0_nominal=f0,
        fea=fea,
        fea_time=fea_time,
        uq_adj_time=adj_time,
    )


# =============================================================================
# === ROBUST COMPLIANCE (2ND-ORDER PERTURBATION UQ) & COUPLED ADJOINT EVALUATOR ===
# =============================================================================


def evaluate_robust(
    xPhys: np.ndarray,
    xopt: np.ndarray,
    beta_proj: float,
    proj_active: bool,
    mesh: FEMesh,
    elem: ElementData,
    mat: MaterialConfig,
    uq_cfg: UQConfig,
    uq_data: UQData,
    solver_cfg: NonlinearSolverConfig,
    pE: float,
    pEL: float,
    c_start: float | None = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> EvaluationResult:
    """Evaluate robust objective E[f] + alpha*Std[f] via 2nd-order stochastic perturbation
    and compute exact analytical sensitivities via the coupled adjoint system (Sections 5 & 6).
    """
    free_dof = mesh.free_dof
    ndof = mesh.ndof
    m = uq_data.m
    n_pairs = (m * (m + 1)) // 2

    # --- Stage 1: Solve nominal nonlinear FEA at mean random-variable point xi = 0 ---
    t_fea0 = time.perf_counter()
    fea = solve_nonlinear_fea(
        mesh, elem, xPhys, uq_data.E0, mat, solver_cfg, pE, pEL,
        c_start=c_start, log_fn=log_fn,
    )
    fea_time = time.perf_counter() - t_fea0
    t_uq0 = time.perf_counter()
    u0 = fea.u
    F_ext = fea.F_ext
    Kff_lu = fea.Kff_lu

    # --- Stage 2: First-order perturbation — solve K_T * (du/dxi_i) = -(dF_int/dxi_i - dF_ext/dxi_i) ---
    g_int1_ele = assemble_uq1_kernel(
        u0,
        mesh.lm,
        xPhys,
        xopt,
        fea.c_vec,
        uq_data.E0,
        mat.E_min,
        mat.dminL,
        pE,
        pEL,
        mat.interp_flag,
        mat.beta0,
        elem.Bm,
        elem.dvol,
        elem.Ktl_ele,
        fea.eleP,
        fea.eleA,
        uq_data.m1,
        uq_data.m2,
        uq_data.m3,
        uq_data.flg_material,
        uq_data.flg_geometric,
        proj_active,
        uq_data.mat_sqrt_lam_V,
        uq_data.mat_sig,
        uq_data.geo_sqrt_lam_V,
        uq_data.eta0,
        uq_data.geo_lb,
        uq_data.geo_ub,
        beta_proj,
    )
    g_int1 = scatter_add_2d(mesh.lm, g_int1_ele, ndof)
    g_ext1 = uq_data.g_ext1

    du_dxi = np.zeros((ndof, m), dtype=np.float64)
    if m > 0:
        rhs1 = g_int1[free_dof, :] - g_ext1[free_dof, :]
        du_dxi[free_dof, :] = -Kff_lu.solve(rhs1)

    # --- Stage 3: Second-order perturbation — solve K_T * (d2u/dxi_k dxi_l) = -g_int2 (upper-triangle packed) ---
    g_int2_ele = assemble_uq2_kernel(
        u0,
        du_dxi,
        mesh.lm,
        xPhys,
        xopt,
        fea.c_vec,
        uq_data.E0,
        mat.E_min,
        mat.dminL,
        mat.nu,
        pE,
        pEL,
        mat.interp_flag,
        mat.beta0,
        elem.Bm,
        elem.dvol,
        elem.Ktl_ele,
        fea.eleF,
        fea.eleP,
        fea.eleA,
        uq_data.m1,
        uq_data.m2,
        uq_data.m3,
        uq_data.flg_material,
        uq_data.flg_geometric,
        proj_active,
        uq_data.mat_sqrt_lam_V,
        uq_data.mat_sig,
        uq_data.geo_sqrt_lam_V,
        uq_data.eta0,
        uq_data.geo_lb,
        uq_data.geo_ub,
        beta_proj,
    )
    g_int2 = scatter_add_2d(mesh.lm, g_int2_ele, ndof)

    d2u_dxi2 = np.zeros((ndof, n_pairs), dtype=np.float64)
    if n_pairs > 0:
        # g_ext2 == 0 since external nodal load is affine (linear) in xi_1
        d2u_dxi2[free_dof, :] = -Kff_lu.solve(g_int2[free_dof, :])

    # --- Stage 4: Compliance 2nd-order Taylor expansion & statistical moments (Eqs. 27-30) ---
    f0_nom = float(np.dot(F_ext, u0))
    df_dxi = np.zeros(m, dtype=np.float64)
    d2f_dxi2 = np.zeros((m, m), dtype=np.float64)

    # 1st derivatives: df/dxi_i = (dF_ext/dxi_i)^T u_0 + F_ext^T (du/dxi_i)
    for i in range(m):
        df_dxi[i] = float(np.dot(g_ext1[:, i], u0) + np.dot(F_ext, du_dxi[:, i]))

    # 2nd derivatives: d2f/(dxi_i dxi_j) = g_ext1_i^T du_j + g_ext1_j^T du_i + F_ext^T d2u_{ij}
    pair = 0
    for i in range(m):
        for j in range(i, m):
            val = float(
                np.dot(g_ext1[:, i], du_dxi[:, j])
                + np.dot(g_ext1[:, j], du_dxi[:, i])
                + np.dot(F_ext, d2u_dxi2[:, pair])
            )
            d2f_dxi2[i, j] = val
            d2f_dxi2[j, i] = val
            pair += 1

    # Mean E[f] = f_0 + 0.5*tr(H_f), Variance Var[f] = ||grad_f||^2 + 0.5*||H_f||_F^2
    mean_f = f0_nom + 0.5 * float(np.trace(d2f_dxi2))
    var_f = float(np.sum(df_dxi ** 2) + 0.5 * np.sum(d2f_dxi2 ** 2))
    std_f = float(np.sqrt(max(var_f, 0.0)))
    alpha = float(uq_cfg.alpha)
    obj = mean_f + alpha * std_f

    # --- Stage 5: Coupled Adjoint System — Partial derivatives of robust objective b0 (Eqs. A3-A5) ---
    alpha_over_std = (alpha / std_f) if std_f > 1e-30 else 0.0

    # Partial derivative db0/du0 (Eq. A3, with g_ext2 = 0)
    db0_du0 = F_ext + alpha_over_std * (g_ext1 @ df_dxi)

    # Partial derivative db0/du_i for i = 1..m (Eq. A4)
    db0_dui = np.zeros((ndof, m), dtype=np.float64)
    for i in range(m):
        # sum_k d2f_dxi2[i, k] * g_ext1[:, k]
        a_vec = g_ext1 @ d2f_dxi2[i, :]
        db0_dui[:, i] = g_ext1[:, i] + alpha_over_std * (df_dxi[i] * F_ext + a_vec)

    # --- Stage 5a: Level-2 adjoint mu_{kl} associated with 2nd-order perturbation residual R^[2]_{kl} ---
    # Assemble db0/du_{ij} (Eq. A5) with symmetry factor 2 on off-diagonal upper-triangle entries (i < j)
    rhs_mukl = np.zeros((len(free_dof), n_pairs), dtype=np.float64)
    F_ext_f = F_ext[free_dof]
    pair = 0
    for i in range(m):
        for j in range(i, m):
            if i == j:
                coef = 0.5 + 0.5 * alpha_over_std * d2f_dxi2[i, j]
            else:
                # Factor 2 accounts for both (i,j) and (j,i) in the full double sum
                coef = alpha_over_std * d2f_dxi2[i, j]
            rhs_mukl[:, pair] = coef * F_ext_f
            pair += 1

    mukl = np.zeros((ndof, n_pairs), dtype=np.float64)
    if n_pairs > 0:
        mukl[free_dof, :] = -Kff_lu.solve(rhs_mukl)

    # Contract derivatives of R^[2]_{kl} w.r.t. (u0, du_i, xPhys) against adjoint vectors mu_{kl}
    dRkl_du0_ele, dRkl_dui_ele, dRkl_dxf_mukl = assemble_adjoint_uq1_kernel(
        u0,
        du_dxi,
        d2u_dxi2,
        mukl,
        mesh.lm,
        xPhys,
        xopt,
        fea.c_vec,
        uq_data.E0,
        mat.E_min,
        mat.dminL,
        mat.nu,
        pE,
        pEL,
        mat.interp_flag,
        mat.beta0,
        elem.Bm,
        elem.dvol,
        elem.Ktl_ele,
        fea.eleF,
        fea.eleP,
        fea.eleA,
        uq_data.m1,
        uq_data.m2,
        uq_data.m3,
        uq_data.flg_material,
        uq_data.flg_geometric,
        proj_active,
        uq_data.mat_sqrt_lam_V,
        uq_data.mat_sig,
        uq_data.geo_sqrt_lam_V,
        uq_data.eta0,
        uq_data.geo_lb,
        uq_data.geo_ub,
        beta_proj,
    )
    dRkl_du0_mukl = scatter_add_1d(mesh.lm, dRkl_du0_ele, ndof)
    dRkl_dui_mukl = scatter_add_2d(mesh.lm, dRkl_dui_ele, ndof)

    # --- Stage 5b: Level-1 adjoint lambda_k associated with 1st-order perturbation residual R^[1]_k ---
    lambdak = np.zeros((ndof, m), dtype=np.float64)
    if m > 0:
        lambdak[free_dof, :] = -Kff_lu.solve(
            db0_dui[free_dof, :] + dRkl_dui_mukl[free_dof, :]
        )

    # Contract derivatives of R^[1]_k w.r.t. (u0, xPhys) against adjoint vectors lambda_k
    dRk_du0_ele, dRk_dxf_lambdak = assemble_adjoint_uq2_kernel(
        u0,
        du_dxi,
        lambdak,
        mesh.lm,
        xPhys,
        xopt,
        fea.c_vec,
        uq_data.E0,
        mat.E_min,
        mat.dminL,
        mat.nu,
        pE,
        pEL,
        mat.interp_flag,
        mat.beta0,
        elem.Bm,
        elem.dvol,
        elem.Ktl_ele,
        fea.eleF,
        fea.eleP,
        fea.eleA,
        uq_data.m1,
        uq_data.m2,
        uq_data.m3,
        uq_data.flg_material,
        uq_data.flg_geometric,
        proj_active,
        uq_data.mat_sqrt_lam_V,
        uq_data.mat_sig,
        uq_data.geo_sqrt_lam_V,
        uq_data.eta0,
        uq_data.geo_lb,
        uq_data.geo_ub,
        beta_proj,
    )
    dRk_du0_lambdak = scatter_add_1d(mesh.lm, dRk_du0_ele, ndof)

    # --- Stage 5c: Level-0 adjoint lambda_0 associated with nominal equilibrium residual R^[0] ---
    lambda0 = np.zeros(ndof, dtype=np.float64)
    lambda0[free_dof] = -Kff_lu.solve(
        db0_du0[free_dof] + dRk_du0_lambdak[free_dof] + dRkl_du0_mukl[free_dof]
    )

    # Contract nominal residual derivative dR^[0]/dxPhys with lambda_0 (identical to deterministic formula)
    dR0_dxf_lambda0 = compute_det_sensitivity_kernel(
        u0,
        lambda0,
        mesh.lm,
        xPhys,
        fea.c_vec,
        uq_data.E0,
        mat.E_min,
        mat.dminL,
        pE,
        pEL,
        mat.interp_flag,
        mat.beta0,
        elem.Bm,
        elem.dvol,
        elem.Ktl_ele,
        fea.eleP,
        fea.eleA,
    )

    # --- Stage 6: Sum all three adjoint sensitivity contributions w.r.t. physical density xPhys ---
    df0_dxPhys = dRkl_dxf_mukl + dRk_dxf_lambdak + dR0_dxf_lambda0
    uq_adj_time = time.perf_counter() - t_uq0

    return EvaluationResult(
        objective=obj,
        df0_dxPhys=df0_dxPhys,
        mean_f=mean_f,
        std_f=std_f,
        f0_nominal=f0_nom,
        fea=fea,
        df_dxi=df_dxi,
        d2f_dxi2=d2f_dxi2,
        fea_time=fea_time,
        uq_adj_time=uq_adj_time,
    )
