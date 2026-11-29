"""Second-order stochastic perturbation UQ and analytical adjoint sensitivity analysis."""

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


@dataclass
class EvaluationResult:
    """Output of a deterministic or robust FEA + UQ + adjoint sensitivity evaluation."""

    objective: float
    df0_dxPhys: np.ndarray     # (nele,) sensitivity w.r.t. physical density xPhys
    mean_f: float
    std_f: float
    f0_nominal: float
    fea: FEASolution
    df_dxi: np.ndarray | None = None
    d2f_dxi2: np.ndarray | None = None
    fea_time: float = 0.0
    uq_adj_time: float = 0.0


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
    E0_vec = np.full(mesh.nele, mat.E, dtype=np.float64)
    t_fea0 = time.perf_counter()
    fea = solve_nonlinear_fea(
        mesh, elem, xPhys, E0_vec, mat, solver_cfg, pE, pEL,
        c_start=c_start, log_fn=log_fn,
    )
    fea_time = time.perf_counter() - t_fea0

    t_adj0 = time.perf_counter()
    f0 = float(np.dot(fea.F_ext, fea.u))

    # Adjoint equation: K_T^T lambda = -F_ext (K_T is symmetric)
    lam = np.zeros(mesh.ndof, dtype=np.float64)
    lam[mesh.free_dof] = -fea.Kff_lu.solve(fea.F_ext[mesh.free_dof])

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

    # 1. Solve nominal nonlinear FEA at xi = 0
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

    # 2. First-order displacement derivatives du/dxi (ndof, m)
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

    # 3. Second-order displacement derivatives d2u/(dxi_k dxi_l) (upper triangle packed: ndof, n_pairs)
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
        # g_ext2 == 0 since external load is linear in xi_1
        d2u_dxi2[free_dof, :] = -Kff_lu.solve(g_int2[free_dof, :])

    # 4. Compliance Taylor expansion coefficients & statistics (Eqs. 27-30)
    f0_nom = float(np.dot(F_ext, u0))
    df_dxi = np.zeros(m, dtype=np.float64)
    d2f_dxi2 = np.zeros((m, m), dtype=np.float64)

    for i in range(m):
        df_dxi[i] = float(np.dot(g_ext1[:, i], u0) + np.dot(F_ext, du_dxi[:, i]))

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

    mean_f = f0_nom + 0.5 * float(np.trace(d2f_dxi2))
    var_f = float(np.sum(df_dxi ** 2) + 0.5 * np.sum(d2f_dxi2 ** 2))
    std_f = float(np.sqrt(max(var_f, 0.0)))
    alpha = float(uq_cfg.alpha)
    obj = mean_f + alpha * std_f

    # 5. Coupled Adjoint System (Section 6, Eqs. 44 & A3-A5)
    alpha_over_std = (alpha / std_f) if std_f > 1e-30 else 0.0

    # db0_du0 (Eq. A3, with g_ext2 = 0)
    db0_du0 = F_ext + alpha_over_std * (g_ext1 @ df_dxi)

    # db0_dui (Eq. A4)
    db0_dui = np.zeros((ndof, m), dtype=np.float64)
    for i in range(m):
        # sum_k d2f_dxi2[i, k] * g_ext1[:, k]
        a_vec = g_ext1 @ d2f_dxi2[i, :]
        db0_dui[:, i] = g_ext1[:, i] + alpha_over_std * (df_dxi[i] * F_ext + a_vec)

    # db0_duij & mukl (Eq. A5 + upper-triangle symmetry factor 2 for i < j)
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

    # Contract R_kl^[2] derivatives with mukl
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

    # Solve for lambdak (ndof, m)
    lambdak = np.zeros((ndof, m), dtype=np.float64)
    if m > 0:
        lambdak[free_dof, :] = -Kff_lu.solve(
            db0_dui[free_dof, :] + dRkl_dui_mukl[free_dof, :]
        )

    # Contract R_k^[1] derivatives with lambdak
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

    # Solve for lambda0 (ndof,)
    lambda0 = np.zeros(ndof, dtype=np.float64)
    lambda0[free_dof] = -Kff_lu.solve(
        db0_du0[free_dof] + dRk_du0_lambdak[free_dof] + dRkl_du0_mukl[free_dof]
    )

    # Contract R^[0] derivative with lambda0 (identical formula to deterministic sensitivity)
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
