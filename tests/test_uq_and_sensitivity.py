"""Verification of 2nd-order stochastic perturbation UQ and analytical adjoint sensitivities.

Replicates the simply-supported beam benchmark from Appendix C of:
    N. Feng, G. Zhang, and K. Khandelwal (IJNME 2025, 126:e70143)
with simultaneous load, material, and geometric uncertainties.
"""

import numpy as np

from rto.config import (
    GeometricUQConfig,
    LoadUQConfig,
    MaterialConfig,
    MaterialUQConfig,
    NonlinearSolverConfig,
    SectionConfig,
    UQConfig,
)
from rto.element import build_element_data
from rto.filters import build_density_filter, heaviside_project
from rto.mesh import build_rect_mesh
from rto.nonlinear_solver import solve_nonlinear_fea
from rto.random_field import prepare_uq_data, sample_random_fields
from rto.uq_sensitivity import evaluate_deterministic, evaluate_robust


def _build_appendix_c_beam():
    """20x10 simply supported beam (1000 x 500 mm, thk = 10 mm) from Appendix C (Figure A1)."""
    nelx, nely = 20, 10
    Lx, Ly = 1000.0, 500.0
    # Bottom-left node (0): pinned (ux=0, uy=0); bottom-right node (nelx): roller (uy=0)
    supp_x = [0]
    supp_y = [0, nelx]
    # Top-center node: iy=nely, ix=nelx//2
    top_mid = nely * (nelx + 1) + (nelx // 2)
    loads = [[top_mid, 2.0, -10.0]]
    mesh = build_rect_mesh(Lx, Ly, nelx, nely, supp_x, supp_y, loads)
    return mesh


def test_deterministic_adjoint_sensitivity_vs_fd():
    mesh = _build_appendix_c_beam()
    mat = MaterialConfig(E=50.0, nu=0.4, p_simp=3.0, p_simpL=6.0, c0=0.4, beta0=20.0)
    sec = SectionConfig(thickness=10.0, intp=2)
    solver = NonlinearSolverConfig(ini_incr=0.5, max_incr=0.5, tol_cr=1e-22)
    elem = build_element_data(mesh.coords[mesh.conn[0]], sec.thickness, mat.nu, sec.intp)

    rng = np.random.default_rng(42)
    x_phys = rng.uniform(0.15, 0.85, size=mesh.nele)

    ev = evaluate_deterministic(x_phys, mesh, elem, mat, solver, pE=3.0, pEL=6.0)

    # Check 10 representative elements against central finite differences
    h = 1e-5
    test_ids = [0, 10, 45, 99, 100, 150, 189, 190, 195, 199]
    for eid in test_ids:
        xp = x_phys.copy(); xp[eid] += h
        xm = x_phys.copy(); xm[eid] -= h
        fp = evaluate_deterministic(xp, mesh, elem, mat, solver, pE=3.0, pEL=6.0).objective
        fm = evaluate_deterministic(xm, mesh, elem, mat, solver, pE=3.0, pEL=6.0).objective
        fd = (fp - fm) / (2.0 * h)
        assert np.isclose(ev.df0_dxPhys[eid], fd, rtol=1e-5, atol=1e-6), (
            f"eid={eid}: adj={ev.df0_dxPhys[eid]:.8e}, fd={fd:.8e}"
        )


def test_robust_adjoint_sensitivity_all_three_uncertainties_vs_fd():
    """Verify coupled adjoint sensitivity with load + material + geometric uncertainties + filter + projection."""
    mesh = _build_appendix_c_beam()
    mat = MaterialConfig(
        E=50.0, nu=0.4, E_min_ratio=1e-6, p_simp=3.0, p_simpL=6.0, dminL=1e-6,
        interp_flag=True, c0=0.45, beta0=15.0,
    )
    sec = SectionConfig(thickness=10.0, intp=2)
    solver = NonlinearSolverConfig(ini_incr=0.5, max_incr=0.5, tol_cr=1e-22)
    elem = build_element_data(mesh.coords[mesh.conn[0]], sec.thickness, mat.nu, sec.intp)

    # All three uncertain sources active simultaneously (Appendix C setup)
    uq_cfg = UQConfig(
        enabled=True,
        alpha=1.0,
        loading=LoadUQConfig(enabled=True, mu=(2.0, -10.0), std=(4.0, 4.0)),
        material=MaterialUQConfig(
            enabled=True, lc=(800.0, 800.0), field_mean=50.0, field_var=6.26 ** 2
        ),
        geometric=GeometricUQConfig(enabled=True, lc=(800.0, 800.0), lb=0.3, ub=0.8),
    )
    uq_data = prepare_uq_data(mesh, mat, uq_cfg)
    assert uq_data.m1 == 2 and uq_data.m2 >= 1 and uq_data.m3 >= 1

    H = build_density_filter(mesh.centroids, radius=75.0)
    beta_proj = 2.0
    eta = 0.5 * (uq_cfg.geometric.lb + uq_cfg.geometric.ub)  # 0.55 at xi=0 (Eq. 21)

    # Use spatially varying design so all nonlinear + linear energy + projection derivatives are active
    rng = np.random.default_rng(123)
    x_design = rng.uniform(0.25, 0.75, size=mesh.nele)

    def eval_obj_and_grad(x_vec):
        x_filt = H @ x_vec
        x_phys, drho = heaviside_project(x_filt, beta_proj, eta)
        ev = evaluate_robust(
            x_phys, x_filt, beta_proj, True,
            mesh, elem, mat, uq_cfg, uq_data, solver, pE=3.0, pEL=6.0,
        )
        grad_x = H.T @ (ev.df0_dxPhys * drho)
        return ev.objective, grad_x, ev

    f0, grad_adj, ev0 = eval_obj_and_grad(x_design)
    assert ev0.mean_f > 0.0 and ev0.std_f > 0.0

    # Verify against central difference on 8 diverse elements across the beam
    h = 1e-5
    test_ids = [0, 19, 50, 99, 100, 150, 189, 190]
    rel_errs = []
    for eid in test_ids:
        xp = x_design.copy(); xp[eid] += h
        xm = x_design.copy(); xm[eid] -= h
        fp, _, _ = eval_obj_and_grad(xp)
        fm, _, _ = eval_obj_and_grad(xm)
        fd = (fp - fm) / (2.0 * h)
        rel = abs(grad_adj[eid] - fd) / max(abs(fd), 1e-12)
        rel_errs.append(rel)

    print("Robust sensitivity rel errors:", [f"{e:.2e}" for e in rel_errs])
    assert max(rel_errs) < 1e-4, f"Robust adjoint sensitivity mismatch: max rel err = {max(rel_errs)}"


def test_perturbation_uq_vs_monte_carlo():
    """Verify 2nd-order stochastic perturbation mean & std against direct Monte Carlo (Appendix C)."""
    mesh = _build_appendix_c_beam()
    mat = MaterialConfig(E=50.0, nu=0.4, E_min_ratio=1e-6, p_simp=1.0, p_simpL=4.0, c0=0.1, beta0=120.0)
    sec = SectionConfig(thickness=10.0, intp=2)
    solver = NonlinearSolverConfig(ini_incr=0.5, max_incr=0.5, tol_cr=1e-14)
    elem = build_element_data(mesh.coords[mesh.conn[0]], sec.thickness, mat.nu, sec.intp)

    # Appendix C Table A2 benchmark (load + material + geometric uncertainties)
    uq_cfg = UQConfig(
        enabled=True,
        alpha=1.0,
        loading=LoadUQConfig(enabled=True, mu=(2.0, -10.0), std=(2.0, 2.0)),
        material=MaterialUQConfig(
            enabled=True, lc=(800.0, 800.0), field_mean=50.0, field_var=6.26
        ),
        geometric=GeometricUQConfig(enabled=True, lc=(800.0, 800.0), lb=0.3, ub=0.7),
    )
    uq_data = prepare_uq_data(mesh, mat, uq_cfg)

    beta_proj = 1.0
    x_filt = np.full(mesh.nele, 0.5, dtype=np.float64)
    x_phys, _ = heaviside_project(x_filt, beta_proj, 0.5)

    ev = evaluate_robust(
        x_phys, x_filt, beta_proj, True,
        mesh, elem, mat, uq_cfg, uq_data, solver, pE=1.0, pEL=4.0,
    )

    # Antithetic Monte Carlo (250 paired samples = 500 FEA solves)
    rng = np.random.default_rng(7)
    half_n = 250
    Z_half = rng.standard_normal((half_n, uq_data.m))
    Z_all = np.vstack([Z_half, -Z_half])
    f_samples = np.empty(len(Z_all), dtype=np.float64)
    load_dofs = uq_data.load_dofs
    base_P = mesh.P_all.copy()

    for i, xi in enumerate(Z_all):
        load_delta, E0_s, eta_s = sample_random_fields(uq_data, xi, mat.E, 0.5)
        P_s = base_P.copy()
        P_s[load_dofs[:, 0]] += load_delta[0]
        P_s[load_dofs[:, 1]] += load_delta[1]
        Pf_s = P_s[mesh.free_dof]

        denom = np.tanh(beta_proj * eta_s) + np.tanh(beta_proj * (1.0 - eta_s))
        rho_s = (np.tanh(beta_proj * eta_s) + np.tanh(beta_proj * (x_filt - eta_s))) / denom

        fea_s = solve_nonlinear_fea(
            mesh, elem, rho_s, E0_s, mat, solver, pE=1.0, pEL=4.0, Pf_override=Pf_s
        )
        f_samples[i] = float(np.dot(fea_s.F_ext, fea_s.u))

    mc_mean = float(np.mean(f_samples))
    mc_std = float(np.std(f_samples, ddof=1))
    rel_mean = abs(ev.mean_f - mc_mean) / mc_mean
    rel_std = abs(ev.std_f - mc_std) / mc_std
    print(f"Perturbation: mean={ev.mean_f:.4f}, std={ev.std_f:.4f} | MC: mean={mc_mean:.4f}, std={mc_std:.4f}")
    assert rel_mean < 0.02, f"Mean UQ mismatch vs MC: {rel_mean:.3%}"
    assert rel_std < 0.06, f"Std UQ mismatch vs MC: {rel_std:.3%}"
