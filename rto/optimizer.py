"""Main topology optimization driver for deterministic and robust finite-strain problems.

Orchestrates the full MATLAB-equivalent optimization workflow (OPTIMIZATION_*.m):
  1. Precompute uniform Q4 element matrices, KL uncertainty basis (UQData),
     density filter matrix H, and geometrical symmetry operator.
  2. Build piecewise-constant continuation schedules for SIMP exponents (pE, pL)
     and Heaviside projection sharpness (beta), optionally delaying projection
     until SIMP continuation completes (unless geometric UQ requires eta from iter 1).
  3. Main MMA optimization loop:
       - Apply sensitivity chain rule through Heaviside projection and density filter
       - Map active design variables/gradients through symmetry subspace -> MMA update
       - Filter & project updated densities -> nonlinear FEA + UQ + adjoint sensitivity
       - Stream live convergence logs (.log) and HDF5/XDMF ParaView snapshots (.h5/.xmf)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional
import numpy as np

from .config import ProblemConfig
from .element import build_element_data
from .filters import SymmetryOperator, build_density_filter, heaviside_project
from .io_xdmf import HDF5XDMFWriter
from .logger import OptimizationLogger
from .mesh import FEMesh
from .mma import mmasub
from .random_field import UQData, prepare_uq_data
from .uq_sensitivity import evaluate_deterministic, evaluate_robust


# =============================================================================
# === OPTIMIZATION RESULT DATA CONTAINER ===
# =============================================================================


@dataclass
class OptimizationResult:
    """Summary output returned after running TopologyOptimizer."""

    x_design: np.ndarray            # (nele,) final mathematical design variables x in [0, 1]
    x_filtered: np.ndarray          # (nele,) density-filtered variables x_tilde = H x
    x_phys: np.ndarray              # (nele,) physical densities rho after Heaviside projection
    u_final: np.ndarray             # (ndof,) converged final displacement vector at full load
    history: Dict[str, np.ndarray]  # Per-iteration scalar convergence histories
    h5_path: Optional[Path]         # Path to HDF5 archive (.h5), or None if not written
    xmf_path: Optional[Path]        # Path to ParaView XDMF collection (.xmf), or None
    elapsed_seconds: float          # Total wall-clock runtime of the optimization [s]
    log_path: Optional[Path] = None # Path to real-time convergence log (.log), or None


# =============================================================================
# === CONTINUATION & PROJECTION SCHEDULE BUILDERS ===
# =============================================================================


def _continuation_duration(ini: float, final: float, step: float, lp: int) -> int:
    """Return number of iterations required to complete all continuation stages."""
    if step <= 0.0 or final <= ini or lp <= 0:
        return 0
    n_steps = int(np.floor((final - ini) / step + 1e-9)) + 1
    return n_steps * lp


def _build_projection_schedule(
    opt, mat, geo_uq_active: bool, max_loop: int
):
    """Build per-iteration (proj_active_sched, beta_sched, start_iter_1based, overridden).

    When ``opt.projection_after_continuation`` is True and geometric uncertainty is OFF,
    Heaviside projection stays inactive (``beta = 0``) until the SIMP continuation scheme
    completes, then activates at ``beta_ini`` and steps by ``+del_beta`` every ``lp_proj``
    iterations up to ``beta_final``. When geometric uncertainty is ON, the cutoff value
    ``eta`` models the geometric uncertainty field, so projection must stay active from
    iteration 1 and the delayed option is automatically overridden.
    """
    # --- Sub-step: Handle disabled projection ---
    if not opt.projection_enabled:
        return (
            np.zeros(max_loop, dtype=bool),
            np.zeros(max_loop, dtype=np.float64),
            0,
            False,
        )

    # --- Sub-step: Determine whether delayed projection is active or overridden by geometric UQ ---
    overridden = bool(opt.projection_after_continuation and geo_uq_active)
    delay_proj = bool(
        opt.projection_after_continuation
        and opt.continuation_enabled
        and not geo_uq_active
    )

    start_idx = 0
    if delay_proj:
        start_idx = max(
            _continuation_duration(opt.pE_ini, mat.p_simp, opt.del_pE, opt.lp_conti),
            _continuation_duration(opt.pL_ini, mat.p_simpL, opt.del_pL, opt.lp_conti),
        )

    # --- Sub-step: Populate boolean activation mask and beta continuation array ---
    proj_active = np.zeros(max_loop, dtype=bool)
    beta_sched = np.zeros(max_loop, dtype=np.float64)
    if start_idx < max_loop:
        rem = max_loop - start_idx
        proj_active[start_idx:] = True
        beta_sched[start_idx:] = _build_continuation_schedule(
            opt.beta_ini, opt.beta_final, opt.del_beta, opt.lp_proj, rem
        )
    return proj_active, beta_sched, start_idx + 1, overridden


def _build_continuation_schedule(
    ini: float, final: float, step: float, lp: int, max_loop: int
) -> np.ndarray:
    """Build piecewise-constant continuation schedule matching MATLAB kron(ini:step:final, ones(lp,1))."""
    if step <= 0.0 or final <= ini:
        return np.full(max_loop, final, dtype=np.float64)
    n_steps = int(np.floor((final - ini) / step + 1e-9)) + 1
    levels = ini + np.arange(n_steps, dtype=np.float64) * step
    levels = np.minimum(levels, final)
    sched = np.repeat(levels, lp)
    if len(sched) < max_loop:
        sched = np.concatenate([sched, np.full(max_loop - len(sched), final, dtype=np.float64)])
    return sched[:max_loop]


# =============================================================================
# === UNIFIED TOPOLOGY OPTIMIZER DRIVER ===
# =============================================================================


class TopologyOptimizer:
    """Unified deterministic & robust finite-strain topology optimization driver."""

    def __init__(self, mesh: FEMesh, config: ProblemConfig) -> None:
        """Initialize reference Q4 element, UQ KL basis, density filter H, and symmetry operator."""
        self.mesh = mesh
        self.config = config

        # --- Sub-step 1: Precompute reference Q4 element shape derivatives & linear stiffness ---
        self.elem = build_element_data(
            mesh.coords[mesh.conn[0]],
            thickness=config.section.thickness,
            nu=config.material.nu,
            intp=config.section.intp,
        )

        # --- Sub-step 2: Build stochastic random-field KL decompositions & load perturbation vectors ---
        self.uq_data: UQData = prepare_uq_data(mesh, config.material, config.uq)

        # --- Sub-step 3: Build boolean masks separating fixed solid (non-design) & design elements ---
        self.solid_mask = np.zeros(mesh.nele, dtype=bool)
        if config.opt.solid_elements is not None and len(config.opt.solid_elements) > 0:
            self.solid_mask[np.asarray(config.opt.solid_elements, dtype=np.int32)] = True
        self.design_mask = ~self.solid_mask

        # --- Sub-step 4: Assemble sparse conic density filter matrix H ---
        if config.opt.filter_enabled and config.opt.filter_radius > 0.0:
            active = (
                None
                if config.opt.filter_include_solid or not np.any(self.solid_mask)
                else np.flatnonzero(self.design_mask)
            )
            self.H = build_density_filter(
                mesh.centroids,
                config.opt.filter_radius,
                filter_type=config.opt.filter_type,
                active_elements=active,
            )
        else:
            self.H = None

        # --- Sub-step 5: Build geometrical symmetry reduction/expansion operator ---
        self.symm: Optional[SymmetryOperator] = None
        if config.opt.symmetry_enabled and config.opt.symmetry_type > 0:
            self.symm = SymmetryOperator.create(
                mesh.nelx, mesh.nely, config.opt.symmetry_type
            )

    def _apply_filter_and_projection(
        self, x_design: np.ndarray, proj_active: bool, beta_proj: float
    ):
        """Map raw design variables x -> filtered x_filt -> physical density x_phys (and drho/dx_filt)."""
        # --- Sub-step: Enforce fixed solid elements and apply linear density filter H ---
        x_eff = x_design.copy()
        if np.any(self.solid_mask):
            x_eff[self.solid_mask] = 1.0

        if self.H is not None:
            x_filt = self.H @ x_eff
        else:
            x_filt = x_eff.copy()

        if np.any(self.solid_mask):
            x_filt[self.solid_mask] = 1.0

        # --- Sub-step: Select effective Heaviside cutoff eta_eff and apply smooth projection ---
        # When geometric uncertainty is active, both FEA/UQ (at xi=0, Eq. 21) and the volume
        # constraint use the nominal cutoff eta0 = 0.5*(lb + ub) (matching MATLAB OPTIMIZATION_*.m
        # and Paper Fig. 20b). Otherwise use opt.eta (default 0.5).
        eta_eff = (
            0.5 * (self.uq_data.geo_lb + self.uq_data.geo_ub)
            if self.uq_data.flg_geometric
            else self.config.opt.eta
        )

        if proj_active:
            x_phys, drho_dfilt = heaviside_project(x_filt, beta_proj, eta_eff)
        else:
            x_phys = x_filt.copy()
            drho_dfilt = np.ones_like(x_filt)

        # Keep fixed solid non-design elements locked at density 1.0 with zero derivative
        if np.any(self.solid_mask):
            x_phys[self.solid_mask] = 1.0
            drho_dfilt[self.solid_mask] = 0.0

        return x_filt, x_phys, drho_dfilt, x_phys, drho_dfilt

    def run(
        self,
        output_prefix: Optional[str | Path] = None,
        print_every: int = 1,
        write_log: bool = True,
        log_path: Optional[str | Path] = None,
        log_fea_every: int = 1,
    ) -> OptimizationResult:
        """Execute the full topology optimization loop until convergence or max_loop."""
        t0 = time.perf_counter()
        cfg = self.config
        opt = cfg.opt
        mat = cfg.material
        nele = self.mesh.nele
        max_loop = opt.max_loop
        is_robust = cfg.uq.any_active

        # =====================================================================
        # --- Section 1: Build SIMP Continuation & Heaviside Projection Schedules ---
        # =====================================================================
        # Continuation schedules (0-indexed for loop = 1..max_loop)
        if opt.continuation_enabled:
            pE_sched = _build_continuation_schedule(
                opt.pE_ini, mat.p_simp, opt.del_pE, opt.lp_conti, max_loop
            )
            pL_sched = _build_continuation_schedule(
                opt.pL_ini, mat.p_simpL, opt.del_pL, opt.lp_conti, max_loop
            )
        else:
            pE_sched = np.full(max_loop, mat.p_simp, dtype=np.float64)
            pL_sched = np.full(max_loop, mat.p_simpL, dtype=np.float64)

        geo_uq_active = bool(self.uq_data.flg_geometric)
        proj_active_sched, beta_sched, proj_start_iter, proj_overridden = (
            _build_projection_schedule(opt, mat, geo_uq_active, max_loop)
        )
        if proj_overridden:
            print(
                f"[{cfg.name}] [Projection] projection_after_continuation=True overridden to False "
                f"because geometric uncertainty uses the projection cutoff eta from iteration 1."
            )
        elif opt.projection_enabled and proj_start_iter > 1:
            print(
                f"[{cfg.name}] [Projection] Delayed until continuation completes "
                f"(projection activates at iter {proj_start_iter}: beta {opt.beta_ini:.2f} -> {opt.beta_final:.2f})."
            )

        # =====================================================================
        # --- Section 2: Initialize Design Variables, MMA Bounds & Volume Gradient ---
        # =====================================================================
        x = np.full(nele, opt.volfrac, dtype=np.float64)
        if np.any(self.solid_mask):
            x[self.solid_mask] = 1.0
        if self.symm is not None:
            x = self.symm.symmetrize(x)

        xmin = np.zeros(nele, dtype=np.float64)
        xmax = np.ones(nele, dtype=np.float64)
        if np.any(self.solid_mask):
            xmin[self.solid_mask] = 1.0
            xmax[self.solid_mask] = 1.0

        xold1 = x.copy()
        xold2 = x.copy()
        low = xmin.copy()
        upp = xmax.copy()

        # Constant volume constraint gradient df1/dx_phys = 1 / (nele * volfrac)
        dv = np.full(nele, 1.0 / (nele * opt.volfrac), dtype=np.float64)

        # =====================================================================
        # --- Section 3: Initialize HDF5/XDMF Writer, Live Logger & History Buffers ---
        # =====================================================================
        writer: Optional[HDF5XDMFWriter] = None
        if output_prefix is not None:
            writer = HDF5XDMFWriter(output_prefix, self.mesh, cfg, self.uq_data)

        # Live FEM + optimization convergence log file (.log)
        resolved_log_path: Optional[Path] = None
        if write_log:
            if log_path is not None:
                resolved_log_path = Path(log_path)
            elif output_prefix is not None:
                resolved_log_path = Path(output_prefix).with_suffix(".log")
        logger: Optional[OptimizationLogger] = (
            OptimizationLogger(resolved_log_path) if resolved_log_path is not None else None
        )

        if is_robust:
            print(
                f"[{cfg.name}] Robust TO | nele={nele} ({self.mesh.nelx}x{self.mesh.nely}) | "
                f"m={self.uq_data.m} (load={self.uq_data.m1}, mat={self.uq_data.m2}, geo={self.uq_data.m3}) | "
                f"alpha={cfg.uq.alpha}"
            )
        else:
            print(
                f"[{cfg.name}] Deterministic TO | nele={nele} ({self.mesh.nelx}x{self.mesh.nely})"
            )
        if logger is not None:
            print(f"[{cfg.name}] Writing live FEM & optimization log to: {logger.path}")
            logger.write_header(
                self.mesh,
                cfg,
                self.uq_data,
                solid_count=int(np.sum(self.solid_mask)),
                output_prefix=output_prefix,
            )

        # Scalar per-iteration convergence history storage
        hist: Dict[str, List[float]] = {
            "iteration": [],
            "objective": [],
            "mean_compliance": [],
            "std_compliance": [],
            "nominal_compliance": [],
            "volume_fraction": [],
            "p_simp": [],
            "p_simpL": [],
            "beta": [],
            "num_c_updates": [],
            "change_x": [],
            "change_f": [],
            "iter_time": [],
        }

        def record(it_num, ev_res, x_d, x_f, x_p, x_v, pE_v, pEL_v, beta_v, ch_x, ch_f, dt_v):
            """Append iteration metrics to history arrays and write periodic HDF5 snapshots."""
            hist["iteration"].append(float(it_num))
            hist["objective"].append(ev_res.objective)
            hist["mean_compliance"].append(ev_res.mean_f)
            hist["std_compliance"].append(ev_res.std_f)
            hist["nominal_compliance"].append(ev_res.f0_nominal)
            hist["volume_fraction"].append(float(np.mean(x_v)))
            hist["p_simp"].append(pE_v)
            hist["p_simpL"].append(pEL_v)
            hist["beta"].append(beta_v)
            hist["num_c_updates"].append(float(ev_res.fea.num_c_updates))
            hist["change_x"].append(ch_x)
            hist["change_f"].append(ch_f)
            hist["iter_time"].append(dt_v)
            if writer is not None and (
                it_num == 1
                or it_num == max_loop
                or it_num % opt.save_interval == 0
            ):
                writer.write_snapshot(
                    it_num, x_d, x_f, x_p, ev_res.fea.u,
                    ev_res.fea.eleEnergy, ev_res.fea.eleP, ev_res.df0_dxPhys,
                )

        # =====================================================================
        # --- Section 4: Optional UQ Continuation Stabilization (Snap-Through Guard) ---
        # =====================================================================
        stop_reason = f"Reached max_loop ({max_loop})"
        # Temporarily elevates alpha and/or load std during early continuation for severe
        # snap-through bifurcations (e.g., Clamped Beam RD-7 with target alpha = 0),
        # then restores exact target UQ parameters after alpha_conti_switch_iter.
        target_alpha = float(cfg.uq.alpha)
        base_load_chol = self.uq_data.load_chol.copy()
        base_g_ext1_load = self.uq_data.g_ext1[:, : self.uq_data.m1].copy() if self.uq_data.m1 > 0 else None
        use_uq_conti = (
            is_robust
            and opt.alpha_conti_init is not None
            and opt.alpha_conti_switch_iter > 0
        )
        uq_conti_active = False
        if use_uq_conti:
            cfg.uq.alpha = float(opt.alpha_conti_init)
            if self.uq_data.m1 > 0 and abs(opt.load_std_conti_scale - 1.0) > 1e-12:
                self.uq_data.load_chol = base_load_chol * float(opt.load_std_conti_scale)
                self.uq_data.g_ext1[:, : self.uq_data.m1] = (
                    base_g_ext1_load * float(opt.load_std_conti_scale)
                )
            uq_conti_active = True
            if logger is not None:
                logger.write_line(
                    f"[UQ Continuation] Stabilizing early continuation (iters 1..{opt.alpha_conti_switch_iter}) "
                    f"with alpha={cfg.uq.alpha:.2f}, load_std_scale={opt.load_std_conti_scale:.4f}; "
                    f"switching to exact target alpha={target_alpha:.2f}, load_std_scale=1.0000 at iter "
                    f"{opt.alpha_conti_switch_iter + 1}."
                )

        try:
            # =================================================================
            # --- Section 5: Initial Design Evaluation (Iteration 1) ---
            # =================================================================
            t_it = time.perf_counter()
            proj_active_init = bool(proj_active_sched[0])
            beta_init = float(beta_sched[0]) if proj_active_init else 0.0
            x_filt, x_phys, drho_dfilt, x_vol, dvol_dfilt = self._apply_filter_and_projection(
                x, proj_active_init, beta_init
            )
            pE = float(pE_sched[0])
            pEL = float(pL_sched[0])

            log_fea_1 = (logger is not None) and (log_fea_every > 0)
            if logger is not None:
                logger.write_iteration_banner(1, max_loop, pE, pEL, beta_init)

            if is_robust:
                ev = evaluate_robust(
                    x_phys, x_filt, beta_init, proj_active_init,
                    self.mesh, self.elem, mat, cfg.uq, self.uq_data, cfg.solver, pE, pEL,
                    log_fn=(logger.write_line if log_fea_1 else None),
                )
            else:
                ev = evaluate_deterministic(
                    x_phys, self.mesh, self.elem, mat, cfg.solver, pE, pEL,
                    log_fn=(logger.write_line if log_fea_1 else None),
                )

            # Fix objective normalization factor f0_scale = 1 / |f0(iter=1)| for MMA stability
            f0 = ev.objective
            df0_phys = ev.df0_dxPhys
            f0_scale = 1.0 / max(abs(f0), 1e-12)
            vol_cur = float(np.mean(x_vol))
            dt_it = time.perf_counter() - t_it

            record(1, ev, x, x_filt, x_phys, x_vol, pE, pEL, beta_init, 1.0, 1.0, dt_it)
            if logger is not None:
                if log_fea_1:
                    logger.write_fea_summary(ev.fea)
                logger.write_opt_stats(
                    1, ev, vol_cur, pE, pEL, beta_init, 1.0, 1.0, 1.0, dt_it, is_robust
                )
            if print_every > 0:
                print(
                    f"  It:{1:4d} | f0:{f0:11.4f} (E:{ev.mean_f:9.4f}, S:{ev.std_f:8.4f}) | "
                    f"vol:{vol_cur:.4f} | pE:{pE:.1f} beta:{beta_init:.1f} | "
                    f"c_upd:{ev.fea.num_c_updates} | {dt_it:.2f}s"
                )

            change_x = 1.0
            change_f = 1.0
            f0_scaled_prev = f0_scale * f0
            c_prev_used = float(ev.fea.c_vec[0])

            # =================================================================
            # --- Section 6: Main Topology Optimization Loop (Iterations 2..max_loop) ---
            # =================================================================
            for loop in range(2, max_loop + 1):
                # Check outer stopping criteria on objective and design-variable changes
                if change_f <= opt.tol_f and change_x <= opt.tol_x:
                    stop_reason = (
                        f"Converged (tolf={change_f:.3e} <= {opt.tol_f:.2e}, "
                        f"tolx_inf={change_x:.3e} <= {opt.tol_x:.2e})"
                    )
                    break
                t_it = time.perf_counter()

                # --- Sub-step 6a: Apply chain rule through Heaviside projection and density filter ---
                f0_scaled = f0_scale * f0
                df0 = f0_scale * df0_phys.copy()
                fi = np.array([float(np.sum(x_vol)) / (nele * opt.volfrac) - 1.0], dtype=np.float64)
                dfi = dv.copy()

                # Projection chain rule: d(.)/dx_filt = d(.)/dx_phys * dx_phys/dx_filt
                df0 = df0 * drho_dfilt
                dfi = dfi * dvol_dfilt

                # Density filter chain rule: d(.)/dx = H^T * d(.)/dx_filt
                if self.H is not None:
                    df0 = self.H.T @ df0
                    dfi = self.H.T @ dfi

                # Zero out sensitivities on fixed solid non-design elements
                if np.any(self.solid_mask):
                    df0[self.solid_mask] = 0.0
                    dfi[self.solid_mask] = 0.0

                # --- Sub-step 6b: MMA design update (in reduced symmetry subspace if symmetry is enabled) ---
                # Pass only active design variables to avoid xmin == xmax == 1 division by zero.
                if self.symm is not None:
                    x_s = self.symm.forward_vars(x)
                    xmin_s = self.symm.forward_vars(xmin)
                    xmax_s = self.symm.forward_vars(xmax)
                    xold1_s = self.symm.forward_vars(xold1)
                    xold2_s = self.symm.forward_vars(xold2)
                    low_s = self.symm.forward_vars(low)
                    upp_s = self.symm.forward_vars(upp)
                    df0_s = self.symm.forward_grads(df0)
                    dfi_s = self.symm.forward_grads(dfi)

                    active_s = (xmax_s - xmin_s) > 1e-12
                    xmma_s = x_s.copy()
                    if np.any(active_s):
                        x_upd, l_upd, u_upd = mmasub(
                            1, int(np.sum(active_s)), loop,
                            x_s[active_s], xmin_s[active_s], xmax_s[active_s],
                            xold1_s[active_s], xold2_s[active_s],
                            f0_scaled, df0_s[active_s], fi, dfi_s[active_s][None, :],
                            low_s[active_s], upp_s[active_s],
                            c=np.array([opt.mma_c]), move=opt.mma_move,
                        )
                        xmma_s[active_s] = x_upd
                        low_s[active_s] = l_upd
                        upp_s[active_s] = u_upd

                    xmma = self.symm.backward_vars(xmma_s)
                    low = self.symm.backward_vars(low_s)
                    upp = self.symm.backward_vars(upp_s)
                else:
                    active = self.design_mask
                    xmma = x.copy()
                    if np.any(active):
                        x_upd, l_upd, u_upd = mmasub(
                            1, int(np.sum(active)), loop,
                            x[active], xmin[active], xmax[active],
                            xold1[active], xold2[active],
                            f0_scaled, df0[active], fi, dfi[active][None, :],
                            low[active], upp[active],
                            c=np.array([opt.mma_c]), move=opt.mma_move,
                        )
                        xmma[active] = x_upd
                        low[active] = l_upd
                        upp[active] = u_upd

                if np.any(self.solid_mask):
                    xmma[self.solid_mask] = 1.0

                xold2 = xold1
                xold1 = x
                x = xmma

                # --- Sub-step 6c: Advance UQ continuation, SIMP exponents (pE, pL), and projection beta ---
                if uq_conti_active and loop > opt.alpha_conti_switch_iter:
                    cfg.uq.alpha = target_alpha
                    if self.uq_data.m1 > 0:
                        self.uq_data.load_chol = base_load_chol.copy()
                        self.uq_data.g_ext1[:, : self.uq_data.m1] = base_g_ext1_load.copy()
                    uq_conti_active = False
                    msg = (
                        f"  [UQ Continuation] Iter {loop}: switched to exact target UQ "
                        f"(alpha={cfg.uq.alpha:.2f}, load_std_scale=1.0000)"
                    )
                    print(msg)
                    if logger is not None:
                        logger.write_line(msg)

                pE = float(pE_sched[loop - 1])
                pEL = float(pL_sched[loop - 1])
                proj_active = bool(proj_active_sched[loop - 1])
                beta_cur = float(beta_sched[loop - 1]) if proj_active else 0.0
                if proj_active and proj_start_iter > 1 and loop == proj_start_iter:
                    pmsg = (
                        f"  [Projection] Iter {loop}: SIMP continuation complete -> activating "
                        f"Heaviside projection (eta={opt.eta:.3f}, beta={beta_cur:.2f}->{opt.beta_final:.2f})"
                    )
                    print(pmsg)
                    if logger is not None:
                        logger.write_line(pmsg)

                x_filt, x_phys, drho_dfilt, x_vol, dvol_dfilt = self._apply_filter_and_projection(
                    x, proj_active, beta_cur
                )

                log_fea = (
                    (logger is not None)
                    and (log_fea_every > 0)
                    and (loop == max_loop or loop % log_fea_every == 0)
                )
                if logger is not None:
                    logger.write_iteration_banner(loop, max_loop, pE, pEL, beta_cur)

                # --- Sub-step 6d: Nonlinear FEA, 2nd-order UQ, and analytical adjoint sensitivity ---
                # Warm-start LEI cutoff c by pulling back c_prev_used toward c0 by 0.10 per iter
                # so transient snap-through designs converge rapidly without over-linearizing later iters.
                c_try = max(mat.c0, c_prev_used - 0.10) if mat.interp_flag else mat.c0
                if is_robust:
                    ev = evaluate_robust(
                        x_phys, x_filt, beta_cur, proj_active,
                        self.mesh, self.elem, mat, cfg.uq, self.uq_data, cfg.solver, pE, pEL,
                        c_start=c_try,
                        log_fn=(logger.write_line if log_fea else None),
                    )
                else:
                    ev = evaluate_deterministic(
                        x_phys, self.mesh, self.elem, mat, cfg.solver, pE, pEL,
                        c_start=c_try,
                        log_fn=(logger.write_line if log_fea else None),
                    )
                c_prev_used = float(ev.fea.c_vec[0])

                # --- Sub-step 6e: Compute convergence norms, record history & stream logs ---
                f0 = ev.objective
                df0_phys = ev.df0_dxPhys
                dx_vec = x - xold1
                change_x = float(np.max(np.abs(dx_vec)))
                change_x2 = float(np.linalg.norm(dx_vec))
                change_f = float(abs(f0_scale * f0 - f0_scaled_prev))
                f0_scaled_prev = f0_scale * f0
                vol_cur = float(np.mean(x_vol))
                dt_it = time.perf_counter() - t_it

                record(loop, ev, x, x_filt, x_phys, x_vol, pE, pEL, beta_cur, change_x, change_f, dt_it)

                if logger is not None:
                    if log_fea:
                        logger.write_fea_summary(ev.fea)
                    logger.write_opt_stats(
                        loop, ev, vol_cur, pE, pEL, beta_cur,
                        change_f, change_x, change_x2, dt_it, is_robust,
                    )

                if print_every > 0 and (loop % print_every == 0 or loop == max_loop):
                    print(
                        f"  It:{loop:4d} | f0:{f0:11.4f} (E:{ev.mean_f:9.4f}, S:{ev.std_f:8.4f}) | "
                        f"vol:{vol_cur:.4f} | pE:{pE:.1f} beta:{beta_cur:.1f} | "
                        f"dx:{change_x:.2e} | c_upd:{ev.fea.num_c_updates} | {dt_it:.2f}s"
                    )

            # =================================================================
            # --- Section 7: Finalize HDF5/XDMF Archive, Write Log Footer & Return ---
            # =================================================================
            # Ensure final snapshot is always written even if final_it % save_interval != 0
            hist_np = {k: np.asarray(v, dtype=np.float64) for k, v in hist.items()}
            h5_path = None
            xmf_path = None
            if writer is not None:
                final_it = int(hist["iteration"][-1])
                if final_it not in writer.snapshot_iters:
                    writer.write_snapshot(
                        final_it, x, x_filt, x_phys, ev.fea.u,
                        ev.fea.eleEnergy, ev.fea.eleP, ev.df0_dxPhys,
                    )
                writer.write_history(hist_np)
                h5_path = writer.h5_path
                xmf_path = writer.xmf_path
                writer.close()
                writer = None

            elapsed = time.perf_counter() - t0
            final_vol = float(np.mean(x_vol))
            if logger is not None:
                logger.write_footer(
                    total_iters=len(hist["iteration"]),
                    stop_reason=stop_reason,
                    ev=ev,
                    vol=final_vol,
                    elapsed=elapsed,
                    is_robust=is_robust,
                    h5_path=h5_path,
                    xmf_path=xmf_path,
                )
            print(f"[{cfg.name}] Finished in {elapsed:.1f}s | Final f0 = {f0:.4f} | Vol = {final_vol:.4f}")

            return OptimizationResult(
                x_design=x,
                x_filtered=x_filt,
                x_phys=x_phys,
                u_final=ev.fea.u,
                history=hist_np,
                h5_path=h5_path,
                xmf_path=xmf_path,
                elapsed_seconds=elapsed,
                log_path=resolved_log_path,
            )
        except BaseException as exc:
            if logger is not None:
                logger.write_line("")
                logger.write_line("=" * 88)
                logger.write_line(f"RUN INTERRUPTED / FAILED: {type(exc).__name__}: {exc}")
                logger.write_line("=" * 88)
            raise
        finally:
            # Always restore any temporarily scaled UQ parameters and close open file handles
            cfg.uq.alpha = target_alpha
            if self.uq_data.m1 > 0:
                self.uq_data.load_chol = base_load_chol.copy()
                self.uq_data.g_ext1[:, : self.uq_data.m1] = base_g_ext1_load.copy()
            if writer is not None:
                writer.close()
            if logger is not None:
                logger.close()
