"""Real-time convergence and statistics logger for finite-strain topology optimization.

Writes a line-buffered `.log` file recording:
  1. Complete problem, mesh, material, UQ (KL spectrum), solver, and MMA header.
  2. Per-iteration nonlinear FEM Newton-Raphson convergence tables (energy norm,
     residual force norm, displacement increment norm) showing quadratic convergence,
     adaptive load-step cutbacks, and adaptive LEI cutoff (`c`) updates.
  3. Per-iteration UQ and optimization statistics matching the MATLAB output format
     (`It.`, `f0`, `E[f0]`, `Std[f0]`, `Vol`, `pE`, `pL`, `beta`, `tolf`, `tolx_inf`,
     `tolx_2`, and per-stage wall times).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional, TextIO, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from .config import ProblemConfig
    from .mesh import FEMesh
    from .nonlinear_solver import FEASolution
    from .random_field import UQData
    from .uq_sensitivity import EvaluationResult


# =============================================================================
# === REAL-TIME CONVERGENCE & STATISTICS LOGGER ===
# =============================================================================


class OptimizationLogger:
    """Line-buffered file logger for real-time FEM and optimization monitoring."""

    # --- Sub-step: File Lifecycle & Context Manager ---

    def __init__(self, log_path: str | Path) -> None:
        """Open a line-buffered UTF-8 log file, creating parent directories if needed."""
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp: Optional[TextIO] = self.path.open("w", encoding="utf-8", buffering=1)

    def write_line(self, text: str = "") -> None:
        """Write a single line and flush immediately so `tail -f` stays live."""
        if self._fp is None or self._fp.closed:
            return
        self._fp.write(text + "\n")
        self._fp.flush()

    def close(self) -> None:
        """Flush and close the underlying log file stream."""
        if self._fp is not None and not self._fp.closed:
            self._fp.flush()
            self._fp.close()
        self._fp = None

    def __enter__(self) -> "OptimizationLogger":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            self.write_line("")
            self.write_line("=" * 88)
            self.write_line(f"RUN INTERRUPTED / FAILED: {exc_type.__name__}: {exc_val}")
            self.write_line("=" * 88)
        self.close()

    # --- Sub-step: Run Header (Full Problem, Mesh, Material, UQ, Solver & MMA Summary) ---

    def write_header(
        self,
        mesh: "FEMesh",
        cfg: "ProblemConfig",
        uq_data: "UQData",
        solid_count: int = 0,
        output_prefix: Optional[str | Path] = None,
    ) -> None:
        """Write a structured run header summarizing all model, UQ, solver, and MMA settings."""
        # Extract config sections and human-readable labels
        mat = cfg.material
        sec = cfg.section
        sol = cfg.solver
        opt = cfg.opt
        uq = cfg.uq
        mode = "ROBUST" if uq.any_active else "DETERMINISTIC"
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        Lx = float(mesh.coords[:, 0].max() - mesh.coords[:, 0].min())
        Ly = float(mesh.coords[:, 1].max() - mesh.coords[:, 1].min())
        norm_type = "Residual Force Norm ||R||_2" if sol.tol_rforce else "Energy Norm |du^T R|"
        scheme_name = "Fixed Load Steps" if sol.scheme_type == 1 else "Adaptive Load Control"

        # Case metadata banner
        self.write_line("=" * 88)
        self.write_line("  FINITE-STRAIN ROBUST TOPOLOGY OPTIMIZATION (RTO) — RUN LOG")
        self.write_line("=" * 88)
        self.write_line(f"  Case Name       : {cfg.name}")
        self.write_line(f"  Mode            : {mode}")
        self.write_line(f"  Started At      : {now}")
        if output_prefix is not None:
            self.write_line(f"  Output Prefix   : {Path(output_prefix).resolve()}")
        self.write_line(f"  Log File        : {self.path.resolve()}")
        self.write_line("-" * 88)

        # Mesh, section, material, and nonlinear solver summary
        self.write_line("  [Mesh & Section]")
        self.write_line(
            f"    Domain        : {Lx:.4g} x {Ly:.4g} mm | Thickness = {sec.thickness:.4g} mm | "
            f"Gauss = {sec.intp}x{sec.intp}"
        )
        self.write_line(
            f"    Discretization: {mesh.nelx} x {mesh.nely} Q4 ({mesh.nele} elems, "
            f"{mesh.nnodes} nodes, {mesh.ndof} DOFs, {len(mesh.free_dof)} free DOFs)"
        )
        self.write_line(
            f"    Fixed Solid   : {solid_count} elements | Loaded Nodes: {len(mesh.nodal_loads)}"
        )
        self.write_line("  [Material & Linear Energy Interpolation]")
        self.write_line(
            f"    Neo-Hookean   : E = {mat.E:.6g} MPa, nu = {mat.nu:.4g}, "
            f"E_min = {mat.E_min:.3e}, dminL = {mat.dminL:.3e}"
        )
        self.write_line(
            f"    SIMP & LEI    : pE_final = {mat.p_simp:.2f}, pL_final = {mat.p_simpL:.2f}, "
            f"interp = {mat.interp_flag}, c0 = {mat.c0:.3f}, dc = {mat.dc:.3f}, "
            f"c_max = {mat.c_max:.3f}, beta0 = {mat.beta0:.1f}"
        )
        self.write_line("  [Nonlinear FEM Solver]")
        self.write_line(
            f"    Scheme        : {scheme_name} (scheme_type={sol.scheme_type}) | "
            f"ini_incr={sol.ini_incr:.4g}, min_incr={sol.min_incr:.4g}, max_incr={sol.max_incr:.4g}"
        )
        self.write_line(
            f"    Newton-Raphson: max_iter = {sol.max_iter}, tol_cr = {sol.tol_cr:.3e}, "
            f"criterion = {norm_type}"
        )

        # Stochastic uncertainty quantification summary (if enabled)
        if uq.any_active:
            self.write_line("  [Uncertainty Quantification (2nd-Order Perturbation)]")
            self.write_line(
                f"    Total RVs     : m = {uq_data.m} (load={uq_data.m1}, mat={uq_data.m2}, "
                f"geo={uq_data.m3}) | alpha = {uq.alpha:.4g}"
            )
            if uq_data.flg_loading:
                self.write_line(
                    f"    Loading UQ    : mu = ({uq.loading.mu[0]:.4g}, {uq.loading.mu[1]:.4g}), "
                    f"std = ({uq.loading.std[0]:.4e}, {uq.loading.std[1]:.4e})"
                )
            if uq_data.flg_material:
                self.write_line(
                    f"    Material UQ   : Lognormal(mean={uq.material.field_mean:.4g}, "
                    f"var={uq.material.field_var:.4g}), lc = ({uq.material.lc[0]}, {uq.material.lc[1]}), "
                    f"m2 = {uq_data.m2}"
                )
            if uq_data.flg_geometric:
                eta0_val = 0.5 * (uq.geometric.lb + uq.geometric.ub)
                self.write_line(
                    f"    Geometric UQ  : Uniform[{uq.geometric.lb:.3g}, {uq.geometric.ub:.3g}] "
                    f"(eta0={eta0_val:.3g}), lc = ({uq.geometric.lc[0]}, {uq.geometric.lc[1]}), "
                    f"m3 = {uq_data.m3}"
                )

        # Optimization, filter, continuation, projection, and MMA settings
        self.write_line("  [Optimization, Continuation, Projection & MMA]")
        self.write_line(
            f"    Target Vol    : {opt.volfrac:.4f} | Filter: enabled={opt.filter_enabled}, "
            f"r={opt.filter_radius:.4g} ({opt.filter_type}) | "
            f"Symmetry: enabled={opt.symmetry_enabled}, type={opt.symmetry_type}"
        )
        self.write_line(
            f"    Continuation  : enabled={opt.continuation_enabled}, lp={opt.lp_conti}, "
            f"pE:{opt.pE_ini:.2f}->{mat.p_simp:.2f} (+{opt.del_pE:.2f}), "
            f"pL:{opt.pL_ini:.2f}->{mat.p_simpL:.2f} (+{opt.del_pL:.2f})"
        )
        eta_used = (
            0.5 * (uq_data.geo_lb + uq_data.geo_ub) if uq_data.flg_geometric else opt.eta
        )
        eff_delay = bool(
            opt.projection_after_continuation
            and opt.continuation_enabled
            and not uq_data.flg_geometric
        )
        self.write_line(
            f"    Projection    : enabled={opt.projection_enabled}, eta={eta_used:.3f}, "
            f"after_conti={opt.projection_after_continuation} (effective={eff_delay}), "
            f"lp={opt.lp_proj}, beta:{opt.beta_ini:.2f}->{opt.beta_final:.2f} (+{opt.del_beta:.2f})"
        )
        self.write_line(
            f"    MMA & Limits  : max_loop={opt.max_loop}, move={opt.mma_move:.3g}, "
            f"c_MMA={opt.mma_c:.4g}, tol_f={opt.tol_f:.2e}, tol_x={opt.tol_x:.2e}, "
            f"save_interval={opt.save_interval}"
        )
        self.write_line("=" * 88)
        self.write_line("")

    # --- Sub-step: Per-Iteration Banners, FEM Load-Step Summary & OPT Metrics ---

    def write_iteration_banner(
        self, loop: int, max_loop: int, pE: float, pEL: float, beta: float
    ) -> None:
        """Print a visual divider marking the start of optimization iteration ``loop``."""
        self.write_line("=" * 88)
        self.write_line(
            f"OPTIMIZATION ITERATION {loop:4d} / {max_loop:4d}  "
            f"[pE = {pE:.2f} | pL = {pEL:.2f} | beta = {beta:.2f}]"
        )
        self.write_line("=" * 88)

    def write_fea_summary(self, fea: "FEASolution") -> None:
        """Write MATLAB-style load-step summary table after nonlinear FEA completes."""
        self.write_line("-" * 80)
        self.write_line(
            f"{'Step #':>8s}  {'Load Ratio':>11s}  {'dLambda':>9s}  "
            f"{'NR Iters':>9s}  {'Final Tol':>14s}  {'Status':<16s}"
        )
        self.write_line("-" * 80)
        for rec in fea.step_history:
            if rec.converged:
                status = "CONVERGED"
            elif rec.distorted:
                status = "DISTORTED (detF)"
            else:
                status = "NO CONVERGENCE"
            self.write_line(
                f"{rec.step_index:8d}  {rec.load_ratio:11.5f}  {rec.delta_lambda:9.5f}  "
                f"{len(rec.nr_iters):9d}  {rec.final_tol:14.4E}  {status:<16s}"
            )
        self.write_line("-" * 80)
        self.write_line(
            f"  FEM Converged: {fea.num_load_steps} load steps | "
            f"{fea.total_nr_iters} total NR iters | "
            f"c = {float(fea.c_vec[0]):.3f} (c_upd = {fea.num_c_updates}) | "
            f"FEA time = {fea.solve_time:.3f}s"
        )

    def write_opt_stats(
        self,
        loop: int,
        ev: "EvaluationResult",
        vol: float,
        pE: float,
        pEL: float,
        beta: float,
        change_f: float,
        change_xinf: float,
        change_x2: float,
        dt_total: float,
        is_robust: bool,
    ) -> None:
        """Write MATLAB-style optimization summary line with objective, volume, and timings."""
        if is_robust:
            obj_part = (
                f"f0.: {ev.objective:12.4f} "
                f"(E[f0]: {ev.mean_f:11.4f}, Std[f0]: {ev.std_f:10.4f}, nom: {ev.f0_nominal:11.4f})"
            )
        else:
            obj_part = f"f0.: {ev.objective:12.4f}"

        self.write_line(
            f"  OPT | It.: {loop:4d} | {obj_part} | f1(Vol).: {vol:.5f} | "
            f"tolf.: {change_f:.3e} | tolx_inf.: {change_xinf:.3e} | tolx_2.: {change_x2:.3e}"
        )
        self.write_line(
            f"      | pE: {pE:.2f} | pL: {pEL:.2f} | beta: {beta:.2f} | "
            f"c: {float(ev.fea.c_vec[0]):.3f} (c_upd: {ev.fea.num_c_updates}) | "
            f"Time: {dt_total:.3f}s (FEA: {ev.fea_time:.3f}s, UQ+Adj: {ev.uq_adj_time:.3f}s)"
        )
        self.write_line("")

    # --- Sub-step: Run Completion Footer ---

    def write_footer(
        self,
        total_iters: int,
        stop_reason: str,
        ev: "EvaluationResult",
        vol: float,
        elapsed: float,
        is_robust: bool,
        h5_path: Optional[Path] = None,
        xmf_path: Optional[Path] = None,
    ) -> None:
        """Write final summary block with total wall time, converged metrics, and output paths."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.write_line("=" * 88)
        self.write_line("  OPTIMIZATION COMPLETED")
        self.write_line("=" * 88)
        self.write_line(f"  Finished At      : {now}")
        self.write_line(f"  Stop Reason      : {stop_reason}")
        self.write_line(f"  Total Iterations : {total_iters}")
        self.write_line(f"  Total Wall Time  : {elapsed:.2f} s ({elapsed / max(total_iters, 1):.3f} s/iter)")
        self.write_line(f"  Final Objective  : {ev.objective:.6f}")
        if is_robust:
            self.write_line(f"    E[f0] (Mean)   : {ev.mean_f:.6f}")
            self.write_line(f"    Std[f0]        : {ev.std_f:.6f}")
            self.write_line(f"    Nominal f0     : {ev.f0_nominal:.6f}")
        self.write_line(f"  Final Volume     : {vol:.6f}")
        if h5_path is not None:
            self.write_line(f"  HDF5 Archive     : {Path(h5_path).resolve()}")
        if xmf_path is not None:
            self.write_line(f"  ParaView XDMF    : {Path(xmf_path).resolve()}")
        self.write_line(f"  Convergence Log  : {self.path.resolve()}")
        self.write_line("=" * 88)
