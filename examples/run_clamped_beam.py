"""Example 2: Clamped Beam (Deterministic & Robust Finite-Strain Topology Optimization).

Reproduces Section 7.2 & Appendix D of:
    N. Feng, G. Zhang, and K. Khandelwal (IJNME 2025, 126:e70143)
Domain: 300 x 100 mm, thickness = 100 mm, E = 10 MPa, nu = 0.4, volfrac = 0.2.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from rto.config import (
    LoadUQConfig,
    MaterialConfig,
    MaterialUQConfig,
    NonlinearSolverConfig,
    OptimizationConfig,
    ProblemConfig,
    SectionConfig,
    UQConfig,
)
from rto.mesh import build_rect_mesh
from rto.optimizer import TopologyOptimizer
from rto.visualization import generate_comparison_gif, generate_optimization_gif


def build_clamped_beam_mesh(nelx: int = 120, nely: int = 40):
    """Build 300 x 100 mm double-clamped beam with top-center vertical load."""
    Lx, Ly = 300.0, 100.0
    dx = Lx / nelx
    dy = Ly / nely

    # Left & right vertical edges fully clamped (ux=0, uy=0)
    left_nodes = np.arange(nely + 1, dtype=np.int32) * (nelx + 1)
    right_nodes = left_nodes + nelx
    supp_nodes = np.concatenate([left_nodes, right_nodes])

    # Load applied over top-center 10 mm span (total vertical load = -810 N, matching 9 x -90 N)
    half_load_span = 5.0 + 1e-6
    top_nodes = nely * (nelx + 1) + np.arange(nelx + 1, dtype=np.int32)
    xs_top = np.linspace(0.0, Lx, nelx + 1)
    loaded_mask = np.abs(xs_top - 0.5 * Lx) <= half_load_span
    loaded_nodes = top_nodes[loaded_mask]

    total_fy = -810.0
    nodal_fy = total_fy / float(len(loaded_nodes))
    loads = np.column_stack([
        loaded_nodes,
        np.zeros(len(loaded_nodes), dtype=np.float64),
        np.full(len(loaded_nodes), nodal_fy, dtype=np.float64),
    ])
    mesh = build_rect_mesh(Lx, Ly, nelx, nely, supp_nodes, supp_nodes, loads)

    # Solid non-design region 10 x 3.75 mm under the load (matching Figure 33a)
    n_solid_y = max(1, int(round(3.75 / dy)))
    solid_elems = []
    for ey in range(nely - n_solid_y, nely):
        for ex in range(nelx):
            xc = (ex + 0.5) * dx
            if abs(xc - 0.5 * Lx) <= half_load_span:
                solid_elems.append(ey * nelx + ex)

    return mesh, np.array(solid_elems, dtype=np.int32), nodal_fy


def make_clamped_beam_config(
    robust: bool = False,
    max_loop: int = 550,
    save_interval: int = 5,
    solid_elems: np.ndarray | None = None,
    nodal_fy: float = -162.0,
) -> ProblemConfig:
    """Create ProblemConfig for deterministic or load+material robust clamped beam."""
    # Scale nodal load std proportionally to paper RD-2/RD-9 (CoV = 8/90 = 8.89%)
    nodal_std = abs(nodal_fy) * (8.0 / 90.0)

    if robust:
        uq = UQConfig(
            enabled=True,
            alpha=1.0,
            loading=LoadUQConfig(
                enabled=True,
                mu=(0.0, nodal_fy),
                std=(nodal_std, nodal_std),
            ),
            material=MaterialUQConfig(
                enabled=True,
                lc=(90.0, np.inf),       # 3 KL modes
                field_mean=10.0,
                field_var=4.0,           # Lognormal(10, 4)
            ),
        )
        name = "clamped_beam_robust"
    else:
        uq = UQConfig(enabled=False)
        name = "clamped_beam_det"

    lp = max(10, int(round((max_loop - 160) / 30.0))) if max_loop >= 220 else 5
    return ProblemConfig(
        name=name,
        material=MaterialConfig(
            E=10.0,
            nu=0.4,
            E_min_ratio=1e-6,
            p_simp=4.0,
            p_simpL=7.0,
            dminL=1e-6,
            interp_flag=True,
            c0=0.1,
            dc=0.02,
            beta0=120.0,
        ),
        section=SectionConfig(thickness=100.0, intp=2),
        uq=uq,
        solver=NonlinearSolverConfig(
            scheme_type=2,
            ini_incr=0.2,
            min_incr=1e-2,
            max_incr=0.25,
            iter_d=5,
            max_iter=10,
            tol_cr=1e-12,
        ),
        opt=OptimizationConfig(
            volfrac=0.2,
            filter_radius=7.5,
            filter_enabled=True,
            continuation_enabled=True,
            lp_conti=lp,
            pE_ini=1.0,
            del_pE=0.1,
            pL_ini=4.0,
            del_pL=0.1,
            projection_enabled=True,
            eta=0.5,
            beta_ini=1.0,
            del_beta=0.1,
            lp_proj=lp,
            beta_final=4.0,
            symmetry_enabled=True,
            symmetry_type=21,
            max_loop=max_loop,
            mma_move=0.25,
            save_interval=save_interval,
            solid_elements=solid_elems,
        ),
    )


def run_clamped_beam(
    mode: str = "both",
    nelx: int = 120,
    nely: int = 40,
    max_loop: int = 550,
    save_interval: int = 5,
    results_dir: Path | str = "results",
    anim_dir: Path | str = "docs/animations",
):
    results_dir = Path(results_dir)
    anim_dir = Path(anim_dir)
    out = {}

    if mode in ("det", "both"):
        mesh, solid_elems, nodal_fy = build_clamped_beam_mesh(nelx, nely)
        cfg = make_clamped_beam_config(
            robust=False, max_loop=max_loop, save_interval=save_interval,
            solid_elems=solid_elems, nodal_fy=nodal_fy,
        )
        res = TopologyOptimizer(mesh, cfg).run(
            output_prefix=results_dir / "clamped_beam_det", print_every=10
        )
        out["det"] = res
        generate_optimization_gif(
            res.h5_path, anim_dir / "clamped_beam_det.gif",
            title="Clamped Beam — Deterministic TO",
        )

    if mode in ("robust", "both"):
        mesh, solid_elems, nodal_fy = build_clamped_beam_mesh(nelx, nely)
        cfg = make_clamped_beam_config(
            robust=True, max_loop=max_loop, save_interval=save_interval,
            solid_elems=solid_elems, nodal_fy=nodal_fy,
        )
        res = TopologyOptimizer(mesh, cfg).run(
            output_prefix=results_dir / "clamped_beam_robust", print_every=10
        )
        out["robust"] = res
        generate_optimization_gif(
            res.h5_path, anim_dir / "clamped_beam_robust.gif",
            title="Clamped Beam — Robust TO (Load + Material)",
        )

    if "det" in out and "robust" in out:
        generate_comparison_gif(
            out["det"].h5_path,
            out["robust"].h5_path,
            anim_dir / "clamped_beam_comparison.gif",
            example_title="Clamped Beam: Deterministic vs. Robust TO",
            rob_subtitle="Robust (Load + Material)",
        )

    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Clamped Beam TO example")
    parser.add_argument("--mode", choices=["det", "robust", "both"], default="both")
    parser.add_argument("--nelx", type=int, default=120)
    parser.add_argument("--nely", type=int, default=40)
    parser.add_argument("--max-loop", type=int, default=550)
    parser.add_argument("--save-interval", type=int, default=5)
    args = parser.parse_args()
    run_clamped_beam(
        mode=args.mode, nelx=args.nelx, nely=args.nely,
        max_loop=args.max_loop, save_interval=args.save_interval,
    )
