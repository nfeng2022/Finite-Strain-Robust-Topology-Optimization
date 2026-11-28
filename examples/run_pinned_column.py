"""Example 3: Pinned Column (Deterministic & Robust Finite-Strain Topology Optimization).

Reproduces Section 7.3 & Appendix E of:
    N. Feng, G. Zhang, and K. Khandelwal (IJNME 2025, 126:e70143)
Domain: 1200 x 3600 mm, thickness = 100 mm, E = 3 MPa, nu = 0.4, volfrac = 0.25, P = -1500 N.
Demonstrates how incorporating symmetry-breaking uncertainties promotes stable double-arch
braced column designs without explicit buckling constraints.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from rto.config import (
    GeometricUQConfig,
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


def build_pinned_column_mesh(nelx: int = 60, nely: int = 180):
    """Build 1200 x 3600 mm pinned column with top roller and bottom pin."""
    Lx, Ly = 1200.0, 3600.0
    dx = Lx / nelx
    dy = Ly / nely

    # Center node at bottom (pin: ux=0, uy=0) and top (roller: ux=0)
    mid_ix = nelx // 2
    bot_mid = mid_ix
    top_mid = nely * (nelx + 1) + mid_ix

    supp_x = np.array([bot_mid, top_mid], dtype=np.int32)
    supp_y = np.array([bot_mid], dtype=np.int32)

    # Vertical load P_y = -1500 N distributed on 3 top-center nodes (-500 N each)
    load_nodes = np.array([top_mid - 1, top_mid, top_mid + 1], dtype=np.int32)
    loads = np.column_stack([
        load_nodes,
        np.zeros(len(load_nodes), dtype=np.float64),
        np.full(len(load_nodes), -1500.0 / len(load_nodes), dtype=np.float64),
    ])
    mesh = build_rect_mesh(Lx, Ly, nelx, nely, supp_x, supp_y, loads)

    # Top and bottom solid areas (~96 x 48 mm, matching Figure 37a)
    half_w = 50.0 + 1e-6
    h_solid = 48.0 + 1e-6
    solid_elems = []
    for ey in range(nely):
        yc = (ey + 0.5) * dy
        if yc <= h_solid or (Ly - yc) <= h_solid:
            for ex in range(nelx):
                xc = (ex + 0.5) * dx
                if abs(xc - 0.5 * Lx) <= half_w:
                    solid_elems.append(ey * nelx + ex)

    return mesh, np.array(solid_elems, dtype=np.int32)


def make_pinned_column_config(
    robust: bool = False,
    max_loop: int = 500,
    save_interval: int = 5,
    solid_elems: np.ndarray | None = None,
) -> ProblemConfig:
    """Create ProblemConfig for deterministic or material+geometric robust pinned column."""
    if robust:
        uq = UQConfig(
            enabled=True,
            alpha=1.0,
            material=MaterialUQConfig(
                enabled=True,
                lc=(100.0, np.inf),      # 7 KL modes (>90% spectrum, RD-2 in Table 2)
                field_mean=3.0,
                field_var=0.5625,        # Lognormal(3, 0.5625)
            ),
            geometric=GeometricUQConfig(
                enabled=True,
                lc=(400.0, np.inf),      # 2 KL modes (>90% spectrum)
                lb=0.3,
                ub=0.8,
            ),
        )
        name = "pinned_column_robust"
    else:
        uq = UQConfig(enabled=False)
        name = "pinned_column_det"

    # Continuation: pE 1.0->4.0, pL 4.0->7.0, beta 1.0->4.0 (matching MATLAB robust_to script)
    lp_p = max(8, int(round((max_loop - 140) / 30.0))) if max_loop >= 200 else 5
    lp_b = lp_p
    return ProblemConfig(
        name=name,
        material=MaterialConfig(
            E=3.0,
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
            ini_incr=0.25,
            min_incr=1e-3,
            max_incr=0.5,
            iter_d=5,
            max_iter=10,
            tol_cr=1e-12,
        ),
        opt=OptimizationConfig(
            volfrac=0.25,
            filter_radius=60.0,      # 3 elements on 60x180 mesh (matching model_property_cards.m)
            filter_enabled=True,
            continuation_enabled=True,
            lp_conti=lp_p,
            pE_ini=1.0,
            del_pE=0.1,
            pL_ini=4.0,
            del_pL=0.1,
            projection_enabled=True,
            eta=0.5,
            beta_ini=1.0,
            del_beta=0.1,
            lp_proj=lp_b,
            beta_final=4.0,
            symmetry_enabled=True,
            symmetry_type=41,        # Quarter symmetry (+)
            max_loop=max_loop,
            mma_move=0.1,            # Section 7.3 move limit = 0.1
            save_interval=save_interval,
            solid_elements=solid_elems,
        ),
    )


def run_pinned_column(
    mode: str = "both",
    nelx: int = 60,
    nely: int = 180,
    max_loop: int = 500,
    save_interval: int = 5,
    results_dir: Path | str = "results",
    anim_dir: Path | str = "docs/animations",
):
    results_dir = Path(results_dir)
    anim_dir = Path(anim_dir)
    out = {}

    if mode in ("det", "both"):
        mesh, solid_elems = build_pinned_column_mesh(nelx, nely)
        cfg = make_pinned_column_config(
            robust=False, max_loop=max_loop, save_interval=save_interval,
            solid_elems=solid_elems,
        )
        res = TopologyOptimizer(mesh, cfg).run(
            output_prefix=results_dir / "pinned_column_det", print_every=10
        )
        out["det"] = res
        generate_optimization_gif(
            res.h5_path, anim_dir / "pinned_column_det.gif",
            title="Pinned Column — Deterministic TO",
        )

    if mode in ("robust", "both"):
        mesh, solid_elems = build_pinned_column_mesh(nelx, nely)
        cfg = make_pinned_column_config(
            robust=True, max_loop=max_loop, save_interval=save_interval,
            solid_elems=solid_elems,
        )
        res = TopologyOptimizer(mesh, cfg).run(
            output_prefix=results_dir / "pinned_column_robust", print_every=10
        )
        out["robust"] = res
        generate_optimization_gif(
            res.h5_path, anim_dir / "pinned_column_robust.gif",
            title="Pinned Column — Robust TO (Mat + Geo)",
        )

    if "det" in out and "robust" in out:
        generate_comparison_gif(
            out["det"].h5_path,
            out["robust"].h5_path,
            anim_dir / "pinned_column_comparison.gif",
            example_title="Pinned Column: Deterministic vs. Robust TO",
            rob_subtitle="Robust (Material + Geometric)",
        )

    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Pinned Column TO example")
    parser.add_argument("--mode", choices=["det", "robust", "both"], default="both")
    parser.add_argument("--nelx", type=int, default=60)
    parser.add_argument("--nely", type=int, default=180)
    parser.add_argument("--max-loop", type=int, default=500)
    parser.add_argument("--save-interval", type=int, default=5)
    args = parser.parse_args()
    run_pinned_column(
        mode=args.mode, nelx=args.nelx, nely=args.nely,
        max_loop=args.max_loop, save_interval=args.save_interval,
    )
