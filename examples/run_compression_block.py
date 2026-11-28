"""Example 1: Compression Block (Deterministic & Robust Finite-Strain Topology Optimization).

Reproduces Section 7.1 of:
    N. Feng, G. Zhang, and K. Khandelwal (IJNME 2025, 126:e70143)
Domain: 300 x 300 mm, thickness = 10 mm, E = 0.85 MPa, nu = 0.4, volfrac = 0.5.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from rto.config import (
    GeometricUQConfig,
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


def build_compression_block_mesh(nelx: int = 80, nely: int = 80):
    """Build 300 x 300 mm compression block with fixed bottom and uniform top vertical load.

    Total downward load is kept equivalent to 161 * (-0.08 N) = -12.88 N from the
    160x160 benchmark so the structural stress/strain state is mesh-independent.
    """
    Lx, Ly = 300.0, 300.0
    bottom_nodes = np.arange(nelx + 1, dtype=np.int32)
    top_nodes = nely * (nelx + 1) + np.arange(nelx + 1, dtype=np.int32)

    # Match total force of 160x160 paper benchmark: 161 * (-0.08) = -12.88 N
    total_fy = -0.08 * 161.0
    nodal_fy = total_fy / float(len(top_nodes))
    loads = np.column_stack([
        top_nodes,
        np.zeros(len(top_nodes), dtype=np.float64),
        np.full(len(top_nodes), nodal_fy, dtype=np.float64),
    ])
    mesh = build_rect_mesh(Lx, Ly, nelx, nely, bottom_nodes, bottom_nodes, loads)

    # Top solid layer of height 3.75 mm (2 layers at 160x160, 1 layer at 80x80)
    n_top_solid_rows = max(1, int(round(3.75 / (Ly / nely))))
    solid_elems = []
    for ey in range(nely - n_top_solid_rows, nely):
        for ex in range(nelx):
            solid_elems.append(ey * nelx + ex)

    return mesh, np.array(solid_elems, dtype=np.int32), nodal_fy


def make_compression_block_config(
    robust: bool = False,
    nelx: int = 80,
    nely: int = 80,
    max_loop: int = 450,
    save_interval: int = 5,
    solid_elems: np.ndarray | None = None,
    nodal_fy: float = -0.159,
) -> ProblemConfig:
    """Create ProblemConfig for deterministic or multi-uncertainty robust compression block."""
    # Scale nodal load std proportionally with nodal force (same CoV as RD-10: sigma_P = 3.162e-3 / 0.08)
    load_cov_ratio = np.sqrt(1e-5) / 0.08
    nodal_std = abs(nodal_fy) * load_cov_ratio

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
                lc=(40.0, np.inf),       # 5 KL modes (>94% spectrum)
                field_mean=0.85,
                field_var=0.0625,        # Lognormal(0.85, 0.0625)
            ),
            geometric=GeometricUQConfig(
                enabled=True,
                lc=(60.0, np.inf),       # 4 KL modes (>96% spectrum)
                lb=0.3,
                ub=0.8,
            ),
        )
        name = "compression_block_robust"
    else:
        uq = UQConfig(enabled=False)
        name = "compression_block_det"

    # Continuation: pE 1.0->4.0, pL 4.0->7.0, beta 1.0->4.0
    lp = max(8, int(round((max_loop - 120) / 30.0))) if max_loop >= 200 else 5
    return ProblemConfig(
        name=name,
        material=MaterialConfig(
            E=0.85,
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
        section=SectionConfig(thickness=10.0, intp=2),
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
            volfrac=0.5,
            filter_radius=9.0,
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
            mma_move=0.5,
            save_interval=save_interval,
            solid_elements=solid_elems,
        ),
    )


def run_compression_block(
    mode: str = "both",
    nelx: int = 80,
    nely: int = 80,
    max_loop: int = 450,
    save_interval: int = 5,
    results_dir: Path | str = "results",
    anim_dir: Path | str = "docs/animations",
):
    results_dir = Path(results_dir)
    anim_dir = Path(anim_dir)
    out = {}

    if mode in ("det", "both"):
        mesh, solid_elems, nodal_fy = build_compression_block_mesh(nelx, nely)
        cfg = make_compression_block_config(
            robust=False, nelx=nelx, nely=nely, max_loop=max_loop,
            save_interval=save_interval, solid_elems=solid_elems, nodal_fy=nodal_fy,
        )
        res = TopologyOptimizer(mesh, cfg).run(
            output_prefix=results_dir / "compression_block_det", print_every=10
        )
        out["det"] = res
        generate_optimization_gif(
            res.h5_path, anim_dir / "compression_block_det.gif",
            title="Compression Block — Deterministic TO",
        )

    if mode in ("robust", "both"):
        mesh, solid_elems, nodal_fy = build_compression_block_mesh(nelx, nely)
        cfg = make_compression_block_config(
            robust=True, nelx=nelx, nely=nely, max_loop=max_loop,
            save_interval=save_interval, solid_elems=solid_elems, nodal_fy=nodal_fy,
        )
        res = TopologyOptimizer(mesh, cfg).run(
            output_prefix=results_dir / "compression_block_robust", print_every=10
        )
        out["robust"] = res
        generate_optimization_gif(
            res.h5_path, anim_dir / "compression_block_robust.gif",
            title="Compression Block — Robust TO (Load + Mat + Geo)",
        )

    if "det" in out and "robust" in out:
        generate_comparison_gif(
            out["det"].h5_path,
            out["robust"].h5_path,
            anim_dir / "compression_block_comparison.gif",
            example_title="Compression Block: Deterministic vs. Robust TO",
            rob_subtitle="Robust (Load + Mat + Geo)",
        )

    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Compression Block TO example")
    parser.add_argument("--mode", choices=["det", "robust", "both"], default="both")
    parser.add_argument("--nelx", type=int, default=80)
    parser.add_argument("--nely", type=int, default=80)
    parser.add_argument("--max-loop", type=int, default=450)
    parser.add_argument("--save-interval", type=int, default=5)
    args = parser.parse_args()
    run_compression_block(
        mode=args.mode, nelx=args.nelx, nely=args.nely,
        max_loop=args.max_loop, save_interval=args.save_interval,
    )
