"""Main Script — Clamped Beam Robust Finite-Strain Topology Optimization.

Loads all model, mesh, UQ, solver, and optimization parameters from:
    ../model_property_cards/robust_property_card.py
Saves HDF5 (.h5) and ParaView XDMF (.xmf) outputs to:
    ../results/robust/
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(EXAMPLE_DIR / "model_property_cards")):
    if p not in sys.path:
        sys.path.insert(0, p)

import robust_property_card as card
from rto.optimizer import TopologyOptimizer
from rto.visualization import generate_comparison_gif, generate_optimization_gif


def main(
    mesh_file: str | Path | None = None,
    max_loop: int | None = None,
    save_interval: int | None = None,
    print_every: int = 10,
):
    mesh, cfg = card.build_problem(
        mesh_file=mesh_file, max_loop=max_loop, save_interval=save_interval
    )
    card.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res = TopologyOptimizer(mesh, cfg).run(
        output_prefix=card.RESULTS_DIR / card.CASE_NAME,
        print_every=print_every,
    )
    generate_optimization_gif(
        res.h5_path,
        card.ANIM_DIR / "clamped_beam_rd7_figA9a_robust.gif",
        title="Clamped Beam — Robust TO RD-7 (Fig. A9a, Load + Mat, α=0)",
    )

    det_h5 = EXAMPLE_DIR / "results" / "det" / "clamped_beam_det.h5"
    if det_h5.exists():
        generate_comparison_gif(
            det_h5,
            res.h5_path,
            card.ANIM_DIR / "clamped_beam_rd7_figA9a_comparison.gif",
            example_title="Clamped Beam: Deterministic (Fig. 33b) vs. Robust RD-7 (Fig. A9a)",
            rob_subtitle="Robust RD-7 (Fig. A9a, α=0)",
            max_frames=55,
            dpi=95,
        )
        _save_summary_png(
            det_h5,
            res.h5_path,
            card.ANIM_DIR / "clamped_beam_rd7_figA9a_summary.png",
        )
    return res


def _save_summary_png(det_h5: Path, rob_h5: Path, out_png: Path) -> None:
    """Save static side-by-side final-design comparison PNG."""
    import h5py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with h5py.File(det_h5, "r") as fd, h5py.File(rob_h5, "r") as fr:
        d_keys = sorted(fd["steps"].keys())
        r_keys = sorted(fr["steps"].keys())
        d_nx, d_ny = int(fd["mesh"].attrs["nelx"]), int(fd["mesh"].attrs["nely"])
        r_nx, r_ny = int(fr["mesh"].attrs["nelx"]), int(fr["mesh"].attrs["nely"])
        d_rho = fd["steps"][d_keys[-1]]["density"][:].reshape(d_ny, d_nx)
        r_rho = fr["steps"][r_keys[-1]]["density"][:].reshape(r_ny, r_nx)
        d_f0 = float(fd["history/objective"][-1])
        d_vol = float(fd["history/volume_fraction"][-1])
        r_obj = float(fr["history/objective"][-1])
        r_std = float(fr["history/std_compliance"][-1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 2.9))
    ax1.imshow(d_rho, origin="lower", cmap="coolwarm", vmin=0.0, vmax=1.0, aspect="equal")
    ax1.set_title(f"Deterministic (Fig. 33b)\nf0={d_f0:.1f}, vol={d_vol:.4f}", fontsize=11)
    ax1.set_xticks([])
    ax1.set_yticks([])

    ax2.imshow(r_rho, origin="lower", cmap="coolwarm", vmin=0.0, vmax=1.0, aspect="equal")
    ax2.set_title(f"Robust RD-7 (Fig. A9a, Load+Mat, α=0)\nObj=E[f0]={r_obj:.1f} (Std={r_std:.1f})", fontsize=11)
    ax2.set_xticks([])
    ax2.set_yticks([])

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Clamped Beam Robust TO")
    parser.add_argument("--mesh-file", type=str, default=None, help="Override FEAP mesh path")
    parser.add_argument("--max-loop", type=int, default=None, help="Override max iterations")
    parser.add_argument("--save-interval", type=int, default=None, help="Override snapshot interval")
    args = parser.parse_args()
    main(mesh_file=args.mesh_file, max_loop=args.max_loop, save_interval=args.save_interval)
