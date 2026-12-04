"""Main Script — Compression Block Robust Finite-Strain Topology Optimization.

Workflow:
  1. Load all model, mesh, UQ (Load + Material + Geometric), solver, and
     optimization parameters from:
         ../model_property_cards/robust_property_card.py
  2. Run ``TopologyOptimizer`` and save HDF5 (.h5), ParaView XDMF (.xmf), and
     live convergence log (.log) outputs to:
         ../results/robust/
  3. Generate the animated robust evolution GIF (and side-by-side comparison GIF
     if the corresponding deterministic HDF5 archive already exists).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# =============================================================================
# === 1. PYTHON PATH SETUP & IMPORTS ===
# =============================================================================
# Ensure repository root and model_property_cards are importable when executed directly
REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLE_DIR = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(EXAMPLE_DIR / "model_property_cards")):
    if p not in sys.path:
        sys.path.insert(0, p)

import robust_property_card as card
from rto.optimizer import TopologyOptimizer
from rto.visualization import generate_comparison_gif, generate_optimization_gif


# =============================================================================
# === 2. MAIN ROBUST OPTIMIZATION & POST-PROCESSING PIPELINE ===
# =============================================================================


def main(
    mesh_file: str | Path | None = None,
    max_loop: int | None = None,
    save_interval: int | None = None,
    print_every: int = 10,
):
    """Build robust compression-block problem, run optimization, and export animations."""
    # --- Sub-step 1: Load FEAP mesh & build robust ProblemConfig from robust_property_card ---
    mesh, cfg = card.build_problem(
        mesh_file=mesh_file, max_loop=max_loop, save_interval=save_interval
    )

    # --- Sub-step 2: Execute robust finite-strain topology optimization (2nd-order UQ + adjoint) ---
    card.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res = TopologyOptimizer(mesh, cfg).run(
        output_prefix=card.RESULTS_DIR / card.CASE_NAME,
        print_every=print_every,
    )

    # --- Sub-step 3: Export robust evolution GIF and optional Det-vs-Robust comparison GIF ---
    generate_optimization_gif(
        res.h5_path,
        card.ANIM_DIR / "compression_block_rd10_160x160_robust.gif",
        title="Compression Block — Robust TO (Load + Mat + Geo)",
    )

    det_h5 = EXAMPLE_DIR / "results" / "det" / "compression_block_det.h5"
    if det_h5.exists():
        generate_comparison_gif(
            det_h5,
            res.h5_path,
            card.ANIM_DIR / "compression_block_rd10_160x160_comparison.gif",
            example_title="Compression Block: Deterministic (Fig. 1b) vs. Robust RD-10 (Fig. 20a)",
            rob_subtitle="Robust RD-10 (Load + Mat + Geo)",
            max_frames=50,
            dpi=95,
        )
    return res


# =============================================================================
# === 3. COMMAND-LINE INTERFACE (OPTIONAL PARAMETER OVERRIDES) ===
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Compression Block Robust TO")
    parser.add_argument("--mesh-file", type=str, default=None, help="Override FEAP mesh path")
    parser.add_argument("--max-loop", type=int, default=None, help="Override max iterations")
    parser.add_argument("--save-interval", type=int, default=None, help="Override snapshot interval")
    args = parser.parse_args()
    main(mesh_file=args.mesh_file, max_loop=args.max_loop, save_interval=args.save_interval)
