"""Run all three numerical examples (Deterministic and Robust) and generate ParaView + GIF outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from examples.run_compression_block import run_compression_block
from examples.run_clamped_beam import run_clamped_beam
from examples.run_pinned_column import run_pinned_column


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 3 RTO benchmark examples")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--anim-dir", type=str, default="docs/animations")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=" * 72)
    print("Example 1/3: Compression Block (80x80)")
    print("=" * 72)
    run_compression_block(
        mode="both", nelx=80, nely=80, max_loop=500, save_interval=5,
        results_dir=Path(args.results_dir), anim_dir=Path(args.anim_dir),
    )

    print("=" * 72)
    print("Example 2/3: Clamped Beam (120x40)")
    print("=" * 72)
    run_clamped_beam(
        mode="both", nelx=120, nely=40, max_loop=550, save_interval=5,
        results_dir=Path(args.results_dir), anim_dir=Path(args.anim_dir),
    )

    print("=" * 72)
    print("Example 3/3: Pinned Column (60x180)")
    print("=" * 72)
    run_pinned_column(
        mode="both", nelx=60, nely=180, max_loop=520, save_interval=5,
        results_dir=Path(args.results_dir), anim_dir=Path(args.anim_dir),
    )

    print("=" * 72)
    print(f"All 3 examples completed in {time.perf_counter() - t0:.1f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
