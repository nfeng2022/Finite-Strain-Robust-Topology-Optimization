"""Batch runner for all three 2D benchmark examples (Deterministic and Robust).

Sequentially executes each benchmark script in its own Python subprocess using
the active interpreter (``sys.executable``):
  1. Compression Block (Deterministic & Robust RD-10)
  2. Clamped Beam      (Deterministic & Robust RD-7)
  3. Pinned Column     (Deterministic & Robust RD-2)
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

# =============================================================================
# === 1. BENCHMARK SUITE REGISTRY ===
# =============================================================================
EXAMPLES_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    ("Example 1a: Compression Block — Deterministic", EXAMPLES_DIR / "compression_block" / "main_scripts" / "run_det.py"),
    ("Example 1b: Compression Block — Robust",        EXAMPLES_DIR / "compression_block" / "main_scripts" / "run_robust.py"),
    ("Example 2a: Clamped Beam — Deterministic",      EXAMPLES_DIR / "clamped_beam" / "main_scripts" / "run_det.py"),
    ("Example 2b: Clamped Beam — Robust",             EXAMPLES_DIR / "clamped_beam" / "main_scripts" / "run_robust.py"),
    ("Example 3a: Pinned Column — Deterministic",     EXAMPLES_DIR / "pinned_column" / "main_scripts" / "run_det.py"),
    ("Example 3b: Pinned Column — Robust",            EXAMPLES_DIR / "pinned_column" / "main_scripts" / "run_robust.py"),
]


# =============================================================================
# === 2. SEQUENTIAL BATCH EXECUTION DRIVER ===
# =============================================================================


def main() -> None:
    """Execute all registered benchmark examples sequentially and report total wall time."""
    t0 = time.perf_counter()
    for label, script in SCRIPTS:
        # Print benchmark banner and launch isolated subprocess (abort immediately on error)
        print("=" * 72)
        print(label)
        print("=" * 72)
        subprocess.run([sys.executable, str(script)], check=True)
    print("=" * 72)
    print(f"All 3 examples (det + robust) completed in {time.perf_counter() - t0:.1f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
