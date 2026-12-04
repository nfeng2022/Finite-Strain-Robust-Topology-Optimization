"""Model Property Card — Compression Block (Deterministic Topology Optimization).

Reproduces Section 7.1, Figure 1 of:
    N. Feng, G. Zhang, and K. Khandelwal, IJNME 2025; 126:e70143.

All mesh, material, section, nonlinear solver, continuation, projection,
symmetry, and MMA parameters are centralized here for convenient modification.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import numpy as np

from rto.config import (
    MaterialConfig,
    NonlinearSolverConfig,
    OptimizationConfig,
    ProblemConfig,
    SectionConfig,
    UQConfig,
)
from rto.mesh import FEMesh, parse_feap_mesh

# =============================================================================
# 1. Paths & Mesh Selection
# =============================================================================
EXAMPLE_DIR = Path(__file__).resolve().parents[1]
MESH_DIR = EXAMPLE_DIR / "mesh"
RESULTS_DIR = EXAMPLE_DIR / "results" / "det"
ANIM_DIR = EXAMPLE_DIR.parents[1] / "docs" / "animations"

# Switch to "pressure_block_160x160.txt" for the full 160x160 paper resolution
MESH_FILE = MESH_DIR / "pressure_block_80x80.txt"
CASE_NAME = "compression_block_det"

# Top non-design solid region height [mm] (3.75 mm = 1 row at 80x80, 2 rows at 160x160)
TOP_SOLID_HEIGHT = 3.75

# =============================================================================
# 2. Material & Linear Energy Interpolation Parameters (Regularized Neo-Hookean)
# =============================================================================
MATERIAL = MaterialConfig(
    E=0.85,             # Young's modulus [MPa]
    nu=0.4,             # Poisson's ratio
    E_min_ratio=1e-6,   # Void stiffness ratio epsilon = E_min / E
    p_simp=4.0,         # Final SIMP penalty p_E for nonlinear hyperelastic energy
    p_simpL=7.0,        # Final SIMP penalty p_L for linear energy interpolation
    dminL=1e-6,         # Void stiffness ratio for linear energy
    interp_flag=True,   # Enable adaptive linear energy interpolation
    c0=0.10,            # Default Heaviside cutoff c0
    dc=0.02,            # Adaptive increment Delta_c on mesh distortion
    beta0=120.0,        # Heaviside steepness beta_0
    tolj_gauss=0.005,   # Minimum Jacobian det(F) threshold at Gauss points
)

# =============================================================================
# 3. 2D Plane-Strain Section Parameters
# =============================================================================
SECTION = SectionConfig(
    thickness=10.0,     # Out-of-plane thickness [mm]
    intp=2,             # 2x2 Gauss quadrature
)

# =============================================================================
# 4. Uncertainty Quantification (Disabled for Deterministic Run)
# =============================================================================
UQ = UQConfig(enabled=False)

# =============================================================================
# 5. Nonlinear FEA Solver Parameters (Adaptive Load-Control Newton-Raphson)
# =============================================================================
SOLVER = NonlinearSolverConfig(
    scheme_type=2,      # 1 = fixed step, 2 = adaptive variable step
    ini_incr=0.25,      # Initial load step fraction
    min_incr=1e-3,      # Minimum allowed load increment before c-adaptation
    max_incr=0.50,      # Maximum load increment
    iter_d=5,           # Desired NR iterations per step
    max_iter=10,        # Maximum NR iterations per step
    tol_cr=1e-12,       # Energy norm convergence tolerance
)

# =============================================================================
# 6. Topology Optimization, Continuation, Projection, Symmetry & MMA Parameters
# =============================================================================
OPT = OptimizationConfig(
    volfrac=0.50,               # Target volume fraction V_f
    filter_radius=9.0,          # Conic density filter radius r [mm]
    filter_enabled=True,
    filter_type="hat",
    # Continuation (Paper Section 7: pE 1->4, pL 4->7, beta 1->4 at 0.1 every 20 iters + 200 final)
    continuation_enabled=True,
    lp_conti=20,
    pE_ini=1.0,
    del_pE=0.1,
    pL_ini=4.0,
    del_pL=0.1,
    # Smooth Heaviside projection
    projection_enabled=True,
    # Choice option: set True to delay Heaviside projection until SIMP continuation completes
    # (automatically forced False if geometric uncertainty uses cutoff eta).
    projection_after_continuation=False and not (UQ.enabled and UQ.geometric.enabled),
    eta=0.5,
    beta_ini=1.0,
    del_beta=0.1,
    lp_proj=20,
    beta_final=4.0,
    # Symmetry enforcement: 21 = vertical mirror (|)
    symmetry_enabled=True,
    symmetry_type=21,
    # MMA optimizer & iteration budget
    max_loop=820,
    mma_move=0.5,
    mma_c=1000.0,
    save_interval=5,
)


def get_solid_elements(mesh: FEMesh) -> np.ndarray:
    """Return 0-based indices of elements in the top non-design solid layer."""
    Ly = float(mesh.coords[:, 1].max() - mesh.coords[:, 1].min())
    dy = Ly / float(mesh.nely)
    n_top_rows = max(1, int(round(TOP_SOLID_HEIGHT / dy)))
    solid_elems = [
        ey * mesh.nelx + ex
        for ey in range(mesh.nely - n_top_rows, mesh.nely)
        for ex in range(mesh.nelx)
    ]
    return np.asarray(solid_elems, dtype=np.int32)


def build_problem(
    mesh_file: Optional[Path | str] = None,
    max_loop: Optional[int] = None,
    save_interval: Optional[int] = None,
) -> Tuple[FEMesh, ProblemConfig]:
    """Load FEAP mesh and assemble the complete ProblemConfig from this card."""
    mesh = parse_feap_mesh(MESH_FILE if mesh_file is None else Path(mesh_file))
    opt = OptimizationConfig(
        **{
            **OPT.__dict__,
            "max_loop": OPT.max_loop if max_loop is None else max_loop,
            "save_interval": OPT.save_interval if save_interval is None else save_interval,
            "solid_elements": get_solid_elements(mesh),
        }
    )
    cfg = ProblemConfig(
        name=CASE_NAME,
        material=MATERIAL,
        section=SECTION,
        uq=UQ,
        solver=SOLVER,
        opt=opt,
    )
    return mesh, cfg
