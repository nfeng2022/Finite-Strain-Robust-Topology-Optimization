"""Model Property Card — Pinned Column (Deterministic Topology Optimization).

Reproduces Section 7.3, Figure 37 of:
    N. Feng, G. Zhang, and K. Khandelwal, IJNME 2025; 126:e70143.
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

MESH_FILE = MESH_DIR / "pinned_column_60x180_P1500.txt"
CASE_NAME = "pinned_column_det"

# Top & bottom solid load/support blocks (~96 x 48 mm, matching Figure 37a)
SOLID_HALF_WIDTH = 50.0
SOLID_HEIGHT = 48.0

# =============================================================================
# 2. Material & Linear Energy Interpolation Parameters
# =============================================================================
MATERIAL = MaterialConfig(
    E=3.0,              # Young's modulus [MPa]
    nu=0.4,             # Poisson's ratio
    E_min_ratio=1e-6,
    p_simp=4.0,
    p_simpL=7.0,
    dminL=1e-6,
    interp_flag=True,
    c0=0.10,
    dc=0.02,
    beta0=120.0,
    tolj_gauss=0.005,
)

# =============================================================================
# 3. 2D Plane-Strain Section Parameters
# =============================================================================
SECTION = SectionConfig(
    thickness=100.0,    # [mm]
    intp=2,
)

# =============================================================================
# 4. Uncertainty Quantification (Disabled)
# =============================================================================
UQ = UQConfig(enabled=False)

# =============================================================================
# 5. Nonlinear FEA Solver Parameters
# =============================================================================
SOLVER = NonlinearSolverConfig(
    scheme_type=2,
    ini_incr=0.25,
    min_incr=1e-3,
    max_incr=0.50,
    iter_d=5,
    max_iter=10,
    tol_cr=1e-12,
)

# =============================================================================
# 6. Topology Optimization, Continuation, Projection, Symmetry & MMA Parameters
# =============================================================================
OPT = OptimizationConfig(
    volfrac=0.25,
    filter_radius=60.0,         # 3 elements on 60x180 mesh (matching model_property_cards.m)
    filter_enabled=True,
    filter_type="hat",
    continuation_enabled=True,
    lp_conti=13,
    pE_ini=1.0,
    del_pE=0.1,
    pL_ini=4.0,
    del_pL=0.1,
    projection_enabled=True,
    # Choice option: delay Heaviside projection until SIMP continuation completes
    # (automatically forced False if geometric uncertainty uses cutoff eta).
    projection_after_continuation=False and not (UQ.enabled and UQ.geometric.enabled),
    eta=0.5,
    beta_ini=1.0,
    del_beta=0.1,
    lp_proj=13,
    beta_final=4.0,
    symmetry_enabled=True,
    symmetry_type=41,           # Quarter symmetry (+)
    max_loop=520,
    mma_move=0.1,               # Section 7.3 MMA move limit = 0.1
    mma_c=1000.0,
    save_interval=5,
)


def get_solid_elements(mesh: FEMesh) -> np.ndarray:
    """Return 0-based indices of elements in the top and bottom solid pads."""
    Lx = float(mesh.coords[:, 0].max() - mesh.coords[:, 0].min())
    Ly = float(mesh.coords[:, 1].max() - mesh.coords[:, 1].min())
    dx = Lx / float(mesh.nelx)
    dy = Ly / float(mesh.nely)
    solid_elems = []
    for ey in range(mesh.nely):
        yc = (ey + 0.5) * dy
        if yc <= SOLID_HEIGHT + 1e-6 or (Ly - yc) <= SOLID_HEIGHT + 1e-6:
            for ex in range(mesh.nelx):
                xc = (ex + 0.5) * dx
                if abs(xc - 0.5 * Lx) <= SOLID_HALF_WIDTH + 1e-6:
                    solid_elems.append(ey * mesh.nelx + ex)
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
