"""Model Property Card — Compression Block (Robust Topology Optimization).

Combined Loading + Material + Geometric Uncertainties (Section 7.1.4 of:
    N. Feng, G. Zhang, and K. Khandelwal, IJNME 2025; 126:e70143).

All mesh, material, section, UQ, nonlinear solver, continuation, projection,
symmetry, and MMA parameters are centralized here for convenient modification.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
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
from rto.mesh import FEMesh, parse_feap_mesh

# =============================================================================
# 1. Paths & Mesh Selection
# =============================================================================
EXAMPLE_DIR = Path(__file__).resolve().parents[1]
MESH_DIR = EXAMPLE_DIR / "mesh"
RESULTS_DIR = EXAMPLE_DIR / "results" / "robust"
ANIM_DIR = EXAMPLE_DIR.parents[1] / "docs" / "animations"

# Full 160x160 paper resolution (Section 7.1, Figure 20a); 80x80 mesh also available in mesh/
MESH_FILE = MESH_DIR / "pressure_block_160x160.txt"
CASE_NAME = "compression_block_robust"

TOP_SOLID_HEIGHT = 3.75  # [mm]

# =============================================================================
# 2. Material & Linear Energy Interpolation Parameters
# =============================================================================
MATERIAL = MaterialConfig(
    E=0.85,             # Mean Young's modulus [MPa]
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
    thickness=10.0,     # [mm]
    intp=2,
)

# =============================================================================
# 4. Uncertainty Quantification (UQ) Parameters — Load + Material + Geometric
# =============================================================================
# Coefficient of variation for nodal load matching RD-10 (sqrt(1e-5) / 0.08 = 3.95%)
LOAD_COV_RATIO = float(np.sqrt(1e-5) / 0.08)

UQ_ALPHA = 1.0          # Standard deviation weight alpha in E[f] + alpha * Std[f]

MATERIAL_UQ = MaterialUQConfig(
    enabled=True,
    lc=(20.0, np.inf),  # Paper RD-10 (Table 2, Fig. 20a) -> 9 KL modes (>92.6% spectrum)
    field_mean=0.85,    # Lognormal(0.85, 0.0625)
    field_var=0.0625,
)

GEOMETRIC_UQ = GeometricUQConfig(
    enabled=True,
    lc=(20.0, np.inf),  # Paper RD-10 (Table 2, Fig. 20a) -> 9 KL modes (>92.6% spectrum)
    lb=0.3,             # Uniform projection threshold U(0.3, 0.8), eta0 = 0.55
    ub=0.8,
)

# =============================================================================
# 5. Nonlinear FEA Solver Parameters
# =============================================================================
SOLVER = NonlinearSolverConfig(
    scheme_type=2,
    ini_incr=0.50,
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
    volfrac=0.50,
    filter_radius=9.0,
    filter_enabled=True,
    filter_type="hat",
    filter_include_solid=True,
    continuation_enabled=True,
    lp_conti=20,
    pE_ini=1.0,
    del_pE=0.1,
    pL_ini=4.0,
    del_pL=0.1,
    projection_enabled=True,
    # Choice option: set True to delay Heaviside projection until SIMP continuation completes
    # (forced False here because GEOMETRIC_UQ.enabled=True uses cutoff eta from iter 1).
    projection_after_continuation=False and not GEOMETRIC_UQ.enabled,
    eta=0.5,
    beta_ini=1.0,
    del_beta=0.1,
    lp_proj=20,
    beta_final=4.0,
    symmetry_enabled=True,
    symmetry_type=21,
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
    """Load FEAP mesh and assemble the complete robust ProblemConfig from this card."""
    mesh = parse_feap_mesh(MESH_FILE if mesh_file is None else Path(mesh_file))
    nodal_fy = float(mesh.nodal_loads[0, 2])
    nodal_std = abs(nodal_fy) * LOAD_COV_RATIO

    uq = UQConfig(
        enabled=True,
        alpha=UQ_ALPHA,
        loading=LoadUQConfig(
            enabled=True,
            mu=(0.0, nodal_fy),
            std=(nodal_std, nodal_std),
        ),
        material=MATERIAL_UQ,
        geometric=GEOMETRIC_UQ,
    )
    opt = OptimizationConfig(
        **{
            **OPT.__dict__,
            "projection_after_continuation": (
                OPT.projection_after_continuation and not (uq.enabled and uq.geometric.enabled)
            ),
            "max_loop": OPT.max_loop if max_loop is None else max_loop,
            "save_interval": OPT.save_interval if save_interval is None else save_interval,
            "solid_elements": get_solid_elements(mesh),
        }
    )
    cfg = ProblemConfig(
        name=CASE_NAME,
        material=MATERIAL,
        section=SECTION,
        uq=uq,
        solver=SOLVER,
        opt=opt,
    )
    return mesh, cfg
