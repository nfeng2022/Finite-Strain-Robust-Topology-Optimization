"""Model Property Card — Clamped Beam (Robust Topology Optimization).

Combined Loading + Material Uncertainties (Section 7.2 & Appendix D of:
    N. Feng, G. Zhang, and K. Khandelwal, IJNME 2025; 126:e70143).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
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
from rto.mesh import FEMesh, parse_feap_mesh

# =============================================================================
# 1. Paths & Mesh Selection
# =============================================================================
EXAMPLE_DIR = Path(__file__).resolve().parents[1]
MESH_DIR = EXAMPLE_DIR / "mesh"
RESULTS_DIR = EXAMPLE_DIR / "results" / "robust"
ANIM_DIR = EXAMPLE_DIR.parents[1] / "docs" / "animations"

# Default 120x40 mesh (matching det_property_card.py); full 240x80 paper mesh also available in mesh/
MESH_FILE = MESH_DIR / "clamped_beam_120x40.txt"
CASE_NAME = "clamped_beam_robust"

SOLID_PAD_HALF_WIDTH = 5.0
SOLID_PAD_HEIGHT = 3.75

# =============================================================================
# 2. Material & Linear Energy Interpolation Parameters
# =============================================================================
MATERIAL = MaterialConfig(
    E=10.0,
    nu=0.4,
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
    thickness=100.0,
    intp=2,
)

# =============================================================================
# 4. Uncertainty Quantification (UQ) Parameters — Load + Material (Paper RD-7, Fig. A9a)
# =============================================================================
LOAD_COV_RATIO = 6.0 / 90.0  # Matches Paper RD-7 (Table 2, Fig. A9a: sigma_P = 6 N, CoV = 6.67%)
UQ_ALPHA = 0.0               # Paper Fig. A9a (RD-7): alpha = 0 (mean compliance E[f0])

MATERIAL_UQ = MaterialUQConfig(
    enabled=True,
    lc=(90.0, np.inf),       # 3 KL modes (>90% spectrum)
    field_mean=10.0,         # Lognormal(10, 4)
    field_var=4.0,
)

# =============================================================================
# 5. Nonlinear FEA Solver Parameters
# =============================================================================
SOLVER = NonlinearSolverConfig(
    scheme_type=2,
    ini_incr=0.20,
    min_incr=1e-2,
    max_incr=0.25,
    iter_d=5,
    max_iter=10,
    tol_cr=1e-12,
)

# =============================================================================
# 6. Topology Optimization, Continuation, Projection, Symmetry & MMA Parameters
# =============================================================================
OPT = OptimizationConfig(
    volfrac=0.20,
    filter_radius=7.5,
    filter_enabled=True,
    filter_type="hat",
    continuation_enabled=True,
    lp_conti=13,
    pE_ini=1.0,
    del_pE=0.1,
    pL_ini=4.0,
    del_pL=0.1,
    # Variance-stabilized continuation through the p=1.4->2.4 arch snap-through bifurcation,
    # then 250 full iterations at exact Paper RD-7 target (alpha=0.0, sigma_P=6 N, l_cx=90 mm)
    alpha_conti_init=1.0,
    alpha_conti_switch_iter=400,
    load_std_conti_scale=8.0 / 6.0,
    projection_enabled=True,
    # Choice option: set True to delay Heaviside projection until SIMP continuation completes
    # (automatically forced False whenever geometric uncertainty is enabled).
    projection_after_continuation=False,
    eta=0.5,
    beta_ini=1.0,
    del_beta=0.1,
    lp_proj=13,
    beta_final=4.0,
    symmetry_enabled=True,
    symmetry_type=21,
    max_loop=650,
    mma_move=0.25,
    mma_c=1000.0,
    save_interval=5,
)


def get_solid_elements(mesh: FEMesh) -> np.ndarray:
    """Return 0-based indices of elements in the 10 x 3.75 mm top-center load pad."""
    Lx = float(mesh.coords[:, 0].max() - mesh.coords[:, 0].min())
    Ly = float(mesh.coords[:, 1].max() - mesh.coords[:, 1].min())
    dx = Lx / float(mesh.nelx)
    dy = Ly / float(mesh.nely)
    n_solid_y = max(1, int(round(SOLID_PAD_HEIGHT / dy)))
    solid_elems = []
    for ey in range(mesh.nely - n_solid_y, mesh.nely):
        for ex in range(mesh.nelx):
            xc = (ex + 0.5) * dx
            if abs(xc - 0.5 * Lx) <= SOLID_PAD_HALF_WIDTH + 1e-6:
                solid_elems.append(ey * mesh.nelx + ex)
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
