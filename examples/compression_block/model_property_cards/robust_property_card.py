"""Model Property Card — Compression Block (Robust Topology Optimization).

Combined Loading + Material + Geometric Uncertainties (Section 7.1.4, RD-10, Fig. 20a of:
    N. Feng, G. Zhang, and K. Khandelwal, IJNME 2025; 126:e70143).

All mesh, material, section, UQ, nonlinear solver, continuation, projection,
symmetry, and MMA parameters are centralized here for convenient modification,
mirroring the structure of the original MATLAB ``model_property_cards.m``.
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
# === 1. PATHS, MESH SELECTION & NON-DESIGN SOLID REGION ===
# =============================================================================
EXAMPLE_DIR = Path(__file__).resolve().parents[1]           # Example root directory
MESH_DIR = EXAMPLE_DIR / "mesh"                             # Directory holding FEAP Q4 mesh files
RESULTS_DIR = EXAMPLE_DIR / "results" / "robust"            # Output directory for .h5, .xmf, and .log files
ANIM_DIR = EXAMPLE_DIR.parents[1] / "docs" / "animations"   # Output directory for animated GIFs

# Full 160x160 paper resolution (Section 7.1, Figure 20a); 80x80 mesh also available in mesh/
MESH_FILE = MESH_DIR / "pressure_block_160x160.txt"
CASE_NAME = "compression_block_robust"                      # Base filename prefix for .h5/.xmf/.log outputs

# Top non-design solid load-transfer layer height [mm] (3.75 mm = 2 rows on 160x160, 1 row on 80x80)
TOP_SOLID_HEIGHT = 3.75

# =============================================================================
# === 2. MATERIAL & LINEAR ENERGY INTERPOLATION (REGULARIZED NEO-HOOKEAN) ===
# =============================================================================
MATERIAL = MaterialConfig(
    E=0.85,             # Nominal/mean Young's modulus [MPa] (also used as default mean for Material UQ)
    nu=0.4,             # Poisson's ratio [-] (valid: 0 < nu < 0.5)
    E_min_ratio=1e-6,   # Void stiffness ratio epsilon = E_min / E [-] (typical: 1e-9 to 1e-5)
    p_simp=4.0,         # Final SIMP penalty p_E for nonlinear hyperelastic energy [-] (typical: 3.0-4.0)
    p_simpL=7.0,        # Final SIMP penalty p_L for linear energy interpolation [-] (typical: p_simp + 3.0)
    dminL=1e-6,         # Void stiffness ratio for linear strain energy term [-] (typical: 1e-9 to 1e-5)
    interp_flag=True,   # Enable Linear Energy Interpolation (LEI): True = ON | False = OFF
    c0=0.10,            # Initial LEI Heaviside cutoff c0 [-] (range [0.05, 1.0])
    dc=0.02,            # Adaptive LEI cutoff increment Delta_c on distortion/divergence [-] (typical: 0.01-0.05)
    beta0=120.0,        # LEI Heaviside steepness beta_0 in gamma(rho) [-] (typical: 50-500)
    tolj_gauss=0.005,   # Minimum acceptable Gauss-point Jacobian det(F) [-] (> 0)
)

# =============================================================================
# === 3. 2D PLANE-STRAIN SECTION PARAMETERS ===
# =============================================================================
SECTION = SectionConfig(
    thickness=10.0,     # Out-of-plane plane-strain thickness t [mm] (> 0)
    intp=2,             # Gauss quadrature points per axis [-] (2 -> 2x2 full Q4 integration)
)

# =============================================================================
# === 4. UNCERTAINTY QUANTIFICATION (UQ) — LOAD + MATERIAL + GEOMETRIC (RD-10) ===
# =============================================================================
# Loading UQ (Gaussian nodal load vector P ~ N(mu_P, Sigma_P)):
# Dimensionless CoV = sigma_P / |P_y| matching Paper RD-10 (sqrt(1e-5) / 0.08 = 3.95%)
LOAD_COV_RATIO = float(np.sqrt(1e-5) / 0.08)

# Robust risk-aversion weight alpha >= 0 in objective E[f] + alpha * Std[f] [-]
# (0.0 = mean compliance only | 1.0-3.0 = standard robust trade-off)
UQ_ALPHA = 1.0

# Material UQ: Spatially correlated Lognormal random field for Young's modulus E(x) via KL expansion
MATERIAL_UQ = MaterialUQConfig(
    enabled=True,       # Enable material random field: True = ON | False = OFF
    lc=(20.0, np.inf),  # Correlation lengths (l_cx, l_cy) [mm]; np.inf = 1D random field uniform along y
                        # Paper RD-10 (Table 2, Fig. 20a) -> 9 KL modes capturing >92.6% spectrum
    field_mean=0.85,    # Physical mean E[E_0] [MPa] of Lognormal(mean=0.85, var=0.0625)
    field_var=0.0625,   # Physical variance Var[E_0] [MPa^2] (std = 0.25 MPa, CoV = 29.4%)
)

# Geometric UQ: Spatially correlated Uniform random field for projection cutoff eta(x) via KL expansion
# NOTE: Enabling GEOMETRIC_UQ forces Heaviside projection active from iter 1 using nominal eta0 = 0.5*(lb + ub).
GEOMETRIC_UQ = GeometricUQConfig(
    enabled=True,       # Enable geometric etching/over-under-deposition random field: True = ON | False = OFF
    lc=(20.0, np.inf),  # Correlation lengths (l_cx, l_cy) [mm]; Paper RD-10 -> 9 KL modes (>92.6% spectrum)
    lb=0.3,             # Uniform lower bound eta_min in (0, 1) [-] (dilated/thick boundary limit)
    ub=0.8,             # Uniform upper bound eta_max in (lb, 1) [-] (eroded/thin boundary limit; eta0 = 0.55)
)

# =============================================================================
# === 5. NONLINEAR FEA SOLVER PARAMETERS (NEWTON-RAPHSON LOAD CONTROL) ===
# =============================================================================
SOLVER = NonlinearSolverConfig(
    scheme_type=2,      # Load-stepping scheme: 1 -> fixed uniform steps | 2 -> adaptive variable load steps
    ini_incr=0.50,      # Initial load-factor increment dLambda_0 in (0, 1] [-]
    min_incr=1e-3,      # Minimum load increment floor dLambda_min [-] before adaptive LEI c-update
    max_incr=0.50,      # Maximum load increment dLambda_max in (0, 1] [-]
    iter_d=5,           # Desired NR iterations per step [-] for adaptive step sizing
    max_iter=10,        # Maximum NR iterations per load step [-] (typical: 8-15)
    tol_cr=1e-12,       # NR equilibrium convergence tolerance [-] (Energy norm |du^T R| [N*mm])
)

# =============================================================================
# === 6. TOPOLOGY OPTIMIZATION, CONTINUATION, PROJECTION, SYMMETRY & MMA ===
# =============================================================================
OPT = OptimizationConfig(
    # --- Volume constraint & density filter ---
    volfrac=0.50,               # Target material volume fraction V_f in (0, 1) [-]
    filter_radius=9.0,          # Conic density filter radius r_min [mm]
    filter_enabled=True,        # Enable linear density filter H: True = ON | False = OFF
    filter_type="hat",          # Filter kernel type: "hat" -> linear conic weights max(r - dist, 0)
    filter_include_solid=True,  # True -> include fixed solid layer in filter H (matches MATLAB fixlayer=0)
                                # False -> exclude fixed solid layer from H neighborhood
    # --- SIMP penalty continuation (pE: 1->4, pL: 4->7, +0.1 every 20 iters) ---
    continuation_enabled=True,  # Enable SIMP exponent continuation: True = ON | False = OFF
    lp_conti=20,                # Iterations held per SIMP continuation stage [-]
    pE_ini=1.0,                 # Initial nonlinear SIMP penalty p_E [-]
    del_pE=0.1,                 # Step increment Delta_pE every lp_conti iterations [-]
    pL_ini=4.0,                 # Initial linear LEI penalty p_L [-]
    del_pL=0.1,                 # Step increment Delta_pL every lp_conti iterations [-]
    # --- Smooth Heaviside projection ---
    projection_enabled=True,    # Enable smooth tanh Heaviside projection: True = ON | False = OFF
    # Choice option: True delays Heaviside projection until SIMP continuation completes
    # (forced False here because GEOMETRIC_UQ.enabled=True requires cutoff eta active from iter 1).
    projection_after_continuation=False and not GEOMETRIC_UQ.enabled,
    eta=0.5,                    # Nominal cutoff eta [-] (overridden by 0.5*(lb+ub)=0.55 when GEOMETRIC_UQ is ON)
    beta_ini=1.0,               # Initial Heaviside sharpness beta [-]
    del_beta=0.1,               # Step increment Delta_beta every lp_proj iterations [-]
    lp_proj=20,                 # Iterations held per beta continuation stage [-]
    beta_final=4.0,             # Final Heaviside sharpness beta_max [-]
    # --- Geometrical symmetry enforcement ---
    symmetry_enabled=True,      # Enforce design symmetry: True = ON | False = OFF
    # Symmetry code: 0=none | 21=vertical (|) | 22=horizontal (-) | 23=diag (\) | 24=anti-diag (/)
    #                41=quarter (+) | 42=diag quarter (X) | 8=eighth (+X)
    symmetry_type=21,
    # --- MMA optimizer & output cadence ---
    max_loop=820,               # Maximum outer MMA iterations [-] (620 continuation + 200 final iters)
    mma_move=0.5,               # MMA move limit per iteration in (0, 1] [-]
    mma_c=1000.0,               # MMA constraint infeasibility penalty c_i [-]
    save_interval=5,            # Write full HDF5/XDMF field snapshot every N iterations [-]
)


# =============================================================================
# === 7. NON-DESIGN SOLID MASK & ROBUST PROBLEM BUILDER ===
# =============================================================================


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
    # --- Sub-step 1: Parse FEAP Q4 mesh and scale nodal load std by LOAD_COV_RATIO ---
    mesh = parse_feap_mesh(MESH_FILE if mesh_file is None else Path(mesh_file))
    nodal_fy = float(mesh.nodal_loads[0, 2])
    nodal_std = abs(nodal_fy) * LOAD_COV_RATIO

    # --- Sub-step 2: Assemble combined Loading + Material + Geometric UQConfig ---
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

    # --- Sub-step 3: Apply CLI overrides, enforce geometric-UQ projection rule, attach solid mask ---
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

    # --- Sub-step 4: Package complete ProblemConfig ---
    cfg = ProblemConfig(
        name=CASE_NAME,
        material=MATERIAL,
        section=SECTION,
        uq=uq,
        solver=SOLVER,
        opt=opt,
    )
    return mesh, cfg
