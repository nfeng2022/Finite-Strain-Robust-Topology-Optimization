"""Model Property Card — Clamped Beam (Robust Topology Optimization).

Combined Loading + Material Uncertainties (Section 7.2, RD-7, Fig. A9a & Appendix D of:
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
# === 1. PATHS, MESH SELECTION & NON-DESIGN SOLID LOAD PAD ===
# =============================================================================
EXAMPLE_DIR = Path(__file__).resolve().parents[1]           # Example root directory
MESH_DIR = EXAMPLE_DIR / "mesh"                             # Directory holding FEAP Q4 mesh files
RESULTS_DIR = EXAMPLE_DIR / "results" / "robust"            # Output directory for .h5, .xmf, and .log files
ANIM_DIR = EXAMPLE_DIR.parents[1] / "docs" / "animations"   # Output directory for animated GIFs

# Default 120x40 mesh (matching det_property_card.py); full 240x80 paper mesh also available in mesh/
MESH_FILE = MESH_DIR / "clamped_beam_120x40.txt"
CASE_NAME = "clamped_beam_robust"                           # Base filename prefix for .h5/.xmf/.log outputs

# Solid non-design load pad centered on the top edge (total width = 2*5.0 = 10 mm, height = 3.75 mm; Fig. 33a)
SOLID_PAD_HALF_WIDTH = 5.0   # Half-width of top-center solid load pad [mm]
SOLID_PAD_HEIGHT = 3.75      # Height of top-center solid load pad [mm]

# =============================================================================
# === 2. MATERIAL & LINEAR ENERGY INTERPOLATION (REGULARIZED NEO-HOOKEAN) ===
# =============================================================================
MATERIAL = MaterialConfig(
    E=10.0,             # Nominal/mean Young's modulus [MPa] (also used as default mean for Material UQ)
    nu=0.4,             # Poisson's ratio [-] (valid: 0 < nu < 0.5)
    E_min_ratio=1e-6,   # Void stiffness ratio epsilon = E_min / E [-] (typical: 1e-9 to 1e-5)
    p_simp=4.0,         # Final SIMP penalty p_E for nonlinear hyperelastic energy [-] (typical: 3.0-4.0)
    p_simpL=7.0,        # Final SIMP penalty p_L for linear energy interpolation [-] (typical: p_simp + 3.0)
    dminL=1e-6,         # Void stiffness ratio for linear strain energy term [-] (typical: 1e-9 to 1e-5)
    interp_flag=True,   # Enable Linear Energy Interpolation (LEI): True = ON (essential for arch snap-through) | False = OFF
    c0=0.10,            # Initial LEI Heaviside cutoff c0 [-] (range [0.05, 1.0])
    dc=0.02,            # Adaptive LEI cutoff increment Delta_c on distortion/divergence [-] (typical: 0.01-0.05)
    beta0=120.0,        # LEI Heaviside steepness beta_0 in gamma(rho) [-] (typical: 50-500)
    tolj_gauss=0.005,   # Minimum acceptable Gauss-point Jacobian det(F) [-] (> 0)
)

# =============================================================================
# === 3. 2D PLANE-STRAIN SECTION PARAMETERS ===
# =============================================================================
SECTION = SectionConfig(
    thickness=100.0,    # Out-of-plane plane-strain thickness t [mm] (> 0)
    intp=2,             # Gauss quadrature points per axis [-] (2 -> 2x2 full Q4 integration)
)

# =============================================================================
# === 4. UNCERTAINTY QUANTIFICATION (UQ) — LOAD + MATERIAL (RD-7, FIG. A9a) ===
# =============================================================================
# Loading UQ (Gaussian nodal load vector P ~ N(mu_P, Sigma_P)):
# Dimensionless CoV = sigma_P / |P_y| matching Paper RD-7 (Table 2, Fig. A9a: sigma_P = 6 N on 90 N -> 6.67%)
LOAD_COV_RATIO = 6.0 / 90.0

# Robust risk-aversion weight alpha >= 0 in E[f] + alpha * Std[f] [-]
# Paper Fig. A9a (RD-7): alpha = 0.0 minimizes mean compliance E[f0] directly
UQ_ALPHA = 0.0

# Material UQ: Spatially correlated Lognormal random field for Young's modulus E(x) via KL expansion
MATERIAL_UQ = MaterialUQConfig(
    enabled=True,       # Enable material random field: True = ON | False = OFF
    lc=(90.0, np.inf),  # Correlation lengths (l_cx, l_cy) [mm]; np.inf = 1D random field uniform along y
                        # Captures >90% spectrum with 3 KL modes on the 300 mm beam span
    field_mean=10.0,    # Physical mean E[E_0] [MPa] of Lognormal(mean=10.0, var=4.0)
    field_var=4.0,      # Physical variance Var[E_0] [MPa^2] (std = 2.0 MPa, CoV = 20%)
)

# =============================================================================
# === 5. NONLINEAR FEA SOLVER PARAMETERS (NEWTON-RAPHSON LOAD CONTROL) ===
# =============================================================================
SOLVER = NonlinearSolverConfig(
    scheme_type=2,      # Load-stepping scheme: 1 -> fixed uniform steps | 2 -> adaptive variable load steps
    ini_incr=0.20,      # Initial load-factor increment dLambda_0 in (0, 1] [-]
    min_incr=1e-2,      # Minimum load increment floor dLambda_min [-] before adaptive LEI c-update
    max_incr=0.25,      # Maximum load increment dLambda_max in (0, 1] [-]
    iter_d=5,           # Desired NR iterations per step [-] for adaptive step sizing
    max_iter=10,        # Maximum NR iterations per load step [-] (typical: 8-15)
    tol_cr=1e-12,       # NR equilibrium convergence tolerance [-] (Energy norm |du^T R| [N*mm])
)

# =============================================================================
# === 6. TOPOLOGY OPTIMIZATION, CONTINUATION, PROJECTION, SYMMETRY & MMA ===
# =============================================================================
OPT = OptimizationConfig(
    # --- Volume constraint & density filter ---
    volfrac=0.20,               # Target material volume fraction V_f in (0, 1) [-]
    filter_radius=7.5,          # Conic density filter radius r_min [mm] (3 elements on 120x40 mesh)
    filter_enabled=True,        # Enable linear density filter H: True = ON | False = OFF
    filter_type="hat",          # Filter kernel type: "hat" -> linear conic weights max(r - dist, 0)
    # --- SIMP penalty continuation (pE: 1->4, pL: 4->7, +0.1 every 13 iters) ---
    continuation_enabled=True,  # Enable SIMP exponent continuation: True = ON | False = OFF
    lp_conti=13,                # Iterations held per SIMP continuation stage [-]
    pE_ini=1.0,                 # Initial nonlinear SIMP penalty p_E [-]
    del_pE=0.1,                 # Step increment Delta_pE every lp_conti iterations [-]
    pL_ini=4.0,                 # Initial linear LEI penalty p_L [-]
    del_pL=0.1,                 # Step increment Delta_pL every lp_conti iterations [-]
    # --- Optional UQ continuation stabilization for snap-through bifurcations ---
    # Temporarily elevates alpha and load std through the p=1.4->2.4 arch snap-through bifurcation,
    # then runs 250 full iterations at exact Paper RD-7 target (alpha=0.0, sigma_P=6 N, l_cx=90 mm).
    alpha_conti_init=1.0,       # Temporary alpha during early continuation (None disables UQ continuation)
    alpha_conti_switch_iter=400,# Iteration after which exact target UQ (UQ_ALPHA, scale=1.0) is restored [-]
    load_std_conti_scale=8.0 / 6.0,  # Temporary multiplier on loading std during early continuation [-]
    # --- Smooth Heaviside projection ---
    projection_enabled=True,    # Enable smooth tanh Heaviside projection: True = ON | False = OFF
    # Choice option: True delays Heaviside projection until SIMP continuation completes
    # (automatically forced False whenever geometric uncertainty is enabled).
    projection_after_continuation=False,
    eta=0.5,                    # Heaviside projection threshold eta in (0, 1) [-]
    beta_ini=1.0,               # Initial Heaviside sharpness beta [-]
    del_beta=0.1,               # Step increment Delta_beta every lp_proj iterations [-]
    lp_proj=13,                 # Iterations held per beta continuation stage [-]
    beta_final=4.0,             # Final Heaviside sharpness beta_max [-]
    # --- Geometrical symmetry enforcement ---
    symmetry_enabled=True,      # Enforce design symmetry: True = ON | False = OFF
    # Symmetry code: 0=none | 21=vertical (|) | 22=horizontal (-) | 23=diag (\) | 24=anti-diag (/)
    #                41=quarter (+) | 42=diag quarter (X) | 8=eighth (+X)
    symmetry_type=21,
    # --- MMA optimizer & output cadence ---
    max_loop=650,               # Maximum outer MMA iterations [-] (400 continuation + 250 exact target iters)
    mma_move=0.25,              # MMA move limit per iteration in (0, 1] [-]
    mma_c=1000.0,               # MMA constraint infeasibility penalty c_i [-]
    save_interval=5,            # Write full HDF5/XDMF field snapshot every N iterations [-]
)


# =============================================================================
# === 7. NON-DESIGN SOLID MASK & ROBUST PROBLEM BUILDER ===
# =============================================================================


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
    # --- Sub-step 1: Parse FEAP Q4 mesh and scale nodal load std by LOAD_COV_RATIO ---
    mesh = parse_feap_mesh(MESH_FILE if mesh_file is None else Path(mesh_file))
    nodal_fy = float(mesh.nodal_loads[0, 2])
    nodal_std = abs(nodal_fy) * LOAD_COV_RATIO

    # --- Sub-step 2: Assemble combined Loading + Material UQConfig ---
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

    # --- Sub-step 3: Apply CLI overrides and attach top-center solid load pad mask ---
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
