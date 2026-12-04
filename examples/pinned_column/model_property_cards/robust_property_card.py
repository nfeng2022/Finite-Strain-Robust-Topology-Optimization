"""Model Property Card — Pinned Column (Robust Topology Optimization).

Material Uncertainty RD-2 (Section 7.3.1, Table 2, Figure 38b of:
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
# === 1. PATHS, MESH SELECTION & NON-DESIGN SOLID LOAD/SUPPORT BLOCKS ===
# =============================================================================
EXAMPLE_DIR = Path(__file__).resolve().parents[1]           # Example root directory
MESH_DIR = EXAMPLE_DIR / "mesh"                             # Directory holding FEAP Q4 mesh files
RESULTS_DIR = EXAMPLE_DIR / "results" / "robust"            # Output directory for .h5, .xmf, and .log files
ANIM_DIR = EXAMPLE_DIR.parents[1] / "docs" / "animations"   # Output directory for animated GIFs

# 60x180 Q4 mesh with compressive axial load P = 1500 N (Section 7.3)
MESH_FILE = MESH_DIR / "pinned_column_60x180_P1500.txt"
CASE_NAME = "pinned_column_robust"                          # Base filename prefix for .h5/.xmf/.log outputs

# Top & bottom non-design solid load/support blocks (~100 x 48 mm centered horizontally)
SOLID_HALF_WIDTH = 50.0      # Half-width of top & bottom solid pads [mm]
SOLID_HEIGHT = 48.0          # Vertical thickness of top & bottom solid pads [mm]

# =============================================================================
# === 2. MATERIAL & LINEAR ENERGY INTERPOLATION (REGULARIZED NEO-HOOKEAN) ===
# =============================================================================
MATERIAL = MaterialConfig(
    E=3.0,              # Nominal/mean Young's modulus [MPa] (also used as default mean for Material UQ)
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
    thickness=100.0,    # Out-of-plane plane-strain thickness t [mm] (> 0)
    intp=2,             # Gauss quadrature points per axis [-] (2 -> 2x2 full Q4 integration)
)

# =============================================================================
# === 4. UNCERTAINTY QUANTIFICATION (UQ) — MATERIAL UNCERTAINTY (RD-2, FIG. 38b) ===
# =============================================================================
UQ = UQConfig(
    enabled=True,               # Master UQ switch: True = robust E[f] + alpha*Std[f] | False = deterministic
    alpha=1.0,                  # Risk-aversion weight alpha >= 0 on Std[f] [-] (typical: 0.0-3.0)
    material=MaterialUQConfig(
        enabled=True,           # Enable spatially correlated Lognormal E(x) random field: True = ON | False = OFF
        lc=(100.0, np.inf),     # Correlation lengths (l_cx, l_cy) [mm]; np.inf = uniform along y
                                # Paper RD-2 (Table 2, Fig. 38b) -> 7 KL modes capturing >91.5% spectrum
        field_mean=3.0,         # Physical mean E[E_0] [MPa] of Lognormal(mean=3.0, var=0.5625)
        field_var=0.5625,       # Physical variance Var[E_0] [MPa^2] (std = 0.75 MPa, CoV = 25%)
    ),
    geometric=GeometricUQConfig(
        enabled=False,          # Optional Uniform eta(x) geometric random field: False = OFF (RD-2)
                                # Set True (e.g., lc=(75.0, np.inf), lb=0.3, ub=0.8) to reproduce RD-4..7
        lc=(400.0, np.inf),     # Correlation lengths (l_cx, l_cy) [mm] when geometric UQ is enabled
        lb=0.3,                 # Uniform lower bound eta_min in (0, 1) [-]
        ub=0.8,                 # Uniform upper bound eta_max in (lb, 1) [-] (nominal eta0 = 0.55)
    ),
)

# =============================================================================
# === 5. NONLINEAR FEA SOLVER PARAMETERS (NEWTON-RAPHSON LOAD CONTROL) ===
# =============================================================================
SOLVER = NonlinearSolverConfig(
    scheme_type=2,      # Load-stepping scheme: 1 -> fixed uniform steps | 2 -> adaptive variable load steps
    ini_incr=0.25,      # Initial load-factor increment dLambda_0 in (0, 1] [-]
    min_incr=1e-3,      # Minimum load increment floor dLambda_min [-] before adaptive LEI c-update
    max_incr=0.50,      # Maximum load increment dLambda_max in (0, 1] [-]
    iter_d=5,           # Desired NR iterations per step [-] for adaptive step sizing
    max_iter=10,        # Maximum NR iterations per load step [-] (typical: 8-15)
    tol_cr=1e-12,       # NR equilibrium convergence tolerance [-] (Energy norm |du^T R| [N*mm])
)

# =============================================================================
# === 6. TOPOLOGY OPTIMIZATION, CONTINUATION, PROJECTION, SYMMETRY & MMA ===
# =============================================================================
# Matches Section 7.3 (pp. 28-29): r=36 mm, pE: 1.8->4.0, pL: 4.8->7.0, beta: 1.0->4.0,
# step 0.1 every 20 iters + 200 final iters (820 total), MMA move = 0.1.
OPT = OptimizationConfig(
    # --- Volume constraint & density filter ---
    volfrac=0.25,               # Target material volume fraction V_f in (0, 1) [-]
    filter_radius=36.0,         # Conic density filter radius r_min [mm] (Section 7.3 robust benchmark)
    filter_enabled=True,        # Enable linear density filter H: True = ON | False = OFF
    filter_type="hat",          # Filter kernel type: "hat" -> linear conic weights max(r - dist, 0)
    # --- SIMP penalty continuation (pE: 1.8->4.0, pL: 4.8->7.0, +0.1 every 20 iters) ---
    continuation_enabled=True,  # Enable SIMP exponent continuation: True = ON | False = OFF
    lp_conti=20,                # Iterations held per SIMP continuation stage [-]
    pE_ini=1.8,                 # Initial nonlinear SIMP penalty p_E [-] (starts higher to avoid buckling modes)
    del_pE=0.1,                 # Step increment Delta_pE every lp_conti iterations [-]
    pL_ini=4.8,                 # Initial linear LEI penalty p_L [-] (maintains pL - pE = 3.0)
    del_pL=0.1,                 # Step increment Delta_pL every lp_conti iterations [-]
    # --- Smooth Heaviside projection ---
    projection_enabled=True,    # Enable smooth tanh Heaviside projection: True = ON | False = OFF
    # Choice option: True delays Heaviside projection until SIMP continuation completes
    # (automatically forced False when geometric uncertainty is enabled, since eta models geo UQ).
    projection_after_continuation=False and not (UQ.enabled and UQ.geometric.enabled),
    eta=0.5,                    # Heaviside projection threshold eta in (0, 1) [-]
    beta_ini=1.0,               # Initial Heaviside sharpness beta [-]
    del_beta=0.1,               # Step increment Delta_beta every lp_proj iterations [-]
    lp_proj=20,                 # Iterations held per beta continuation stage [-]
    beta_final=4.0,             # Final Heaviside sharpness beta_max [-]
    # --- Geometrical symmetry enforcement ---
    symmetry_enabled=True,      # Enforce design symmetry: True = ON | False = OFF
    # Symmetry code: 0=none | 21=vertical (|) | 22=horizontal (-) | 23=diag (\) | 24=anti-diag (/)
    #                41=quarter (+) | 42=diag quarter (X) | 8=eighth (+X)
    symmetry_type=41,           # Quarter symmetry (+)
    # --- MMA optimizer & output cadence ---
    max_loop=820,               # Maximum outer MMA iterations [-] (620 continuation + 200 final iters)
    mma_move=0.1,               # MMA move limit per iteration in (0, 1] [-] (Sec. 7.3: 0.1 for column stability)
    mma_c=1000.0,               # MMA constraint infeasibility penalty c_i [-]
    save_interval=5,            # Write full HDF5/XDMF field snapshot every N iterations [-]
)


# =============================================================================
# === 7. NON-DESIGN SOLID MASK & ROBUST PROBLEM BUILDER ===
# =============================================================================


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
    """Load FEAP mesh and assemble the complete robust ProblemConfig from this card."""
    # --- Sub-step 1: Parse FEAP Q4 mesh ---
    mesh = parse_feap_mesh(MESH_FILE if mesh_file is None else Path(mesh_file))

    # --- Sub-step 2: Apply CLI overrides and attach top/bottom solid pad mask ---
    opt = OptimizationConfig(
        **{
            **OPT.__dict__,
            "max_loop": OPT.max_loop if max_loop is None else max_loop,
            "save_interval": OPT.save_interval if save_interval is None else save_interval,
            "solid_elements": get_solid_elements(mesh),
        }
    )

    # --- Sub-step 3: Assemble ProblemConfig ---
    cfg = ProblemConfig(
        name=CASE_NAME,
        material=MATERIAL,
        section=SECTION,
        uq=UQ,
        solver=SOLVER,
        opt=opt,
    )
    return mesh, cfg
