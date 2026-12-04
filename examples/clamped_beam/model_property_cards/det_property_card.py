"""Model Property Card — Clamped Beam (Deterministic Topology Optimization).

Reproduces Section 7.2, Figure 33 & Appendix D of:
    N. Feng, G. Zhang, and K. Khandelwal, IJNME 2025; 126:e70143.

All mesh, material, section, nonlinear solver, continuation, projection,
symmetry, and MMA parameters are centralized here for convenient modification,
mirroring the structure of the original MATLAB ``model_property_cards.m``.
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
# === 1. PATHS, MESH SELECTION & NON-DESIGN SOLID LOAD PAD ===
# =============================================================================
EXAMPLE_DIR = Path(__file__).resolve().parents[1]           # Example root directory
MESH_DIR = EXAMPLE_DIR / "mesh"                             # Directory holding FEAP Q4 mesh files
RESULTS_DIR = EXAMPLE_DIR / "results" / "det"               # Output directory for .h5, .xmf, and .log files
ANIM_DIR = EXAMPLE_DIR.parents[1] / "docs" / "animations"   # Output directory for animated GIFs

# Default 120x40 Q4 mesh; full 240x80 paper resolution mesh is also available in mesh/
MESH_FILE = MESH_DIR / "clamped_beam_120x40.txt"
CASE_NAME = "clamped_beam_det"                              # Base filename prefix for .h5/.xmf/.log outputs

# Solid non-design load pad centered on the top edge (total width = 2*5.0 = 10 mm, height = 3.75 mm; Fig. 33a)
SOLID_PAD_HALF_WIDTH = 5.0   # Half-width of top-center solid load pad [mm]
SOLID_PAD_HEIGHT = 3.75      # Height of top-center solid load pad [mm]

# =============================================================================
# === 2. MATERIAL & LINEAR ENERGY INTERPOLATION (REGULARIZED NEO-HOOKEAN) ===
# =============================================================================
MATERIAL = MaterialConfig(
    E=10.0,             # Solid-phase Young's modulus [MPa] (positive scalar)
    nu=0.4,             # Poisson's ratio [-] (valid: 0 < nu < 0.5)
    E_min_ratio=1e-6,   # Void stiffness ratio epsilon = E_min / E [-] (typical: 1e-9 to 1e-5)
    p_simp=4.0,         # Final SIMP penalty p_E for nonlinear hyperelastic energy [-] (typical: 3.0-4.0)
    p_simpL=7.0,        # Final SIMP penalty p_L for linear energy interpolation [-] (typical: p_simp + 3.0)
    dminL=1e-6,         # Void stiffness ratio for linear strain energy term [-] (typical: 1e-9 to 1e-5)
    interp_flag=True,   # Enable Linear Energy Interpolation (LEI): True = ON (essential for arch transition, App. D) | False = OFF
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
# === 4. UNCERTAINTY QUANTIFICATION (DISABLED FOR DETERMINISTIC RUN) ===
# =============================================================================
UQ = UQConfig(
    enabled=False,      # Master UQ switch: False = deterministic compliance f0 | True = robust E[f] + alpha*Std[f]
)

# =============================================================================
# === 5. NONLINEAR FEA SOLVER PARAMETERS (NEWTON-RAPHSON LOAD CONTROL) ===
# =============================================================================
SOLVER = NonlinearSolverConfig(
    scheme_type=2,      # Load-stepping scheme: 1 -> fixed uniform steps | 2 -> adaptive variable load steps
    ini_incr=0.20,      # Initial load-factor increment dLambda_0 in (0, 1] [-]
    min_incr=1e-2,      # Minimum load increment floor dLambda_min [-] before adaptive LEI c-update
    max_incr=0.25,      # Maximum load increment dLambda_max in (0, 1] [-] (tighter cap for bending/snap-through)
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
    lp_conti=13,                # Iterations held per SIMP continuation stage [-] (31 stages * 13 = 403 iters)
    pE_ini=1.0,                 # Initial nonlinear SIMP penalty p_E [-]
    del_pE=0.1,                 # Step increment Delta_pE every lp_conti iterations [-]
    pL_ini=4.0,                 # Initial linear LEI penalty p_L [-]
    del_pL=0.1,                 # Step increment Delta_pL every lp_conti iterations [-]
    # --- Smooth Heaviside projection ---
    projection_enabled=True,    # Enable smooth tanh Heaviside projection: True = ON | False = OFF
    # Choice option: True delays Heaviside projection until SIMP continuation completes
    # (automatically forced False if geometric uncertainty uses cutoff eta).
    projection_after_continuation=False and not (UQ.enabled and UQ.geometric.enabled),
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
    max_loop=550,               # Maximum outer MMA iterations [-]
    mma_move=0.25,              # MMA move limit per iteration in (0, 1] [-] (tighter for slender beam stability)
    mma_c=1000.0,               # MMA constraint infeasibility penalty c_i [-]
    save_interval=5,            # Write full HDF5/XDMF field snapshot every N iterations [-]
)


# =============================================================================
# === 7. NON-DESIGN SOLID MASK & PROBLEM BUILDER ===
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
    """Load FEAP mesh and assemble the complete ProblemConfig from this card."""
    # --- Sub-step 1: Parse FEAP Q4 mesh ---
    mesh = parse_feap_mesh(MESH_FILE if mesh_file is None else Path(mesh_file))

    # --- Sub-step 2: Apply CLI overrides and attach top-center solid pad mask ---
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
