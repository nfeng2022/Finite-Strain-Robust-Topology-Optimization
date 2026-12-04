"""Model Property Card — Compression Block (Deterministic Topology Optimization).

Reproduces Section 7.1, Figure 1 of:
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
# === 1. PATHS, MESH SELECTION & NON-DESIGN SOLID REGION ===
# =============================================================================
EXAMPLE_DIR = Path(__file__).resolve().parents[1]           # Example root directory
MESH_DIR = EXAMPLE_DIR / "mesh"                             # Directory holding FEAP Q4 mesh files
RESULTS_DIR = EXAMPLE_DIR / "results" / "det"               # Output directory for .h5, .xmf, and .log files
ANIM_DIR = EXAMPLE_DIR.parents[1] / "docs" / "animations"   # Output directory for animated GIFs

# FEAP mesh file path; switch to "pressure_block_160x160.txt" for full 160x160 paper resolution
MESH_FILE = MESH_DIR / "pressure_block_80x80.txt"
CASE_NAME = "compression_block_det"                         # Base filename prefix for .h5/.xmf/.log outputs

# Top non-design solid load-transfer layer height [mm] (typical: 1-2 element rows;
# 3.75 mm = 1 element row on 80x80 mesh, 2 element rows on 160x160 mesh)
TOP_SOLID_HEIGHT = 3.75

# =============================================================================
# === 2. MATERIAL & LINEAR ENERGY INTERPOLATION (REGULARIZED NEO-HOOKEAN) ===
# =============================================================================
MATERIAL = MaterialConfig(
    E=0.85,             # Solid-phase Young's modulus [MPa] (positive scalar; elastomer range ~0.5-10 MPa)
    nu=0.4,             # Poisson's ratio [-] (valid: 0 < nu < 0.5; 0.3-0.45 for hyperelastic solids)
    E_min_ratio=1e-6,   # Void stiffness ratio epsilon = E_min / E [-] (typical: 1e-9 to 1e-5; prevents singular K_T)
    p_simp=4.0,         # Final SIMP penalty p_E for nonlinear hyperelastic energy [-] (typical: 3.0-4.0)
    p_simpL=7.0,        # Final SIMP penalty p_L for linear energy interpolation [-] (typical: p_simp + 3.0 = 6.0-7.0)
    dminL=1e-6,         # Void stiffness ratio for linear strain energy term [-] (typical: 1e-9 to 1e-5)
    interp_flag=True,   # Enable Linear Energy Interpolation (LEI): True = ON (recommended for large strain) | False = OFF
    c0=0.10,            # Initial LEI Heaviside cutoff c0 in gamma(rho) [-] (range [0.05, 1.0]; lower = more nonlinear)
    dc=0.02,            # Adaptive cutoff increment Delta_c on mesh distortion / NR failure [-] (typical: 0.01-0.05)
    beta0=120.0,        # LEI Heaviside steepness beta_0 in gamma(rho) [-] (typical: 50-500; controls transition sharpness)
    tolj_gauss=0.005,   # Minimum acceptable Jacobian det(F) at Gauss points [-] (> 0; triggers cutback/c-update if violated)
)

# =============================================================================
# === 3. 2D PLANE-STRAIN SECTION PARAMETERS ===
# =============================================================================
SECTION = SectionConfig(
    thickness=10.0,     # Out-of-plane plane-strain thickness t [mm] (> 0)
    intp=2,             # Gauss quadrature points per axis [-] (2 -> 2x2 full Q4 integration; 3 -> 3x3)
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
    scheme_type=2,      # Load-stepping scheme: 1 -> fixed uniform load steps | 2 -> adaptive variable load steps
    ini_incr=0.25,      # Initial load-factor increment dLambda_0 in (0, 1] [-] (used when scheme_type=2)
    min_incr=1e-3,      # Minimum load increment floor dLambda_min [-] before triggering adaptive LEI c-update
    max_incr=0.50,      # Maximum allowed load increment dLambda_max in (0, 1] [-] (caps adaptive step growth)
    iter_d=5,           # Desired NR iterations per step [-] (step grows if NR <= iter_d+buf, shrinks otherwise)
    max_iter=10,        # Maximum NR iterations allowed per load step [-] before cutting step size (typical: 8-15)
    tol_cr=1e-12,       # NR equilibrium convergence tolerance [-] (Energy norm |du^T R| [N*mm] when tol_rforce=False)
)

# =============================================================================
# === 6. TOPOLOGY OPTIMIZATION, CONTINUATION, PROJECTION, SYMMETRY & MMA ===
# =============================================================================
OPT = OptimizationConfig(
    # --- Volume constraint & density filter ---
    volfrac=0.50,               # Target material volume fraction V_f in (0, 1) [-]
    filter_radius=9.0,          # Conic density filter radius r_min [mm] (typical: 1.5-4.0 x element size)
    filter_enabled=True,        # Enable linear density filter H: True = ON | False = OFF
    filter_type="hat",          # Filter kernel type: "hat" -> linear conic weights max(r - dist, 0)
    # --- SIMP penalty continuation (Paper Sec. 7: pE 1->4, pL 4->7 in steps of 0.1 every 20 iters) ---
    continuation_enabled=True,  # Enable SIMP exponent continuation: True = ramp pE_ini->p_simp | False = fixed final p
    lp_conti=20,                # Iterations held at each SIMP continuation level [-] (typical: 10-25)
    pE_ini=1.0,                 # Initial nonlinear SIMP penalty p_E at iter 1 [-] (typical: 1.0-1.8)
    del_pE=0.1,                 # Step increment Delta_pE every lp_conti iterations [-] (typical: 0.1-0.5)
    pL_ini=4.0,                 # Initial linear LEI penalty p_L at iter 1 [-] (typically pE_ini + 3.0)
    del_pL=0.1,                 # Step increment Delta_pL every lp_conti iterations [-]
    # --- Smooth Heaviside projection ---
    projection_enabled=True,    # Enable tanh Heaviside projection rho(x_tilde; beta, eta): True = ON | False = OFF
    # Choice option: True delays Heaviside projection (beta=0) until SIMP continuation completes;
    # automatically forced False whenever geometric uncertainty is enabled (eta models geo UQ).
    projection_after_continuation=False and not (UQ.enabled and UQ.geometric.enabled),
    eta=0.5,                    # Heaviside projection threshold eta in (0, 1) [-] (0.5 = volume-neutral midpoint)
    beta_ini=1.0,               # Initial Heaviside sharpness beta at projection start [-] (typical: 1.0)
    del_beta=0.1,               # Step increment Delta_beta every lp_proj iterations [-]
    lp_proj=20,                 # Iterations held at each beta continuation level [-]
    beta_final=4.0,             # Final Heaviside sharpness beta_max [-] (typical: 4.0-16.0; higher = crisper 0/1)
    # --- Geometrical symmetry enforcement ---
    symmetry_enabled=True,      # Enforce design symmetry: True = ON | False = OFF
    # Symmetry code: 0=none | 21=vertical (|) | 22=horizontal (-) | 23=diag (\) | 24=anti-diag (/)
    #                41=quarter (+) | 42=diag quarter (X) | 8=eighth (+X)
    symmetry_type=21,
    # --- MMA optimizer & output cadence ---
    max_loop=820,               # Maximum outer MMA iterations [-] (620 continuation + 200 final convergence iters)
    mma_move=0.5,               # MMA move limit per iteration in (0, 1] [-] (typical: 0.1-0.5; lower = more stable)
    mma_c=1000.0,               # MMA constraint infeasibility penalty c_i [-] (standard Svanberg value: 1000.0)
    save_interval=5,            # Write full HDF5/XDMF field snapshot every N iterations [-]
)


# =============================================================================
# === 7. NON-DESIGN SOLID MASK & PROBLEM BUILDER ===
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
    """Load FEAP mesh and assemble the complete ProblemConfig from this card."""
    # --- Sub-step 1: Parse FEAP Q4 mesh (coordinates, connectivity, BCs, nodal loads) ---
    mesh = parse_feap_mesh(MESH_FILE if mesh_file is None else Path(mesh_file))

    # --- Sub-step 2: Apply optional CLI overrides and attach non-design solid mask ---
    opt = OptimizationConfig(
        **{
            **OPT.__dict__,
            "max_loop": OPT.max_loop if max_loop is None else max_loop,
            "save_interval": OPT.save_interval if save_interval is None else save_interval,
            "solid_elements": get_solid_elements(mesh),
        }
    )

    # --- Sub-step 3: Assemble immutable ProblemConfig bundle ---
    cfg = ProblemConfig(
        name=CASE_NAME,
        material=MATERIAL,
        section=SECTION,
        uq=UQ,
        solver=SOLVER,
        opt=opt,
    )
    return mesh, cfg
