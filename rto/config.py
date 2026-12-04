"""Configuration dataclasses for finite strain robust topology optimization.

This module mirrors the MATLAB property cards (``model_property_cards.m`` and
``OPTIMIZATION_*.m``) using strongly-typed Python dataclasses. Every user-facing
parameter below is documented with:
    1. Physical meaning and consistent engineering units (typically N, mm, MPa = N/mm^2)
    2. Valid option codes / allowed values
    3. Typical ranges and interactions with other parameters
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple
import numpy as np


# =============================================================================
# === 1. MATERIAL & ENERGY INTERPOLATION CONFIGURATION ===
# =============================================================================

@dataclass
class MaterialConfig:
    """Regularized Neo-Hookean hyperelastic + linear energy interpolation parameters.

    The nonlinear solid phase follows the plane-strain compressible Neo-Hookean
    strain energy density (Paper Eq. 11):
        psi(F) = 0.5 * kappa * (J - 1)^2 + 0.5 * mu * (J^(-2/3) * tr(C) - 3)
    To prevent excessive mesh distortion in low-density (void) elements during
    large deformations, an energy interpolation scheme (Wang et al., 2014; Paper
    Section 2.2.2) blends the nonlinear energy with a small-strain linear elastic
    energy using a smooth Heaviside weight ``gamma(rho; c, beta0)``.
    """

    # --- Base Hyperelastic Properties (Solid Phase) ---
    E: float = 0.85               # Young's modulus of solid phase [MPa = N/mm^2]; serves as nominal mean E[E0] when material UQ is enabled (typical elastomer: 0.5 - 3.0 MPa)
    nu: float = 0.4               # Poisson's ratio [-]; must satisfy -1 < nu < 0.5 for positive bulk modulus kappa (typical rubber/elastomer: 0.30 - 0.45)
    E_min_ratio: float = 1e-6     # Void stiffness ratio epsilon = E_min / E [-] for nonlinear SIMP interpolation (typical: 1e-9 to 1e-6; avoids singular K_T)

    # --- SIMP Penalization Exponents ---
    p_simp: float = 4.0           # Final SIMP penalization exponent p_E [-] for nonlinear Neo-Hookean modulus E(rho) = rho^pE*(E0 - E_min) + E_min (typical: 3.0 - 4.0)
    p_simpL: float = 7.0          # Final SIMP penalization exponent p_EL [-] for stabilizing linear-elastic energy modulus (typical: 6.0 - 8.0, > p_simp to suppress void stiffness)
    dminL: float = 1e-6           # Void stiffness ratio epsilon_L = E_minL / E0 [-] for linear energy interpolation (typical: 1e-6; scales linearly with uncertain E0)

    # --- Energy Interpolation (Wang et al. 2014) Controls ---
    interp_flag: bool = True      # Master switch for linear/nonlinear energy interpolation: True -> blend using gamma(rho) | False -> pure nonlinear Neo-Hookean (gamma = 1)
    c0: float = 0.1               # Initial Heaviside cutoff density c_0 [-] in gamma(rho) = 1 / (1 + exp(-beta0*(rho - c))) (Paper Section 2.2.2; typical: 0.05 - 0.20)
    dc: float = 0.02              # Adaptive increment delta_c [-] added to cutoff c whenever Newton-Raphson detects element inversion (det(F) <= tolj_gauss) (typical: 0.01 - 0.05)
    c_max: float = 1.05           # Upper bound on adaptive cutoff c [-] (Paper Section 2.2.2: nominal range [0.1, 1.0]; 1.05 allows full fallback to linear energy if needed)
    beta0: float = 120.0          # Steepness slope parameter beta_0 [-] of energy-interpolation Heaviside gamma(rho) (typical: 100.0 - 500.0; larger = sharper switch)
    tolj_gauss: float = 0.005     # Minimum acceptable Jacobian determinant det(F) [-] at any Gauss point before flagging element distortion & triggering step cutback / c-update (must be > 0; typical: 1e-3 - 1e-2)

    @property
    def E_min(self) -> float:
        """Absolute minimum (void) Young's modulus E_min = E_min_ratio * E [MPa]."""
        return self.E_min_ratio * self.E


# =============================================================================
# === 2. FINITE ELEMENT SECTION CONFIGURATION ===
# =============================================================================

@dataclass
class SectionConfig:
    """2D plane strain Q4 section properties.

    Note:
        This solver specializes to 2D plane strain (equivalent to MATLAB ``stype = 2``;
        whereas plane stress ``stype = 1`` is not used in the plane-strain Neo-Hookean
        constitutive kernels).
    """

    thickness: float = 10.0       # Out-of-plane section thickness t [mm] multiplying element area dA -> dV = t * det(J) * w_g (must be > 0; typical: 1.0 - 10.0 mm)
    intp: int = 2                 # 1D Gauss-Legendre quadrature order per axis: 1 -> 1x1 (reduced, 1 pt) | 2 -> 2x2 (standard full Q4, 4 pts) | 3 -> 3x3 (higher-order, 9 pts)


# =============================================================================
# === 3. UNCERTAINTY QUANTIFICATION (UQ) CONFIGURATIONS ===
# =============================================================================

@dataclass
class LoadUQConfig:
    """Gaussian nodal load uncertainty configuration (Paper Section 3.1.1).

    Models uncertain external nodal load vector as P(xi_1) = mu_P + L_c * xi_1,
    where xi_1 ~ N(0, I_2) are m1 = 2 independent standard normal random variables
    and L_c is the lower-triangular Cholesky factor of the 2x2 covariance matrix Sigma_P.
    """

    enabled: bool = False                      # Enable loading uncertainty: True -> adds m1 = 2 Gaussian load RVs | False -> deterministic load from mesh
    mu: Tuple[float, float] = (0.0, -0.08)     # Mean nodal load vector (mu_Px, mu_Py) [N] applied uniformly to all loaded nodes when enabled
    cov: Optional[np.ndarray] = None           # Full 2x2 positive-definite load covariance matrix Sigma_P [N^2]; takes precedence over ``std`` if both are provided
    std: Optional[Tuple[float, float]] = None  # Convenience uncorrelated standard deviations (sigma_Px, sigma_Py) [N]; constructs diagonal cov = diag(sx^2, sy^2) when ``cov`` is None

    def get_covariance(self) -> np.ndarray:
        """Return the 2x2 load covariance matrix Sigma_P [N^2] as float64."""
        # --- Prefer explicit full covariance matrix; fall back to diagonal stds ---
        if self.cov is not None:
            return np.asarray(self.cov, dtype=np.float64)
        if self.std is not None:
            return np.diag([self.std[0] ** 2, self.std[1] ** 2]).astype(np.float64)
        return np.zeros((2, 2), dtype=np.float64)

    def get_cholesky(self) -> np.ndarray:
        """Compute lower-triangular Cholesky factor L_c such that L_c @ L_c^T = Sigma_P."""
        cov = self.get_covariance()
        return np.linalg.cholesky(cov)


@dataclass
class MaterialUQConfig:
    """Lognormal Young's modulus random field configuration (Paper Section 3.1.2).

    Discretizes a spatially varying lognormal Young's modulus field E0(X, xi_2) =
    exp(mu + sigma * Z(X, xi_2)) using a Karhunen-Loeve (KL) expansion of an underlying
    zero-mean unit-variance Gaussian field Z with separable squared-exponential kernel.
    PDF type is fixed to ``'lognormal'`` (ensuring strictly positive modulus E0 > 0).

    Parameterization precedence:
        - If ``lognormal_sig`` is given, uses (``lognormal_mu``, ``lognormal_sig``) directly
          (computing ``lognormal_mu = ln(mu0) - 0.5*sig^2`` if ``lognormal_mu`` is None).
        - Otherwise, converts physical moments (``field_mean``, ``field_var``) of E0
          into exact underlying normal parameters (mu, sigma) of ln(E0).
    """

    enabled: bool = False                     # Enable spatially varying Young's modulus uncertainty: True -> KL expansion with m2 RVs | False -> deterministic E0 = MaterialConfig.E
    lc: Tuple[float, float] = (20.0, np.inf)  # Correlation lengths (l_cx, l_cy) [mm] in X and Y; use ``np.inf`` along an axis for 1D-constant (fully correlated) variation along that axis
    # Specify EITHER (mean, var) of E0 directly OR lognormal_sig directly
    lognormal_sig: Optional[float] = None     # Standard deviation sigma [-] of underlying Gaussian field ln(E0) (typical: 0.1 - 0.3; overrides field_var when set)
    lognormal_mu: Optional[float] = None      # Mean mu [-] of underlying Gaussian field ln(E0) (if None, derived so E[E0] matches field_mean or MaterialConfig.E)
    field_mean: Optional[float] = None        # Physical mean mu_0 = E[E0] [MPa] of lognormal modulus field (defaults to MaterialConfig.E if None)
    field_var: Optional[float] = None         # Physical variance sigma_0^2 = Var[E0] [MPa^2] of lognormal modulus field (defaults to 0.0625 if None and lognormal_sig is None)
    kl_threshold: float = 0.90                # Cumulative KL eigenvalue energy threshold in (0, 1] determining truncation order m2 (typical: 0.90 - 0.99; higher -> more modes)

    def get_lognormal_params(self, default_E: float) -> Tuple[float, float]:
        """Return underlying normal parameters (mu, sig) of ln(E0) from user inputs."""
        # --- Branch 1: Direct log-space parameterization via lognormal_sig ---
        if self.lognormal_sig is not None:
            sig = float(self.lognormal_sig)
            if self.lognormal_mu is not None:
                mu = float(self.lognormal_mu)
            else:
                mu0 = default_E if self.field_mean is None else float(self.field_mean)
                mu = float(np.log(mu0) - 0.5 * sig ** 2)
            return mu, sig

        # --- Branch 2: Physical-space moment matching from (field_mean, field_var) ---
        mu0 = default_E if self.field_mean is None else float(self.field_mean)
        var0 = 0.0625 if self.field_var is None else float(self.field_var)
        sig2 = float(np.log(1.0 + var0 / (mu0 ** 2)))
        sig = float(np.sqrt(sig2))
        mu = float(np.log(mu0 ** 2 / np.sqrt(mu0 ** 2 + var0)))
        return mu, sig


@dataclass
class GeometricUQConfig:
    """Uniform projection threshold eta random field configuration (Paper Section 3.1.3).

    Models spatially varying manufacturing (over-/under-etching) uncertainty via a
    Uniform[lb, ub] random field for the Heaviside projection cutoff threshold
    ``eta(X, xi_3) = lb + (ub - lb) * Phi(Z(X, xi_3))``, where Z is expanded via KL.
    PDF type is fixed to ``'uniform'``.

    Interaction:
        Whenever ``GeometricUQConfig.enabled = True`` (and ``UQConfig.enabled = True``):
          1. ``OptimizationConfig.projection_after_continuation`` is automatically
             overridden to ``False`` because projection cutoff ``eta`` must be active
             from iteration 1 to represent geometric uncertainty.
          2. The nominal cutoff threshold used at xi = 0 is ``eta0 = 0.5 * (lb + ub)``,
             superseding ``OptimizationConfig.eta``.
    """

    enabled: bool = False                     # Enable geometric/manufacturing threshold uncertainty: True -> KL expansion with m3 RVs | False -> deterministic eta
    lc: Tuple[float, float] = (20.0, np.inf)  # Correlation lengths (l_cx, l_cy) [mm] in X and Y; ``np.inf`` enforces uniform threshold along that axis
    lb: float = 0.3                           # Lower bound eta_min [-] of Uniform(lb, ub) threshold (dilated/over-deposited bound; must satisfy 0 < lb < ub < 1, typical: 0.2 - 0.4)
    ub: float = 0.8                           # Upper bound eta_max [-] of Uniform(lb, ub) threshold (eroded/over-etched bound; must satisfy 0 < lb < ub < 1, typical: 0.6 - 0.8)
    kl_threshold: float = 0.90                # Cumulative KL eigenvalue energy threshold in (0, 1] determining truncation order m3 (typical: 0.90 - 0.99)


@dataclass
class UQConfig:
    """Combined uncertainty quantification parameters for robust objective E[f] + alpha * Std[f]."""

    enabled: bool = False                                                # Master UQ switch: True -> evaluate 2nd-order perturbation UQ & robust adjoints | False -> purely deterministic TO
    alpha: float = 1.0                                                   # Risk-aversion weight alpha >= 0 in robust objective J = E[f] + alpha * Std[f] (0.0 -> mean-only | 1.0-3.0 -> robust)
    loading: LoadUQConfig = field(default_factory=LoadUQConfig)          # Sub-config for Gaussian external nodal load uncertainty (m1 = 2 RVs)
    material: MaterialUQConfig = field(default_factory=MaterialUQConfig) # Sub-config for lognormal Young's modulus random field (m2 RVs)
    geometric: GeometricUQConfig = field(default_factory=GeometricUQConfig)  # Sub-config for uniform projection threshold random field (m3 RVs)

    @property
    def any_active(self) -> bool:
        """Return True iff master UQ switch and at least one uncertainty source are enabled."""
        return self.enabled and (
            self.loading.enabled or self.material.enabled or self.geometric.enabled
        )


# =============================================================================
# === 4. NONLINEAR NEWTON-RAPHSON FEA SOLVER CONFIGURATION ===
# =============================================================================

@dataclass
class NonlinearSolverConfig:
    """Nonlinear Newton-Raphson solver parameters with adaptive load-stepping and c-updates."""

    # --- Load-Stepping Control Scheme ---
    scheme_type: int = 2          # Load increment scheme code: 1 -> Fixed uniform load steps (1/num_fixed_steps) | 2 -> Adaptive variable load-step NR (recommended for finite strain)
    num_fixed_steps: int = 20     # Number of equal load increments when scheme_type == 1 (ignored when scheme_type == 2; typical: 10 - 50)
    ini_incr: float = 0.2         # Initial dimensionless load factor increment dLambda_0 in (0, 1] for scheme_type == 2 (typical: 0.1 - 0.25)
    min_incr: float = 1e-3        # Minimum allowed load increment dLambda_min [-] before declaring step failure and incrementing energy-interpolation cutoff c += dc (typical: 1e-4 - 1e-2)
    max_incr: float = 0.25        # Maximum allowed load increment dLambda_max in (0, 1] during adaptive growth (typical: 0.2 - 0.5)
    iter_d: int = 5               # Target (desired) Newton-Raphson iterations per load step used to scale next dLambda (typical: 4 - 6)
    iter_buffer: int = 1          # Dead-band tolerance around iter_d: dLambda is kept constant when |iter - iter_d| <= iter_buffer (typical: 1)
    incr_factor: float = 1.5      # Multiplicative growth/cutback factor (> 1.0) for adapting dLambda when step converges fast or fails (typical: 1.5 - 2.0)

    # --- Newton-Raphson Equilibrium Convergence Controls ---
    max_iter: int = 10            # Maximum Newton-Raphson iterations allowed per load step before cutting back dLambda (typical: 8 - 15)
    tol_cr: float = 1e-12         # Convergence threshold for equilibrium residual metric (typical: 1e-12 for energy norm, 1e-8 to 1e-10 for force norm)
    tol_rforce: bool = False      # Convergence metric selector: False -> Energy norm |du^T R| (default, scale-invariant) | True -> Euclidean residual force norm ||R||_2 on free DOFs
    max_c_updates: int = 50       # Maximum adaptive cutoff updates (c -> c + dc) allowed per nonlinear FEA solve before raising RuntimeError (typical: 30 - 50)
    verbose: bool = False         # Console diagnostic flag: True -> print step-by-step load ratio & NR progress | False -> quiet solver


# =============================================================================
# === 5. TOPOLOGY OPTIMIZATION (FILTER, PROJECTION, CONTINUATION, MMA) ===
# =============================================================================

@dataclass
class OptimizationConfig:
    """Topology optimization hyperparameters (filter, projection, continuation, symmetry, MMA)."""

    # --- Volume Constraint & Spatial Density Filter ---
    volfrac: float = 0.5                # Target allowable solid volume fraction V / V_domain in (0, 1) (typical: 0.2 - 0.5)
    filter_radius: float = 9.0          # Linear conic ("hat") density filter radius R_min [mm] (must exceed ~1.5x element size to prevent checkerboarding)
    filter_enabled: bool = True         # Enable spatial density filter x_filt = H @ x: True -> filtered (mesh-independent) | False -> raw element densities
    filter_type: str = "hat"            # Filter kernel type: 'hat' -> linear conic weight w_pq = max(R - ||X_p - X_q||, 0) (matches MATLAB get_neighbor_list.m)
    filter_include_solid: bool = False  # Fixed-solid filter coupling: True -> include non-design solid elements in H neighborhood (matches MATLAB fixlayer=0) | False -> exclude solid layer from H

    # --- SIMP Penalty Continuation Scheme ---
    continuation_enabled: bool = True   # Enable piecewise-constant continuation on SIMP exponents pE and pEL: True -> ramp from p*_ini to p_simp* | False -> fixed final exponents
    lp_conti: int = 20                  # Number of MMA iterations held at each continuation stage before incrementing pE and pEL (typical: 10 - 25)
    pE_ini: float = 1.0                 # Initial nonlinear SIMP exponent p_E at iteration 1 (1.0 -> convex initial problem; ramps by +del_pE up to MaterialConfig.p_simp)
    del_pE: float = 0.1                 # Step increment delta_pE added every lp_conti iterations until reaching MaterialConfig.p_simp (typical: 0.1 - 0.5)
    pL_ini: float = 4.0                 # Initial linear-energy SIMP exponent p_EL at iteration 1 (ramps by +del_pL up to MaterialConfig.p_simpL)
    del_pL: float = 0.1                 # Step increment delta_pL added every lp_conti iterations until reaching MaterialConfig.p_simpL (typical: 0.1 - 0.5)

    # --- Optional UQ Continuation Stabilization (for severe snap-through bifurcations, e.g., alpha=0 RD-7) ---
    alpha_conti_init: Optional[float] = None  # Temporary risk weight alpha used during early iterations 1..alpha_conti_switch_iter (None -> disabled, use UQConfig.alpha throughout)
    alpha_conti_switch_iter: int = 0          # Iteration index after which alpha and load_std_conti_scale revert to exact target values (0 -> disabled)
    load_std_conti_scale: float = 1.0         # Temporary multiplier on load Cholesky factor L_c during early UQ continuation (1.0 -> unscaled; < 1.0 damps early load variance)

    # --- Smooth Heaviside Projection (Eq. 3) ---
    projection_enabled: bool = True           # Enable tanh Heaviside projection rho = (tanh(beta*eta) + tanh(beta*(x_filt - eta))) / (tanh(beta*eta) + tanh(beta*(1-eta)))
    # If True, delay Heaviside projection until SIMP continuation completes (beta=0 during
    # continuation, then steps beta_ini -> beta_final). Automatically forced False whenever
    # geometric uncertainty is enabled, since the cutoff threshold eta models geometric UQ.
    projection_after_continuation: bool = False  # Delay projection until SIMP continuation finishes (auto-overridden to False if UQConfig.enabled and GeometricUQConfig.enabled)
    eta: float = 0.5                          # Deterministic projection cutoff threshold eta in (0, 1) (standard volume-preserving value: 0.5; overridden by 0.5*(lb+ub) when geometric UQ is active)
    beta_ini: float = 1.0                     # Initial projection sharpness parameter beta [-] when projection activates (typical: 1.0; small -> nearly linear)
    del_beta: float = 0.1                     # Step increment delta_beta added every lp_proj iterations up to beta_final (typical: 0.1 - 1.0)
    lp_proj: int = 20                         # Number of MMA iterations held at each projection sharpness level beta (typical: 15 - 30)
    beta_final: float = 4.0                   # Final projection sharpness parameter beta_max [-] (typical: 4.0 - 16.0; larger -> crisper 0/1 design)

    # --- Geometrical Design Symmetry Enforcement (Structured 2D Mesh) ---
    # Valid symmetry_type option codes (matching MATLAB symm_type):
    #   0  -> none (full mesh design variables)
    #   21 -> vertical X-mirror (|, left-right symmetry)
    #   22 -> horizontal Y-mirror (-, top-bottom symmetry)
    #   23 -> main diagonal mirror (\, requires square mesh nelx == nely)
    #   24 -> anti-diagonal mirror (/, requires square mesh nelx == nely)
    #   41 -> quarter symmetry (+, both X and Y mirrors)
    #   42 -> diagonal quarter symmetry (X, requires nelx == nely; reserved in MATLAB)
    #   8  -> eighth symmetry (+X, requires nelx == nely; reserved in MATLAB)
    symmetry_enabled: bool = True             # Enable reduced-space symmetry projection: True -> enforce symmetry_type | False -> unconstrained asymmetric design
    symmetry_type: int = 21                   # Symmetry code: 0=none | 21=vertical(|) | 22=horizontal(-) | 23=diag(\) | 24=anti-diag(/) | 41=quarter(+)

    # --- Method of Moving Asymptotes (MMA) Optimizer Parameters ---
    max_loop: int = 800                       # Maximum outer MMA design iterations (typical: 300 - 1000 depending on continuation length)
    mma_move: float = 0.5                     # MMA move limit on design variable change per iteration in (0, 1] (typical: 0.1 - 0.5; smaller -> more conservative)
    mma_c: float = 1000.0                     # MMA artificial variable penalty parameter c_i for constraint feasibility (standard Svanberg default: 1000.0)
    tol_x: float = 1e-15                      # Convergence tolerance on max design change max|x_new - x_old| (1e-15 effectively runs full max_loop; typical early stop: 1e-3)
    tol_f: float = 1e-15                      # Convergence tolerance on relative objective change |f_new - f_old|/|f_old| (1e-15 effectively runs full max_loop)

    # --- Output & Non-Design Regions ---
    save_interval: int = 5                    # Frequency [iterations] for writing full displacement/density/stress snapshots to HDF5/XDMF (iter 1 and final iter are always saved)
    solid_elements: Optional[Sequence[int]] = None  # Optional 0-indexed element IDs locked to solid phase (x_phys = 1.0, e.g., load-application pad or support strip)


# =============================================================================
# === 6. TOP-LEVEL PROBLEM SPECIFICATION ===
# =============================================================================

@dataclass
class ProblemConfig:
    """Complete problem specification aggregating material, section, UQ, solver, and optimizer settings."""

    name: str = "rto_problem"                                                # Descriptive problem identifier used in console prints, log headers, and HDF5 metadata
    material: MaterialConfig = field(default_factory=MaterialConfig)         # Hyperelastic material + SIMP + energy interpolation configuration
    section: SectionConfig = field(default_factory=SectionConfig)            # 2D Q4 thickness and Gauss quadrature order
    uq: UQConfig = field(default_factory=UQConfig)                           # Master UQ switch, risk weight alpha, and load/material/geometric uncertainty configs
    solver: NonlinearSolverConfig = field(default_factory=NonlinearSolverConfig)  # Nonlinear Newton-Raphson load-stepping and convergence parameters
    opt: OptimizationConfig = field(default_factory=OptimizationConfig)      # Density filter, Heaviside projection, continuation, symmetry, and MMA parameters
