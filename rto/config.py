"""Configuration dataclasses for finite strain robust topology optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple
import numpy as np


@dataclass
class MaterialConfig:
    """Regularized Neo-Hookean hyperelastic + linear energy interpolation parameters."""

    E: float = 0.85               # Young's modulus of solid phase (mean if uncertain)
    nu: float = 0.4               # Poisson's ratio
    E_min_ratio: float = 1e-6     # Void stiffness ratio epsilon = E_min / E
    p_simp: float = 4.0           # Final SIMP penalization for nonlinear energy
    p_simpL: float = 7.0          # Final SIMP penalization for linear energy
    dminL: float = 1e-6           # Void stiffness ratio for linear energy
    interp_flag: bool = True      # Enable linear energy interpolation scheme
    c0: float = 0.1               # Initial Heaviside cutoff c in gamma(rho)
    dc: float = 0.02              # Adaptive increment for cutoff c
    c_max: float = 1.05           # Maximum allowed cutoff c (Paper Section 2.2.2: c in [0.1, 1.0])
    beta0: float = 120.0          # Slope parameter beta_0 in gamma(rho)
    tolj_gauss: float = 0.005     # Minimum acceptable det(F) at Gauss points

    @property
    def E_min(self) -> float:
        return self.E_min_ratio * self.E


@dataclass
class SectionConfig:
    """2D plane strain Q4 section properties."""

    thickness: float = 10.0       # Out-of-plane thickness (mm)
    intp: int = 2                 # Gauss quadrature points per direction (2 -> 2x2)


@dataclass
class LoadUQConfig:
    """Gaussian nodal load uncertainty configuration."""

    enabled: bool = False
    mu: Tuple[float, float] = (0.0, -0.08)
    cov: Optional[np.ndarray] = None  # 2x2 covariance matrix Sigma_P
    std: Optional[Tuple[float, float]] = None  # Convenience diagonal stds (sx, sy)

    def get_covariance(self) -> np.ndarray:
        if self.cov is not None:
            return np.asarray(self.cov, dtype=np.float64)
        if self.std is not None:
            return np.diag([self.std[0] ** 2, self.std[1] ** 2]).astype(np.float64)
        return np.zeros((2, 2), dtype=np.float64)

    def get_cholesky(self) -> np.ndarray:
        cov = self.get_covariance()
        return np.linalg.cholesky(cov)


@dataclass
class MaterialUQConfig:
    """Lognormal Young's modulus random field configuration."""

    enabled: bool = False
    lc: Tuple[float, float] = (20.0, np.inf)  # Correlation lengths (l_cx, l_cy)
    # Specify EITHER (mean, var) of E0 directly OR lognormal_sig directly
    lognormal_sig: Optional[float] = None     # sigma of ln(E0)
    lognormal_mu: Optional[float] = None      # mu of ln(E0)
    field_mean: Optional[float] = None        # mu_0 = E[E0]
    field_var: Optional[float] = None         # sigma_0^2 = Var[E0]
    kl_threshold: float = 0.90                # Cumulative spectrum cutoff

    def get_lognormal_params(self, default_E: float) -> Tuple[float, float]:
        """Return (mu, sig) of ln(E0)."""
        if self.lognormal_sig is not None:
            sig = float(self.lognormal_sig)
            if self.lognormal_mu is not None:
                mu = float(self.lognormal_mu)
            else:
                mu0 = default_E if self.field_mean is None else float(self.field_mean)
                mu = float(np.log(mu0) - 0.5 * sig ** 2)
            return mu, sig
        mu0 = default_E if self.field_mean is None else float(self.field_mean)
        var0 = 0.0625 if self.field_var is None else float(self.field_var)
        sig2 = float(np.log(1.0 + var0 / (mu0 ** 2)))
        sig = float(np.sqrt(sig2))
        mu = float(np.log(mu0 ** 2 / np.sqrt(mu0 ** 2 + var0)))
        return mu, sig


@dataclass
class GeometricUQConfig:
    """Uniform projection threshold eta random field configuration."""

    enabled: bool = False
    lc: Tuple[float, float] = (20.0, np.inf)  # Correlation lengths (l_cx, l_cy)
    lb: float = 0.3                           # Uniform lower bound eta_min
    ub: float = 0.8                           # Uniform upper bound eta_max
    kl_threshold: float = 0.90                # Cumulative spectrum cutoff


@dataclass
class UQConfig:
    """Combined uncertainty quantification parameters."""

    enabled: bool = False
    alpha: float = 1.0  # Weight on standard deviation: E[f] + alpha * Std[f]
    loading: LoadUQConfig = field(default_factory=LoadUQConfig)
    material: MaterialUQConfig = field(default_factory=MaterialUQConfig)
    geometric: GeometricUQConfig = field(default_factory=GeometricUQConfig)

    @property
    def any_active(self) -> bool:
        return self.enabled and (
            self.loading.enabled or self.material.enabled or self.geometric.enabled
        )


@dataclass
class NonlinearSolverConfig:
    """Nonlinear Newton-Raphson solver parameters."""

    scheme_type: int = 2          # 1 -> Fixed step NR, 2 -> Adaptive load-step NR
    num_fixed_steps: int = 20
    ini_incr: float = 0.2         # Initial load increment
    min_incr: float = 1e-3        # Minimum load increment before c-update
    max_incr: float = 0.25        # Maximum load increment
    iter_d: int = 5               # Desired NR iterations per step
    iter_buffer: int = 1
    incr_factor: float = 1.5
    max_iter: int = 10            # Max NR iterations per load step
    tol_cr: float = 1e-12         # Convergence tolerance
    tol_rforce: bool = False      # False -> Energy norm |du^T R|, True -> ||R||_2
    max_c_updates: int = 50       # Max adaptive c updates per FEA solve
    verbose: bool = False


@dataclass
class OptimizationConfig:
    """Topology optimization hyperparameters (filter, projection, continuation, MMA)."""

    volfrac: float = 0.5
    filter_radius: float = 9.0
    filter_enabled: bool = True
    filter_type: str = "hat"
    filter_include_solid: bool = False  # True matches MATLAB fixlayer=0 (solid layer included in H)
    # Continuation
    continuation_enabled: bool = True
    lp_conti: int = 20
    pE_ini: float = 1.0
    del_pE: float = 0.1
    pL_ini: float = 4.0
    del_pL: float = 0.1
    # Optional UQ continuation stabilization for snap-through bifurcations (e.g., alpha=0 RD-7)
    alpha_conti_init: Optional[float] = None
    alpha_conti_switch_iter: int = 0
    load_std_conti_scale: float = 1.0
    # Heaviside projection
    projection_enabled: bool = True
    # If True, delay Heaviside projection until SIMP continuation completes (beta=0 during
    # continuation, then steps beta_ini -> beta_final). Automatically forced False whenever
    # geometric uncertainty is enabled, since the cutoff threshold eta models geometric UQ.
    projection_after_continuation: bool = False
    eta: float = 0.5
    beta_ini: float = 1.0
    del_beta: float = 0.1
    lp_proj: int = 20
    beta_final: float = 4.0
    # Geometrical symmetry: 0=none, 21=|, 22=-, 23=\, 24=/, 41=+, 42=X, 8=+X
    symmetry_enabled: bool = True
    symmetry_type: int = 21
    # MMA
    max_loop: int = 800
    mma_move: float = 0.5
    mma_c: float = 1000.0
    tol_x: float = 1e-15
    tol_f: float = 1e-15
    # Output
    save_interval: int = 5        # Save full displacement/field snapshot every N iters
    solid_elements: Optional[Sequence[int]] = None  # 0-indexed non-design solid elements


@dataclass
class ProblemConfig:
    """Complete problem specification."""

    name: str = "rto_problem"
    material: MaterialConfig = field(default_factory=MaterialConfig)
    section: SectionConfig = field(default_factory=SectionConfig)
    uq: UQConfig = field(default_factory=UQConfig)
    solver: NonlinearSolverConfig = field(default_factory=NonlinearSolverConfig)
    opt: OptimizationConfig = field(default_factory=OptimizationConfig)
