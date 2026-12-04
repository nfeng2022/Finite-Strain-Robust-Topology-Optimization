"""Finite Strain Robust Topology Optimization (RTO) Library.

Python implementation of the computational framework from:
    N. Feng, G. Zhang, and K. Khandelwal,
    "Finite Strain Robust Topology Optimization Considering Multiple Uncertainties",
    International Journal for Numerical Methods in Engineering, 2025; 126:e70143.
    https://doi.org/10.1002/nme.70143

Package Architecture Overview:
    - config           : User-configurable material, section, UQ, solver, and MMA dataclasses
    - mesh             : 2D Q4 mesh container, FEAP reader/writer, and structured grid builder
    - element          : Q4 isoparametric shape functions, Gauss quadrature, reference matrices
    - kernels          : Numba-JIT hyperelasticity, FE assembly, UQ perturbation, and adjoint kernels
    - random_field     : Karhunen-Loeve (KL) expansion for material/geometric random fields
    - filters          : Linear hat density filter, Heaviside projection, and mesh symmetry maps
    - nonlinear_solver : Newton-Raphson equilibrium solver with adaptive load stepping & c-updates
    - uq_sensitivity   : 2nd-order perturbation UQ moments and exact adjoint sensitivity engine
    - optimizer        : Unified deterministic and robust topology optimization driver (MMA)
    - logger / io_xdmf / visualization : Live convergence logs, ParaView HDF5/XDMF, and GIF animations
"""

# === PUBLIC CONFIGURATION DATACLASSES ===
from .config import (
    MaterialConfig,
    SectionConfig,
    LoadUQConfig,
    MaterialUQConfig,
    GeometricUQConfig,
    UQConfig,
    NonlinearSolverConfig,
    OptimizationConfig,
    ProblemConfig,
)

# === LOGGING, MESHING, FEA SOLVER, OPTIMIZER, AND POST-PROCESSING EXPORTS ===
from .logger import OptimizationLogger
from .mesh import FEMesh, parse_feap_mesh, build_rect_mesh, write_feap_mesh
from .nonlinear_solver import FEASolution, LoadStepRecord, NRIterRecord
from .optimizer import TopologyOptimizer, OptimizationResult
from .visualization import generate_optimization_gif, generate_comparison_gif

# === PUBLIC API SYMBOL TABLE ===
__all__ = [
    "MaterialConfig",
    "SectionConfig",
    "LoadUQConfig",
    "MaterialUQConfig",
    "GeometricUQConfig",
    "UQConfig",
    "NonlinearSolverConfig",
    "OptimizationConfig",
    "ProblemConfig",
    "FEMesh",
    "parse_feap_mesh",
    "build_rect_mesh",
    "write_feap_mesh",
    "FEASolution",
    "LoadStepRecord",
    "NRIterRecord",
    "OptimizationLogger",
    "TopologyOptimizer",
    "OptimizationResult",
    "generate_optimization_gif",
    "generate_comparison_gif",
]
