"""Finite Strain Robust Topology Optimization (RTO) Library.

Python implementation of the computational framework from:
    N. Feng, G. Zhang, and K. Khandelwal,
    "Finite Strain Robust Topology Optimization Considering Multiple Uncertainties",
    International Journal for Numerical Methods in Engineering, 2025; 126:e70143.
    https://doi.org/10.1002/nme.70143
"""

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
from .logger import OptimizationLogger
from .mesh import FEMesh, parse_feap_mesh, build_rect_mesh, write_feap_mesh
from .nonlinear_solver import FEASolution, LoadStepRecord, NRIterRecord
from .optimizer import TopologyOptimizer, OptimizationResult
from .visualization import generate_optimization_gif, generate_comparison_gif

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
