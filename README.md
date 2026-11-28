# Finite-Strain Robust Topology Optimization (`finite-strain-robust-topopt`)

A high-performance, open-source Python library for **robust topology optimization (RTO) of finite-strain hyperelastic continuum structures** under simultaneous **loading, material, and geometric uncertainties**.

This repository is a complete, vectorized, Numba-accelerated Python re-implementation of the MATLAB framework developed for:

> **Nan Feng, Guodong Zhang, and Kapil Khandelwal**, *"Finite Strain Robust Topology Optimization Considering Multiple Uncertainties"*, *International Journal for Numerical Methods in Engineering*, 2025; 126:e70143. DOI: [10.1002/nme.70143](https://doi.org/10.1002/nme.70143)

All analysis data are archived in compressed **HDF5 (`.h5`)** format alongside **XDMF (`.xmf`)** temporal metadata for direct interactive 2D/3D inspection, deformed-mesh warping, and animation in **ParaView**.

---

## Table of Contents

1. [Functional Purpose & Methodology](#functional-purpose--methodology)
2. [Visualized Optimization Results](#visualized-optimization-results)
   - [Example 1: Compression Block](#example-1-compression-block)
   - [Example 2: Clamped Beam](#example-2-clamped-beam)
   - [Example 3: Pinned Column](#example-3-pinned-column)
   - [Benchmark Summary](#benchmark-summary)
3. [Dependencies & Installation](#dependencies--installation)
4. [Repository Structure](#repository-structure)
5. [User Manual](#user-manual)
   - [Running the Benchmark Examples (CLI)](#running-the-benchmark-examples-cli)
   - [Python API Quick Start](#python-api-quick-start)
   - [Visualization in ParaView](#visualization-in-paraview)
   - [Running the Verification Test Suite](#running-the-verification-test-suite)
6. [Citation](#citation)
7. [License](#license)

---

## Functional Purpose & Methodology

Deterministic finite-strain topology optimization can produce slender, imperfection-sensitive structures that lose stiffness or buckle under small perturbations in loading, material properties, or manufacturing tolerances. This library addresses that challenge through a fully coupled nonlinear finite-element, uncertainty quantification (UQ), and analytical sensitivity framework:

- **Finite-Strain Hyperelastic Mechanics**: Total Lagrangian Q4 continuum finite elements with a regularized Neo-Hookean hyperelastic strain energy density and exact 1st/2nd/3rd/4th-order stress-elasticity tensors ($\mathbf{P}, \mathbb{A}_4, \mathbb{A}_6, \mathbb{A}_8$).
- **Mesh Distortion Stabilization (Adaptive Linear Energy Interpolation)**: Smooth Heaviside weighting $\gamma(\bar{x})$ interpolates between nonlinear hyperelastic energy (solid regions) and linearized small-strain energy (void regions), with automatic threshold adaptation (`c`-update) whenever element inversion ($\det \mathbf{F} \le J_{\mathrm{tol}}$) or Newton-Raphson divergence is detected.
- **Multi-Source Uncertainty Representation**:
  - *Loading uncertainty*: Multivariate Gaussian nodal force vector ($\boldsymbol{\mu}_F, \boldsymbol{\Sigma}_F$).
  - *Material uncertainty*: Spatially varying lognormal Young's modulus random field discretized via exact Kronecker Karhunen-Loève (KL) expansion of a Gaussian covariance kernel.
  - *Geometric uncertainty*: Spatially varying uniform projection-threshold random field $\bar{\eta}(\mathbf{x})$ modeling erosion/dilation manufacturing imperfections via KL expansion.
- **Second-Order Stochastic Perturbation UQ**: Computes mean $\mathbb{E}[f_0]$ and standard deviation $\mathrm{Std}[f_0]$ of the finite-strain end-compliance $f_0 = \mathbf{f}_{\mathrm{ext}}^\top \mathbf{u}$ by solving 1st-order ($m$ systems) and 2nd-order ($m(m+1)/2$ systems) tangent perturbation equations reusing a single sparse LU factorization of the converged tangent stiffness $\mathbf{K}_T$.
- **Exact Coupled Adjoint Sensitivity Analysis**: Analytically computes $\mathrm{d}\mathcal{F}_0/\mathrm{d}\mathbf{x}$ for the robust objective $\mathcal{F}_0 = \mathbb{E}[f_0] + \alpha\,\mathrm{Std}[f_0]$ (verified against central finite differences to $10^{-6}\text{--}10^{-8}$ relative error).
- **Filtering, Projection, Symmetry & Optimization**: Conic density filter (sparse KD-tree construction), smooth Heaviside projection with continuation on $(p_E, p_L, \beta)$, exact symmetry enforcement (half-symmetry `21/22/23/24`, quarter-symmetry `41`), and Krister Svanberg's Method of Moving Asymptotes (**MMA**).
- **Performance**: Parallel JIT-compiled element assembly and high-order tensor contraction kernels via **Numba** (`@njit(parallel=True)`), paired with sparse SuperLU (`scipy.sparse.linalg.splu`) factorizations.

---

## Visualized Optimization Results

All three benchmark problems from Section 7 of the paper were run in both **deterministic** and **robust** modes. Red denotes solid material ($\bar{x} = 1$) and blue denotes void ($\bar{x} = 0$).

### Example 1: Compression Block

- **Domain**: $300 \times 300\text{ mm}$, thickness $10\text{ mm}$, $80 \times 80$ Q4 mesh, $E = 0.85\text{ MPa}$, $\nu = 0.4$, $V_f = 0.50$, total vertical top load $-12.88\text{ N}$, vertical half-symmetry (`21`).
- **Uncertainties (Robust)**: Combined loading ($\sigma_F / |F_y| = 3.95\%$), material ($E \sim \mathrm{Lognormal}(0.85, 0.0625)$, $l_c = (40, \infty)\text{ mm}$, 5 KL modes), and geometric ($\bar{\eta} \sim \mathcal{U}[0.3, 0.8]$, $l_c = (60, \infty)\text{ mm}$, 4 KL modes), $m = 11$ random variables, $\alpha = 1.0$.
- **Observation**: The deterministic optimum forms slender vertical columns aligned strictly with the nominal downward load, whereas the robust optimum develops diagonal shear-bracing struts and an X-braced core to resist uncertain lateral loads, material softening, and boundary erosion.

![Compression Block Comparison](docs/animations/compression_block_comparison.gif)

| Deterministic Optimization Evolution | Robust Optimization Evolution (Load + Material + Geometric) |
| :---: | :---: |
| ![Compression Block Det](docs/animations/compression_block_det.gif) | ![Compression Block Robust](docs/animations/compression_block_robust.gif) |

---

### Example 2: Clamped Beam

- **Domain**: $300 \times 100\text{ mm}$, thickness $100\text{ mm}$, $120 \times 40$ Q4 mesh, $E = 10\text{ MPa}$, $\nu = 0.4$, $V_f = 0.20$, top-center downward load $-810\text{ N}$ over a $10\text{ mm}$ solid pad, vertical half-symmetry (`21`).
- **Uncertainties (Robust)**: Combined loading ($\sigma_F / |F_y| = 8.89\%$) and material ($E \sim \mathrm{Lognormal}(10, 4)$, $l_c = (90, \infty)\text{ mm}$, 3 KL modes), $m = 5$ random variables, $\alpha = 1.0$.
- **Observation**: Under large deformation, the deterministic design transitions into a nonlinear tension-hanging V-truss with an open central A-frame. Incorporating load and material uncertainties introduces a central vertical stiffening strut inside the A-frame and shallower tension chords to stabilize the load path and reduce compliance variance.

![Clamped Beam Comparison](docs/animations/clamped_beam_comparison.gif)

| Deterministic Optimization Evolution | Robust Optimization Evolution (Load + Material) |
| :---: | :---: |
| ![Clamped Beam Det](docs/animations/clamped_beam_det.gif) | ![Clamped Beam Robust](docs/animations/clamped_beam_robust.gif) |

---

### Example 3: Pinned Column

- **Domain**: $1200 \times 3600\text{ mm}$, thickness $100\text{ mm}$, $60 \times 180$ Q4 mesh, $E = 3\text{ MPa}$, $\nu = 0.4$, $V_f = 0.25$, top-center compressive load $-1500\text{ N}$ with bottom pin and top roller supports, quarter-symmetry (`41`).
- **Uncertainties (Robust)**: Spatially varying material random field ($E \sim \mathrm{Lognormal}(3.0, 0.5625)$, $l_c = (100, \infty)\text{ mm}$, 7 KL modes) and geometric random field, $\alpha = 1.0$.
- **Observation**: Without explicit buckling constraints, deterministic compliance minimization converges to a solid straight column susceptible to Euler buckling. Introducing symmetry-breaking random fields naturally promotes a wider hollow laced/braced column geometry with substantially higher bending stiffness.

![Pinned Column Comparison](docs/animations/pinned_column_comparison.gif)

| Deterministic Optimization Evolution | Robust Optimization Evolution |
| :---: | :---: |
| ![Pinned Column Det](docs/animations/pinned_column_det.gif) | ![Pinned Column Robust](docs/animations/pinned_column_robust.gif) |

---

### Benchmark Summary

| Example | Mesh (`nelx × nely`) | Mode | Uncertainties ($m$) | Iterations | Final Objective $\mathcal{F}_0$ | Mean $\mathbb{E}[f_0]$ | Std $\mathrm{Std}[f_0]$ | Volume Frac. |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Compression Block** | `80 × 80` | Deterministic | — (`0`) | 820 | `38.88` | `38.88` | `0.00` | `0.5000` |
| **Compression Block** | `80 × 80` | Robust ($\alpha=1$) | Load + Mat + Geo (`11`) | 500 | `58.80` | `48.05` | `10.75` | `0.5000` |
| **Clamped Beam** | `120 × 40` | Deterministic | — (`0`) | 550 | `19,206.18` | `19,206.18` | `0.00` | `0.2000` |
| **Clamped Beam** | `120 × 40` | Robust ($\alpha=1$) | Load + Mat (`5`) | 550 | `26,030.13` | `21,672.49` | `4,357.63` | `0.2000` |
| **Pinned Column** | `60 × 180` | Deterministic | — (`0`) | 520 | `92,735.52` | `92,735.52` | `0.00` | `0.2500` |
| **Pinned Column** | `60 × 180` | Robust ($\alpha=1$) | Mat + Geo (`9`) | 520 | `276,185.95` | `182,299.89` | `93,886.07` | `0.2442` |

---

## Dependencies & Installation

### System Requirements
- **Python** $\ge 3.10$ (tested on Python 3.12)
- **ParaView** $\ge 5.10$ (optional, for interactive `.xmf`/`.h5` visualization and deformed-mesh rendering)

### Python Dependencies

| Package | Version | Role |
| :--- | :---: | :--- |
| `numpy` | `>= 1.24` | Core array algebra and linear solvers |
| `scipy` | `>= 1.10` | Sparse CSC matrices, SuperLU (`splu`), KD-tree density filter, eigensolvers |
| `numba` | `>= 0.58` | Multi-threaded JIT-compiled finite-strain assembly, UQ, and adjoint kernels |
| `h5py` | `>= 3.9` | Compressed HDF5 archival of mesh, configuration, KL modes, history, and field snapshots |
| `matplotlib` | `>= 3.7` | 2D topology rendering and convergence plotting |
| `pillow` | `>= 10.0` | Palette-optimized animated GIF generation |
| `pytest` | `>= 7.4` | Unit, finite-difference sensitivity, Monte Carlo UQ, and end-to-end verification tests |

### Installation

```bash
git clone https://github.com/nfeng2022/Finite-Strain-Robust-Topology-Optimization.git
cd Finite-Strain-Robust-Topology-Optimization

python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[dev]"
```

---

## Repository Structure

```text
Finite-Strain-Robust-Topology-Optimization/
├── rto/
│   ├── __init__.py           # Public package exports
│   ├── config.py             # Dataclasses for material, section, UQ, solver, and optimizer settings
│   ├── mesh.py               # Structured Q4 mesh builder, FEAP .txt parser/writer, DOF/COO index maps
│   ├── element.py            # 2D Q4 shape functions, Gauss integration, Bm/BmL operators, linear Ktl
│   ├── kernels.py            # Numba parallel kernels: Neo-Hookean (P, A4, A6, A8), FEA, UQ1/UQ2, Adjoint
│   ├── random_field.py       # Kronecker Karhunen-Loève (KL) expansion & Monte Carlo field sampler
│   ├── nonlinear_solver.py   # Adaptive/fixed load-step Newton-Raphson solver with LEI c-adaptation
│   ├── uq_sensitivity.py     # Deterministic & 2nd-order perturbation UQ + coupled adjoint sensitivity
│   ├── filters.py            # Sparse conic density filter, Heaviside projection, symmetry operators
│   ├── mma.py                # Method of Moving Asymptotes (Svanberg mmasub / subsolv)
│   ├── io_xdmf.py            # HDF5 (.h5) analysis archiver and ParaView XDMF 2.0 (.xmf) writer
│   ├── optimizer.py          # Main TopologyOptimizer loop with continuation and checkpoint streaming
│   └── visualization.py      # Animated GIF & side-by-side comparison generator from HDF5 archives
├── examples/
│   ├── run_all.py            # Batch runner for all three examples (det + robust)
│   ├── compression_block/    # Example 1: Compression Block (Section 7.1)
│   │   ├── main_scripts/           # run_det.py, run_robust.py
│   │   ├── model_property_cards/   # det_property_card.py, robust_property_card.py
│   │   ├── mesh/                   # pressure_block_80x80.txt, pressure_block_160x160.txt
│   │   └── results/                # det/ & robust/ (.h5 and .xmf ParaView outputs)
│   ├── clamped_beam/         # Example 2: Clamped Beam (Section 7.2 & Appendix D)
│   │   ├── main_scripts/           # run_det.py, run_robust.py
│   │   ├── model_property_cards/   # det_property_card.py, robust_property_card.py
│   │   ├── mesh/                   # clamped_beam_120x40.txt
│   │   └── results/                # det/ & robust/ (.h5 and .xmf ParaView outputs)
│   └── pinned_column/        # Example 3: Pinned Column (Section 7.3 & Appendix E)
│       ├── main_scripts/           # run_det.py, run_robust.py
│       ├── model_property_cards/   # det_property_card.py, robust_property_card.py
│       ├── mesh/                   # pinned_column_60x180_P1500.txt
│       └── results/                # det/ & robust/ (.h5 and .xmf ParaView outputs)
├── tests/
│   ├── test_constitutive.py       # Tensor derivatives (P, A4, A6, A8), Heaviside, Kronecker KL tests
│   ├── test_filters_symmetry.py   # Symmetry adjointness, density filter, FEAP parser, H5/XDMF I/O tests
│   └── test_uq_and_sensitivity.py # Adjoint vs. central FD (all 3 UQs) & perturbation UQ vs. Monte Carlo
├── docs/animations/               # Pre-generated GIF animations and summary figures
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## User Manual

### Running the Benchmark Examples (CLI)

Each example is organized into four clean subfolders under `examples/<example_name>/`:
- **`mesh/`** — FEAP-format `.txt` finite-element mesh files (coordinates, Q4 connectivity, supports, and loads).
- **`model_property_cards/`** — Dedicated parameter scripts (`det_property_card.py`, `robust_property_card.py`) centralizing all material, section, UQ, nonlinear solver, continuation, projection, symmetry, and MMA settings for convenient editing.
- **`main_scripts/`** — Lightweight execution drivers (`run_det.py`, `run_robust.py`) that read the property card, run the optimization, and export ParaView + GIF outputs.
- **`results/{det,robust}/`** — Output `.h5` (complete analysis archive) and `.xmf` (ParaView metadata) files.

You can run any example directly from the repository root (and optionally override `--mesh-file`, `--max-loop`, or `--save-interval`, or set `NUMBA_NUM_THREADS`):

```bash
# Example 1: Compression Block (deterministic & robust)
python examples/compression_block/main_scripts/run_det.py
python examples/compression_block/main_scripts/run_robust.py

# Example 2: Clamped Beam (deterministic & robust)
python examples/clamped_beam/main_scripts/run_det.py
python examples/clamped_beam/main_scripts/run_robust.py

# Example 3: Pinned Column (deterministic & robust)
python examples/pinned_column/main_scripts/run_det.py
python examples/pinned_column/main_scripts/run_robust.py

# Run all three examples sequentially
python examples/run_all.py
```

Each run writes:
- `examples/<example>/results/<det|robust>/<case_name>.h5` — complete analysis archive (mesh, config JSON, KL eigenmodes/eigenvalues, full iteration convergence history, and per-snapshot element/nodal fields).
- `examples/<example>/results/<det|robust>/<case_name>.xmf` — ParaView XDMF 2.0 temporal collection referencing `<case_name>.h5`.
- `docs/animations/<case_name>.gif` — animated topology evolution with live objective and volume-fraction curves (plus side-by-side comparison GIF once both modes exist).

---

### Python API Quick Start

You can define any custom 2D finite-strain deterministic or robust topology optimization problem directly in Python (or load an existing FEAP mesh via `parse_feap_mesh`):

```python
import numpy as np
from rto import (
    build_rect_mesh,
    ProblemConfig, MaterialConfig, SectionConfig,
    UQConfig, LoadUQConfig, MaterialUQConfig, GeometricUQConfig,
    NonlinearSolverConfig, OptimizationConfig,
    TopologyOptimizer, generate_optimization_gif,
)

# 1. Build a 2D Q4 finite-element mesh (e.g., 60 x 60 elements on a 300 x 300 mm block)
nelx, nely = 60, 60
bottom = np.arange(nelx + 1, dtype=np.int32)
top = nely * (nelx + 1) + np.arange(nelx + 1, dtype=np.int32)
fy = -12.88 / len(top)
loads = np.column_stack([top, np.zeros(len(top)), np.full(len(top), fy)])
mesh = build_rect_mesh(300.0, 300.0, nelx, nely, supp_x_nodes=bottom, supp_y_nodes=bottom, loads=loads)

# 2. Configure material, nonlinear solver, uncertainties, and optimization parameters
cfg = ProblemConfig(
    name="my_robust_block",
    material=MaterialConfig(E=0.85, nu=0.4, p_simp=4.0, p_simpL=7.0, interp_flag=True),
    section=SectionConfig(thickness=10.0, intp=2),
    uq=UQConfig(
        enabled=True,
        alpha=1.0,
        loading=LoadUQConfig(enabled=True, mu=(0.0, fy), std=(0.04 * abs(fy), 0.04 * abs(fy))),
        material=MaterialUQConfig(enabled=True, lc=(40.0, np.inf), field_mean=0.85, field_var=0.0625),
        geometric=GeometricUQConfig(enabled=True, lc=(60.0, np.inf), lb=0.3, ub=0.8),
    ),
    solver=NonlinearSolverConfig(scheme_type=2, ini_incr=0.25, tol_cr=1e-12),
    opt=OptimizationConfig(
        volfrac=0.50, filter_radius=9.0, symmetry_enabled=True, symmetry_type=21,
        max_loop=300, save_interval=5,
    ),
)

# 3. Run optimization and export HDF5 (.h5) + XDMF (.xmf) + GIF
result = TopologyOptimizer(mesh, cfg).run(output_prefix="results/my_robust_block")
generate_optimization_gif(result.h5_path, "docs/animations/my_robust_block.gif", title="My Robust Block")
```

---

### Visualization in ParaView

Every optimization writes paired `.h5` and `.xmf` files into `examples/<example>/results/<det|robust>/`. To inspect and animate the results in **ParaView**:

1. Launch **ParaView** ($\ge 5.10$) and open `examples/<example>/results/<det|robust>/<case_name>.xmf`.
2. When prompted for a reader, choose **XDMF Reader** (XDMF 2.0) and click **Apply**.
3. Select the field to color by in the toolbar:
   - **`density`** *(Cell Data)* — projected physical density $\bar{x} \in [0, 1]$
   - **`x_design`**, **`x_filtered`** *(Cell Data)* — raw MMA design variable and filtered density
   - **`strain_energy`** *(Cell Data)* — element-averaged finite-strain energy density
   - **`pk1_stress_norm`** *(Cell Data)* — Frobenius norm of the First Piola-Kirchhoff stress $\|\mathbf{P}\|_F$
   - **`sensitivity`** *(Cell Data)* — robust/deterministic objective sensitivity $\mathrm{d}\mathcal{F}_0/\mathrm{d}\mathbf{x}$
   - **`displacement`** *(Point Vector)* — 3-component nodal displacement $(u_x, u_y, 0)$
4. **Animate topology evolution**: Press **Play** in the VCR toolbar to scrub through all saved optimization iterations.
5. **Inspect finite-strain deformed shape**: Add the **Filters → Alphabetical → Warp By Vector** filter with `Vectors = displacement` and `Scale Factor = 1.0`.
6. **Extract crisp solid geometry**: Apply **Filters → Alphabetical → Threshold** on `density` with lower bound `0.5` and upper bound `1.0`.

#### HDF5 File Schema (`.h5`)

```text
<case_name>.h5
├── attrs: name, config_json, total_iterations, runtime_seconds
├── mesh/
│   ├── nodes              (nnodes, 3) float64
│   ├── connectivity       (nele, 4)   int32
│   ├── element_centers    (nele, 2)   float64
│   ├── loads              (nloads, 3) float64
│   └── supports_x, supports_y
├── uq/                    (when robust mode is enabled)
│   ├── mat_eigenvalues, mat_eigenmodes
│   └── geo_eigenvalues, geo_eigenmodes
├── history/
│   ├── iteration, objective, mean_compliance, std_compliance
│   └── volume_fraction, pE, pL, beta, c_updates, step_time
└── steps/
    └── step_00001/ ... step_00500/
        ├── density, x_design, x_filtered
        ├── strain_energy, pk1_stress_norm, sensitivity
        └── displacement   (nnodes, 3) float64
```

---

### Running the Verification Test Suite

The test suite verifies constitutive tensor derivatives ($\mathbf{P}, \mathbb{A}_4, \mathbb{A}_6, \mathbb{A}_8$), Kronecker KL expansion accuracy, symmetry operator adjointness, FEAP mesh parsing, end-to-end HDF5/XDMF export, analytical coupled adjoint sensitivities against central finite differences (with simultaneous load + material + geometric uncertainties and linear energy interpolation), and 2nd-order perturbation UQ against Monte Carlo simulation:

```bash
pytest -v tests/
```

---

## Citation

If you use this code or methodology in your research, please cite the published paper:

### BibTeX

```bibtex
@article{feng2025finite,
  author  = {Feng, Nan and Zhang, Guodong and Khandelwal, Kapil},
  title   = {Finite Strain Robust Topology Optimization Considering Multiple Uncertainties},
  journal = {International Journal for Numerical Methods in Engineering},
  year    = {2025},
  volume  = {126},
  pages   = {e70143},
  doi     = {10.1002/nme.70143}
}
```

### Plain Text

> Feng, N., Zhang, G., & Khandelwal, K. (2025). Finite strain robust topology optimization considering multiple uncertainties. *International Journal for Numerical Methods in Engineering*, 126, e70143. https://doi.org/10.1002/nme.70143

---

## License

This project is released under the [MIT License](LICENSE).
