"""Tests for density filter, symmetry operator, FEAP parser, MMA, and HDF5/XDMF export."""

from pathlib import Path
import xml.etree.ElementTree as ET
import h5py
import numpy as np
import pytest

from rto.config import (
    ProblemConfig,
    OptimizationConfig,
    MaterialConfig,
    NonlinearSolverConfig,
    UQConfig,
    LoadUQConfig,
    MaterialUQConfig,
)
from rto.filters import SymmetryOperator, build_density_filter
from rto.mesh import build_rect_mesh, parse_feap_mesh
from rto.mma import mmasub
from rto.optimizer import TopologyOptimizer


@pytest.mark.parametrize("symm_type", [21, 22, 41, 23, 24])
def test_symmetry_operator_adjointness(symm_type):
    nelx, nely = 8, 8
    sym = SymmetryOperator.create(nelx, nely, symm_type)
    rng = np.random.default_rng(0)
    dx_red = rng.standard_normal(sym.n_reduced)
    grad_full = rng.standard_normal(nelx * nely)

    dx_full = sym.backward_vars(dx_red)
    grad_red = sym.forward_grads(grad_full)
    # Chain rule identity: <grad_full, B(dx_red)> == <forward_grads(grad_full), dx_red>
    assert np.isclose(np.dot(grad_full, dx_full), np.dot(grad_red, dx_red), rtol=1e-12)
    # Round-trip on symmetric vector
    assert np.allclose(sym.forward_vars(dx_full), dx_red, rtol=1e-12)


def test_density_filter_properties():
    mesh = build_rect_mesh(100.0, 50.0, 10, 5)
    H = build_density_filter(mesh.centroids, radius=15.0)
    row_sums = np.asarray(H.sum(axis=1)).ravel()
    assert np.allclose(row_sums, 1.0, rtol=1e-12)
    assert np.all(H.data >= 0.0)


def test_feap_parser_on_repo_meshes():
    repo_root = Path(__file__).resolve().parents[1]
    expected = [
        (repo_root / "examples/compression_block/mesh/pressure_block_80x80.txt", 80, 80, 81),
        (repo_root / "examples/compression_block/mesh/pressure_block_160x160.txt", 160, 160, 161),
        (repo_root / "examples/clamped_beam/mesh/clamped_beam_120x40.txt", 120, 40, 5),
        (repo_root / "examples/pinned_column/mesh/pinned_column_60x180_P1500.txt", 60, 180, 3),
    ]
    for mesh_file, nx, ny, nloads in expected:
        assert mesh_file.exists(), f"Missing mesh file: {mesh_file}"
        mesh = parse_feap_mesh(mesh_file)
        assert mesh.nelx == nx and mesh.nely == ny
        assert mesh.nele == nx * ny and mesh.nnodes == (nx + 1) * (ny + 1)
        assert mesh.is_uniform
        assert len(mesh.nodal_loads) == nloads


def test_end_to_end_mini_optimization_and_h5_xdmf(tmp_path):
    """Run 3 iterations of a mini compression block and verify valid .h5 and .xmf files."""
    nelx, nely = 10, 10
    Lx, Ly = 30.0, 30.0
    bottom_nodes = np.arange(nelx + 1, dtype=np.int32)
    top_nodes = nely * (nelx + 1) + np.arange(nelx + 1, dtype=np.int32)
    loads = np.column_stack([top_nodes, np.zeros(len(top_nodes)), np.full(len(top_nodes), -0.08)])
    mesh = build_rect_mesh(Lx, Ly, nelx, nely, bottom_nodes, bottom_nodes, loads)

    cfg = ProblemConfig(
        name="mini_test",
        material=MaterialConfig(E=0.85, nu=0.4, p_simp=3.0, p_simpL=6.0),
        solver=NonlinearSolverConfig(ini_incr=0.5, max_incr=0.5),
        opt=OptimizationConfig(
            volfrac=0.5, filter_radius=4.5, max_loop=3, save_interval=1,
            symmetry_enabled=True, symmetry_type=21,
        ),
    )
    opt = TopologyOptimizer(mesh, cfg)
    out_prefix = tmp_path / "mini_block"
    res = opt.run(output_prefix=out_prefix, print_every=1)

    assert res.h5_path.exists() and res.xmf_path.exists()
    assert res.log_path is not None and res.log_path.exists()
    # Validate XML structure of XDMF
    tree = ET.parse(res.xmf_path)
    root = tree.getroot()
    assert root.tag == "Xdmf"
    grids = root.findall(".//Grid[@GridType='Uniform']")
    assert len(grids) == 3

    # Validate HDF5 contents
    with h5py.File(res.h5_path, "r") as f:
        assert f["mesh/nodes"].shape == (mesh.nnodes, 3)
        assert f["mesh/connectivity"].shape == (mesh.nele, 4)
        assert len(f["history/objective"]) == 3
        assert f["steps/iter_0003/density"].shape == (mesh.nele,)
        assert f["steps/iter_0003/displacement"].shape == (mesh.nnodes, 3)

    # Validate live convergence log contents
    log_text = res.log_path.read_text(encoding="utf-8")
    assert "FINITE-STRAIN ROBUST TOPOLOGY OPTIMIZATION (RTO) — RUN LOG" in log_text
    assert "OPTIMIZATION ITERATION    1 /    3" in log_text
    assert "OPTIMIZATION ITERATION    3 /    3" in log_text
    assert "Energy Norm |du.R|" in log_text
    assert "Force Norm ||R||_2" in log_text
    assert "CONVERGED" in log_text
    assert "Step #" in log_text and "Load Ratio" in log_text
    assert "OPT | It.:    3 |" in log_text
    assert "f1(Vol).:" in log_text and "tolx_inf.:" in log_text and "tolx_2.:" in log_text
    assert "OPTIMIZATION COMPLETED" in log_text


def test_robust_convergence_log_output(tmp_path):
    """Verify robust optimization writes live FEM quadratic convergence & UQ stats to .log."""
    nelx, nely = 8, 8
    Lx, Ly = 30.0, 30.0
    bottom_nodes = np.arange(nelx + 1, dtype=np.int32)
    top_nodes = nely * (nelx + 1) + np.arange(nelx + 1, dtype=np.int32)
    fy = -0.10
    loads = np.column_stack([top_nodes, np.zeros(len(top_nodes)), np.full(len(top_nodes), fy)])
    mesh = build_rect_mesh(Lx, Ly, nelx, nely, bottom_nodes, bottom_nodes, loads)

    cfg = ProblemConfig(
        name="mini_robust_log",
        material=MaterialConfig(E=0.85, nu=0.4, p_simp=3.0, p_simpL=6.0),
        uq=UQConfig(
            enabled=True,
            alpha=1.0,
            loading=LoadUQConfig(enabled=True, mu=(0.0, fy), std=(0.005, 0.005)),
            material=MaterialUQConfig(enabled=True, lc=(15.0, np.inf), field_mean=0.85, field_var=0.04),
        ),
        solver=NonlinearSolverConfig(ini_incr=0.5, max_incr=0.5),
        opt=OptimizationConfig(
            volfrac=0.5, filter_radius=4.5, max_loop=2, save_interval=1,
            symmetry_enabled=True, symmetry_type=21,
        ),
    )
    out_prefix = tmp_path / "mini_robust"
    res = TopologyOptimizer(mesh, cfg).run(output_prefix=out_prefix, print_every=1)

    assert res.log_path == out_prefix.with_suffix(".log")
    assert res.log_path.exists()
    text = res.log_path.read_text(encoding="utf-8")
    assert "Mode            : ROBUST" in text
    assert "[Uncertainty Quantification (2nd-Order Perturbation)]" in text
    assert "E[f0]:" in text and "Std[f0]:" in text
    assert "FEM Converged:" in text
    assert "OPTIMIZATION COMPLETED" in text


def test_projection_after_continuation_schedule_and_geo_override(tmp_path):
    """Verify delayed Heaviside projection activates after continuation unless geo UQ is active."""
    from rto.config import (
        GeometricUQConfig,
        MaterialConfig,
        NonlinearSolverConfig,
        OptimizationConfig,
        ProblemConfig,
        SectionConfig,
        UQConfig,
    )
    from rto.optimizer import TopologyOptimizer, _build_projection_schedule

    mat = MaterialConfig(p_simp=3.0, p_simpL=6.0)
    opt = OptimizationConfig(
        continuation_enabled=True,
        pE_ini=1.0, del_pE=1.0, pL_ini=4.0, del_pL=1.0, lp_conti=2,
        projection_enabled=True,
        projection_after_continuation=True,
        eta=0.5, beta_ini=1.0, del_beta=0.5, lp_proj=2, beta_final=2.0,
    )
    # Continuation levels: (1, 2, 3) x lp=2 -> 6 iterations; projection starts at iter 7 (idx 6)
    act, beta, start_it, ov = _build_projection_schedule(opt, mat, geo_uq_active=False, max_loop=12)
    assert not ov
    assert start_it == 7
    assert np.all(~act[:6]) and np.all(beta[:6] == 0.0)
    assert np.all(act[6:])
    assert np.allclose(beta[6:], [1.0, 1.0, 1.5, 1.5, 2.0, 2.0])

    # When geometric uncertainty is active, cutoff eta must be active from iteration 1
    act_g, beta_g, start_g, ov_g = _build_projection_schedule(opt, mat, geo_uq_active=True, max_loop=12)
    assert ov_g
    assert start_g == 1
    assert np.all(act_g)
    assert np.allclose(beta_g[:6], [1.0, 1.0, 1.5, 1.5, 2.0, 2.0])

    # End-to-end mini deterministic run verifying beta transitions 0 -> beta_ini after continuation
    nelx, nely = 4, 2
    bottom_nodes = np.arange(nelx + 1, dtype=np.int32)
    top_nodes = nely * (nelx + 1) + np.arange(nelx + 1, dtype=np.int32)
    loads = np.column_stack([top_nodes, np.zeros(len(top_nodes)), np.full(len(top_nodes), -0.05)])
    mesh = build_rect_mesh(4.0, 2.0, nelx, nely, bottom_nodes, bottom_nodes, loads)
    cfg = ProblemConfig(
        name="mini_delayed_proj",
        material=MaterialConfig(E=10.0, nu=0.3, p_simp=2.0, p_simpL=5.0, interp_flag=True),
        section=SectionConfig(thickness=1.0, intp=2),
        uq=UQConfig(enabled=False, geometric=GeometricUQConfig(enabled=False)),
        solver=NonlinearSolverConfig(scheme_type=2, ini_incr=0.5, max_incr=0.5),
        opt=OptimizationConfig(
            volfrac=0.5, filter_radius=1.5, max_loop=6, mma_move=0.2,
            continuation_enabled=True, pE_ini=1.0, del_pE=1.0, pL_ini=4.0, del_pL=1.0, lp_conti=2,
            projection_enabled=True, projection_after_continuation=True,
            eta=0.5, beta_ini=1.0, del_beta=0.5, lp_proj=2, beta_final=2.0,
            symmetry_enabled=False,
        ),
    )
    res = TopologyOptimizer(mesh, cfg).run(output_prefix=tmp_path / "dp", print_every=0)
    assert np.allclose(res.history["beta"], [0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    assert "after_conti=True (effective=True)" in res.log_path.read_text(encoding="utf-8")
