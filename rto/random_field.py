"""Random field discretization via Karhunen-Loeve (KL) expansion and UQ data setup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from scipy.stats import norm, lognorm

from .config import MaterialConfig, UQConfig
from .mesh import FEMesh


@dataclass
class UQData:
    """Precomputed uncertainty quantification data at xi = 0."""

    m1: int  # Load random variables
    m2: int  # Material random variables
    m3: int  # Geometric random variables
    m: int   # Total random variables m1 + m2 + m3

    # Load UQ
    flg_loading: bool
    load_dofs: np.ndarray       # (nloads, 2) int32
    load_chol: np.ndarray       # (2, 2) float64 lower Cholesky factor L_c
    g_ext1: np.ndarray          # (ndof, m) float64

    # Material UQ
    flg_material: bool
    E0: np.ndarray              # (nele,) float64 evaluated at xi = 0
    mat_lam: np.ndarray         # (m2,) float64 KL eigenvalues
    mat_V: np.ndarray           # (nele, m2) float64 KL eigenvectors
    mat_sqrt_lam_V: np.ndarray  # (nele, m2) float64 V * sqrt(lam)
    mat_mu: float
    mat_sig: float
    mat_spectrum: float

    # Geometric UQ
    flg_geometric: bool
    eta0: np.ndarray            # (nele,) float64 evaluated at xi = 0
    geo_lam: np.ndarray         # (m3,) float64 KL eigenvalues
    geo_V: np.ndarray           # (nele, m3) float64 KL eigenvectors
    geo_sqrt_lam_V: np.ndarray  # (nele, m3) float64 V * sqrt(lam)
    geo_lb: float
    geo_ub: float
    geo_spectrum: float


def kl_expansion_gaussian_kernel(
    centroids: np.ndarray,
    lc: Tuple[float, float],
    nelx: int = 0,
    nely: int = 0,
    threshold: float = 0.90,
) -> Tuple[int, np.ndarray, np.ndarray, float]:
    """Compute truncated KL expansion for separable squared-exponential kernel:

        R(X_a, X_b) = exp(-(x_a - x_b)^2 / (2*lcx^2) - (y_a - y_b)^2 / (2*lcy^2))

    Uses exact Kronecker factorization R = R_y (x) R_x on structured tensor-product
    meshes (O(nelx^3 + nely^3) instead of O((nelx*nely)^3)), with exact eigendecomposition
    fallback for unstructured meshes.

    Returns:
        (m, lam[:m], V[:, :m], cumulative_spectrum_ratio)
    """
    nele = centroids.shape[0]
    lcx, lcy = float(lc[0]), float(lc[1])

    # Check if centroids form a structured (nely, nelx) tensor-product grid
    if nelx > 0 and nely > 0 and nelx * nely == nele:
        x_grid = centroids[:, 0].reshape(nely, nelx)
        y_grid = centroids[:, 1].reshape(nely, nelx)
        is_tensor = (
            np.allclose(x_grid, x_grid[0:1, :], rtol=1e-10, atol=1e-10)
            and np.allclose(y_grid, y_grid[:, 0:1], rtol=1e-10, atol=1e-10)
        )
        if is_tensor:
            xs = x_grid[0, :]
            ys = y_grid[:, 0]

            # 1D correlation matrix in X
            if np.isinf(lcx):
                lam_x = np.array([float(nelx)], dtype=np.float64)
                Vx = np.ones((nelx, 1), dtype=np.float64) / np.sqrt(nelx)
            else:
                dx = xs[:, None] - xs[None, :]
                Rx = np.exp(-0.5 * (dx / lcx) ** 2)
                w, v = eigh(Rx)
                idx = np.argsort(w)[::-1]
                lam_x = np.maximum(w[idx], 0.0)
                Vx = v[:, idx]

            # 1D correlation matrix in Y
            if np.isinf(lcy):
                lam_y = np.array([float(nely)], dtype=np.float64)
                Vy = np.ones((nely, 1), dtype=np.float64) / np.sqrt(nely)
            else:
                dy = ys[:, None] - ys[None, :]
                Ry = np.exp(-0.5 * (dy / lcy) ** 2)
                w, v = eigh(Ry)
                idx = np.argsort(w)[::-1]
                lam_y = np.maximum(w[idx], 0.0)
                Vy = v[:, idx]

            # Kronecker eigenvalues: outer product of lam_y and lam_x
            lam_outer = np.outer(lam_y, lam_x)  # (ny_k, nx_k)
            flat_lam = lam_outer.ravel()
            order = np.argsort(flat_lam)[::-1]
            sorted_lam = flat_lam[order]

            # Trace of R is nele (all diagonal entries are 1.0)
            cum_ratio = np.cumsum(sorted_lam) / float(nele)
            m = int(np.searchsorted(cum_ratio, threshold)) + 1
            m = min(m, len(sorted_lam))

            # Construct only the first m Kronecker eigenvectors:
            # Element index e = iy * nelx + ix -> V[iy*nelx + ix] = Vy[iy, a] * Vx[ix, b]
            nx_k = len(lam_x)
            V = np.empty((nele, m), dtype=np.float64)
            for k in range(m):
                idx_pair = int(order[k])
                iy_mode = idx_pair // nx_k
                ix_mode = idx_pair % nx_k
                V[:, k] = np.outer(Vy[:, iy_mode], Vx[:, ix_mode]).ravel()

            return m, sorted_lam[:m].copy(), V, float(cum_ratio[m - 1])

    # General unstructured mesh fallback
    dx = centroids[:, 0:1] - centroids[:, 0:1].T
    dy = centroids[:, 1:2] - centroids[:, 1:2].T
    arg = np.zeros((nele, nele), dtype=np.float64)
    if not np.isinf(lcx):
        arg += -0.5 * (dx / lcx) ** 2
    if not np.isinf(lcy):
        arg += -0.5 * (dy / lcy) ** 2
    R = np.exp(arg)

    if nele <= 2000:
        w, v = eigh(R)
        idx = np.argsort(w)[::-1]
        lam = np.maximum(w[idx], 0.0)
        V_all = v[:, idx]
        cum_ratio = np.cumsum(lam) / float(nele)
        m = int(np.searchsorted(cum_ratio, threshold)) + 1
        return m, lam[:m].copy(), V_all[:, :m].copy(), float(cum_ratio[m - 1])
    else:
        k_req = min(100, nele - 2)
        w, v = eigsh(R, k=k_req, which="LA")
        idx = np.argsort(w)[::-1]
        lam = np.maximum(w[idx], 0.0)
        V_all = v[:, idx]
        cum_ratio = np.cumsum(lam) / float(nele)
        m = int(np.searchsorted(cum_ratio, threshold)) + 1
        m = min(m, k_req)
        return m, lam[:m].copy(), V_all[:, :m].copy(), float(cum_ratio[m - 1])


def prepare_uq_data(mesh: FEMesh, mat_cfg: MaterialConfig, uq_cfg: UQConfig) -> UQData:
    """Initialize UQ data structures, KL expansions, and baseline fields at xi = 0."""
    nele = mesh.nele
    ndof = mesh.ndof

    flg_load = bool(uq_cfg.enabled and uq_cfg.loading.enabled)
    flg_mat = bool(uq_cfg.enabled and uq_cfg.material.enabled)
    flg_geo = bool(uq_cfg.enabled and uq_cfg.geometric.enabled)

    # 1. Load uncertainty
    if flg_load:
        m1 = 2
        mesh.set_uniform_nodal_load(uq_cfg.loading.mu[0], uq_cfg.loading.mu[1])
        load_dofs = mesh.get_loaded_node_dofs()
        load_chol = uq_cfg.loading.get_cholesky()
    else:
        m1 = 0
        load_dofs = np.zeros((0, 2), dtype=np.int32)
        load_chol = np.zeros((2, 2), dtype=np.float64)

    # 2. Material uncertainty
    if flg_mat:
        m2, mat_lam, mat_V, mat_spec = kl_expansion_gaussian_kernel(
            mesh.centroids,
            uq_cfg.material.lc,
            nelx=mesh.nelx,
            nely=mesh.nely,
            threshold=uq_cfg.material.kl_threshold,
        )
        mat_mu, mat_sig = uq_cfg.material.get_lognormal_params(mat_cfg.E)
        # At xi = 0, Z = 0 -> Phi(0) = 0.5 -> logninv(0.5, mu, sig) = exp(mu)
        E0 = np.full(nele, float(np.exp(mat_mu)), dtype=np.float64)
        mat_sqrt_lam_V = mat_V * np.sqrt(mat_lam)[None, :]
    else:
        m2 = 0
        mat_lam = np.zeros(0, dtype=np.float64)
        mat_V = np.zeros((nele, 0), dtype=np.float64)
        mat_sqrt_lam_V = np.zeros((nele, 0), dtype=np.float64)
        mat_mu = float(np.log(mat_cfg.E))
        mat_sig = 0.0
        mat_spec = 1.0
        E0 = np.full(nele, mat_cfg.E, dtype=np.float64)

    # 3. Geometric uncertainty
    if flg_geo:
        m3, geo_lam, geo_V, geo_spec = kl_expansion_gaussian_kernel(
            mesh.centroids,
            uq_cfg.geometric.lc,
            nelx=mesh.nelx,
            nely=mesh.nely,
            threshold=uq_cfg.geometric.kl_threshold,
        )
        lb = float(uq_cfg.geometric.lb)
        ub = float(uq_cfg.geometric.ub)
        # At xi = 0, Z = 0 -> eta0 = lb + 0.5*(ub - lb)
        eta0 = np.full(nele, 0.5 * (lb + ub), dtype=np.float64)
        geo_sqrt_lam_V = geo_V * np.sqrt(geo_lam)[None, :]
    else:
        m3 = 0
        geo_lam = np.zeros(0, dtype=np.float64)
        geo_V = np.zeros((nele, 0), dtype=np.float64)
        geo_sqrt_lam_V = np.zeros((nele, 0), dtype=np.float64)
        lb = 0.5
        ub = 0.5
        geo_spec = 1.0
        eta0 = np.full(nele, 0.5, dtype=np.float64)

    m = m1 + m2 + m3

    # Assemble g_ext1 (ndof, m)
    g_ext1 = np.zeros((ndof, m), dtype=np.float64)
    if flg_load and len(load_dofs) > 0:
        # Each loaded node gets the same random load L_c * xi_1
        # P_node = [L00*xi1 + L01*xi2, L10*xi1 + L11*xi2]
        g_ext1[load_dofs[:, 0], 0] += load_chol[0, 0]
        g_ext1[load_dofs[:, 0], 1] += load_chol[0, 1]
        g_ext1[load_dofs[:, 1], 0] += load_chol[1, 0]
        g_ext1[load_dofs[:, 1], 1] += load_chol[1, 1]

    return UQData(
        m1=m1,
        m2=m2,
        m3=m3,
        m=m,
        flg_loading=flg_load,
        load_dofs=load_dofs,
        load_chol=load_chol,
        g_ext1=g_ext1,
        flg_material=flg_mat,
        E0=E0,
        mat_lam=mat_lam,
        mat_V=mat_V,
        mat_sqrt_lam_V=mat_sqrt_lam_V,
        mat_mu=mat_mu,
        mat_sig=mat_sig,
        mat_spectrum=mat_spec,
        flg_geometric=flg_geo,
        eta0=eta0,
        geo_lam=geo_lam,
        geo_V=geo_V,
        geo_sqrt_lam_V=geo_sqrt_lam_V,
        geo_lb=lb,
        geo_ub=ub,
        geo_spectrum=geo_spec,
    )


def sample_random_fields(
    uq_data: UQData,
    xi: np.ndarray,
    default_E: float,
    default_eta: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (load_delta, E0_sample, eta_sample) for a given standard normal vector xi."""
    nele = len(uq_data.E0)
    xi = np.asarray(xi, dtype=np.float64)

    if uq_data.flg_loading:
        load_delta = uq_data.load_chol @ xi[: uq_data.m1]
    else:
        load_delta = np.zeros(2, dtype=np.float64)

    if uq_data.flg_material:
        xi2 = xi[uq_data.m1 : uq_data.m1 + uq_data.m2]
        z2 = uq_data.mat_sqrt_lam_V @ xi2
        E0_sample = np.exp(uq_data.mat_mu + uq_data.mat_sig * z2)
    else:
        E0_sample = np.full(nele, default_E, dtype=np.float64)

    if uq_data.flg_geometric:
        xi3 = xi[uq_data.m1 + uq_data.m2 : uq_data.m]
        z3 = uq_data.geo_sqrt_lam_V @ xi3
        eta_sample = uq_data.geo_lb + (uq_data.geo_ub - uq_data.geo_lb) * norm.cdf(z3)
    else:
        eta_sample = np.full(nele, default_eta, dtype=np.float64)

    return load_delta, E0_sample, eta_sample
