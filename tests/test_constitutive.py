"""Unit tests for Neo-Hookean constitutive tensors (P, A4, A6, A8), Heaviside, and KL expansion."""

import numpy as np
import pytest
from scipy.linalg import eigh

from rto.kernels import (
    heaviside_gamma_derivs,
    neo_hookean_P_A4,
    neo_hookean_A6,
    neo_hookean_A8,
)
from rto.random_field import kl_expansion_gaussian_kernel


def test_heaviside_derivatives():
    c, beta = 0.12, 120.0
    h = 1e-6
    for x in [0.05, 0.12, 0.14, 0.5]:
        g, dg, d2g, d3g = heaviside_gamma_derivs(x, c, beta)
        gp, dgp, d2gp, _ = heaviside_gamma_derivs(x + h, c, beta)
        gm, dgm, d2gm, _ = heaviside_gamma_derivs(x - h, c, beta)
        assert np.isclose(dg, (gp - gm) / (2 * h), rtol=1e-6, atol=1e-10)
        assert np.isclose(d2g, (dgp - dgm) / (2 * h), rtol=1e-6, atol=1e-10)
        assert np.isclose(d3g, (d2gp - d2gm) / (2 * h), rtol=1e-5, atol=1e-9)


def test_neo_hookean_P_A4_A6_A8_finite_diff():
    # Arbitrary large finite deformation gradient (non-symmetric, sheared & compressed)
    F = np.array([1.15, 0.22, -0.18, 0.87], dtype=np.float64)
    E, nu = 3.5, 0.4
    P, A4, psi = neo_hookean_P_A4(F[0], F[1], F[2], F[3], E, nu)
    A6 = neo_hookean_A6(F[0], F[1], F[2], F[3], E, nu)
    A8 = neo_hookean_A8(F[0], F[1], F[2], F[3], E, nu)

    h = 1e-6
    P_fd = np.zeros(4)
    A4_fd = np.zeros((4, 4))
    A6_fd = np.zeros((4, 4, 4))
    A8_fd = np.zeros((4, 4, 4, 4))

    for d in range(4):
        Fp = F.copy(); Fp[d] += h
        Fm = F.copy(); Fm[d] -= h
        Pp, A4p, psip = neo_hookean_P_A4(Fp[0], Fp[1], Fp[2], Fp[3], E, nu)
        Pm, A4m, psim = neo_hookean_P_A4(Fm[0], Fm[1], Fm[2], Fm[3], E, nu)
        A6p = neo_hookean_A6(Fp[0], Fp[1], Fp[2], Fp[3], E, nu)
        A6m = neo_hookean_A6(Fm[0], Fm[1], Fm[2], Fm[3], E, nu)

        P_fd[d] = (psip - psim) / (2 * h)
        A4_fd[:, d] = (Pp - Pm) / (2 * h)
        A6_fd[:, :, d] = (A4p - A4m) / (2 * h)
        A8_fd[:, :, :, d] = (A6p - A6m) / (2 * h)

    assert np.allclose(P, P_fd, rtol=1e-7, atol=1e-9), f"P mismatch: max err {np.max(np.abs(P - P_fd))}"
    assert np.allclose(A4, A4_fd, rtol=1e-7, atol=1e-9), f"A4 mismatch: max err {np.max(np.abs(A4 - A4_fd))}"
    assert np.allclose(A6, A6_fd, rtol=1e-6, atol=1e-8), f"A6 mismatch: max err {np.max(np.abs(A6 - A6_fd))}"
    assert np.allclose(A8, A8_fd, rtol=1e-5, atol=1e-7), f"A8 mismatch: max err {np.max(np.abs(A8 - A8_fd))}"


@pytest.mark.parametrize("lc", [(40.0, 60.0), (30.0, np.inf), (np.inf, 50.0)])
def test_kronecker_kl_matches_dense_eig(lc):
    nelx, nely = 12, 8
    xs = np.linspace(5.0, 115.0, nelx)
    ys = np.linspace(5.0, 75.0, nely)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    centroids = np.column_stack([xx.ravel(), yy.ravel()])

    m_k, lam_k, V_k, spec_k = kl_expansion_gaussian_kernel(
        centroids, lc, nelx=nelx, nely=nely, threshold=0.90
    )
    m_d, lam_d, V_d, spec_d = kl_expansion_gaussian_kernel(
        centroids, lc, nelx=0, nely=0, threshold=0.90
    )

    assert m_k == m_d
    assert np.allclose(lam_k, lam_d, rtol=1e-11, atol=1e-12)
    assert np.isclose(spec_k, spec_d, rtol=1e-11)
    # Reconstructed covariance V diag(lam) V^T must match identically (sign-invariant)
    R_k = (V_k * lam_k[None, :]) @ V_k.T
    R_d = (V_d * lam_d[None, :]) @ V_d.T
    assert np.allclose(R_k, R_d, rtol=1e-11, atol=1e-12)
