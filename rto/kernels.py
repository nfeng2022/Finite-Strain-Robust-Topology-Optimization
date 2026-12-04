"""Numba-accelerated finite element, hyperelasticity, UQ, and adjoint sensitivity kernels.

All 2D tensors use the column-major 4-component convention matching MATLAB Bm/P/A:
    idx 0 -> (0, 0) [11]
    idx 1 -> (1, 0) [21]
    idx 2 -> (0, 1) [12]
    idx 3 -> (1, 1) [22]

Module Organization:
    1. Scalar helpers          : Overflow-safe energy-interpolation Heaviside & SIMP power derivatives
    2. Hyperelasticity         : Plane-strain Neo-Hookean P, A4 (dP/dF), A6 (d^2P/dF^2), A8 (d^3P/dF^3)
    3. Nonlinear FEA assembly  : Parallel element loop for F_int, K_T, Gauss states, and distortion check
    4. Deterministic adjoint   : Direct element-wise dR/dxPhys^T @ lambda contraction
    5. Stochastic scalar chain : 1st/2nd-order xi-derivatives and mixed (xi, xPhys) derivatives
    6. Forward UQ assembly     : 1st-order (g_int1) and 2nd-order (g_int2) perturbation RHS kernels
    7. Robust adjoint assembly : Contractions of R_kl^[2] with mu_kl and R_k^[1] with lambda_k
    8. Global scatter helpers  : Element-to-global DOF vector/matrix assembly
"""

from __future__ import annotations

import math
import numpy as np
from numba import njit, prange


# =============================================================================
# === 1. SCALAR HELPER FUNCTIONS (OVERFLOW-SAFE HEAVISIDE & SIMP POWERS) ===
# =============================================================================

@njit(cache=True)
def heaviside_gamma_derivs(x: float, c: float, beta: float):
    """Return ``(gamma, dgamma/dx, d2gamma/dx2, d3gamma/dx3)`` without floating-point overflow.

    Evaluates the logistic energy-interpolation weight ``gamma(x) = 1 / (1 + exp(-beta*(x - c)))``
    and its first three derivatives with respect to physical density ``x``.
    """
    # --- Evaluate sigmoid stably using sign-split exponential ---
    z = beta * (x - c)
    if z >= 0.0:
        ez = math.exp(-z)
        s = 1.0 / (1.0 + ez)
    else:
        ez = math.exp(z)
        s = ez / (1.0 + ez)

    # --- Analytical 1st, 2nd, and 3rd derivatives via polynomial identities in s ---
    om = 1.0 - s
    s1 = beta * s * om
    s2 = beta * beta * s * om * (1.0 - 2.0 * s)
    s3 = beta * beta * beta * s * om * (1.0 - 6.0 * s + 6.0 * s * s)
    return s, s1, s2, s3


@njit(cache=True)
def pow_d0(x: float, p: float) -> float:
    """Singularity-safe 0th derivative x^p (returns 1 for p=0, 0 for x<=0)."""
    if p == 0.0:
        return 1.0
    if x <= 0.0:
        return 0.0
    return x ** p


@njit(cache=True)
def pow_d1(x: float, p: float) -> float:
    """Singularity-safe 1st derivative d(x^p)/dx = p * x^(p-1)."""
    if p == 0.0:
        return 0.0
    if p == 1.0:
        return 1.0
    if x <= 0.0:
        return 0.0
    return p * (x ** (p - 1.0))


@njit(cache=True)
def pow_d2(x: float, p: float) -> float:
    """Singularity-safe 2nd derivative d^2(x^p)/dx^2 = p*(p-1)*x^(p-2)."""
    if p == 0.0 or p == 1.0:
        return 0.0
    if p == 2.0:
        return 2.0
    if x <= 0.0:
        return 0.0
    return p * (p - 1.0) * (x ** (p - 2.0))


@njit(cache=True)
def pow_d3(x: float, p: float) -> float:
    """Singularity-safe 3rd derivative d^3(x^p)/dx^3 = p*(p-1)*(p-2)*x^(p-3)."""
    if p == 0.0 or p == 1.0 or p == 2.0:
        return 0.0
    if p == 3.0:
        return 6.0
    if x <= 0.0:
        return 0.0
    return p * (p - 1.0) * (p - 2.0) * (x ** (p - 3.0))


# =============================================================================
# === 2. REGULARIZED NEO-HOOKEAN CONSTITUTIVE DERIVATIVES (APPENDIX B) ===
# =============================================================================

@njit(cache=True)
def neo_hookean_P_A4(F00: float, F10: float, F01: float, F11: float, E: float, nu: float):
    """Compute 1st PK stress P (4,), 4th-order tangent A4 (4,4), and stored energy psi.

    Plane strain regularized Neo-Hookean model (Paper Eq. 11 & Appendix B):
        psi(C) = 0.5 * kappa * (J - 1)^2 + 0.5 * mu * (J^(-2/3) * tr(C) - 3)
    with F33 = 1, tr(C) = F00^2 + F10^2 + F01^2 + F11^2 + 1.
    """
    # --- Step 1: Lame/bulk moduli and deformation gradient invariants (J, F^{-1}, I_1) ---
    mu = E / (2.0 * (1.0 + nu))
    kb = E / (3.0 * (1.0 - 2.0 * nu))

    J = F00 * F11 - F01 * F10
    invJ = 1.0 / J
    # F_inv in 2x2
    Fi00 = F11 * invJ
    Fi01 = -F01 * invJ
    Fi10 = -F10 * invJ
    Fi11 = F00 * invJ

    # F_inv^T in col-major 4-vec: [Fi00, Fi01, Fi10, Fi11]
    Fit0 = Fi00
    Fit1 = Fi01
    Fit2 = Fi10
    Fit3 = Fi11

    I1 = F00 * F00 + F10 * F10 + F01 * F01 + F11 * F11 + 1.0
    Jm23 = J ** (-2.0 / 3.0)
    c0 = mu * Jm23

    # --- Step 2: Stored strain energy density psi and 1st Piola-Kirchhoff stress P ---
    psi = 0.5 * kb * (J - 1.0) * (J - 1.0) + 0.5 * (c0 * I1 - 3.0 * mu)

    # First PK stress P = (kb*J*(J-1) - c0*I1/3) * F^{-T} + c0 * F
    p_coef = kb * J * (J - 1.0) - (1.0 / 3.0) * c0 * I1
    P = np.empty(4, dtype=np.float64)
    P[0] = p_coef * Fit0 + c0 * F00
    P[1] = p_coef * Fit1 + c0 * F10
    P[2] = p_coef * Fit2 + c0 * F01
    P[3] = p_coef * Fit3 + c0 * F11

    # --- Step 3: First elasticity tensor A4 = dP/dF (Paper Eq. B2) ---
    # A4_{ijkl} = alpha1 * (-Fi_{jk} * Fi_{li}) + alpha2 * Fit_{ij} * Fit_{kl}
    #           + alpha3 * (Fit_{ij} * F_{kl} + F_{ij} * Fit_{kl}) + c0 * d_{ik} * d_{jl}
    alpha1 = kb * (J * J - J) - (1.0 / 3.0) * c0 * I1
    alpha2 = kb * (2.0 * J * J - J) + (2.0 / 9.0) * c0 * I1
    alpha3 = -(2.0 / 3.0) * c0

    Fv = np.empty(4, dtype=np.float64)
    Fv[0] = F00
    Fv[1] = F10
    Fv[2] = F01
    Fv[3] = F11

    Fitv = np.empty(4, dtype=np.float64)
    Fitv[0] = Fit0
    Fitv[1] = Fit1
    Fitv[2] = Fit2
    Fitv[3] = Fit3

    # Map index a in {0,1,2,3} -> (i, j) = (0,0), (1,0), (0,1), (1,1)
    Fi = np.empty((2, 2), dtype=np.float64)
    Fi[0, 0] = Fi00
    Fi[0, 1] = Fi01
    Fi[1, 0] = Fi10
    Fi[1, 1] = Fi11

    ii = (0, 1, 0, 1)
    jj = (0, 0, 1, 1)

    A4 = np.empty((4, 4), dtype=np.float64)
    for a in range(4):
        i = ii[a]
        j = jj[a]
        for b in range(4):
            k = ii[b]
            l = jj[b]
            val = (
                -alpha1 * Fi[j, k] * Fi[l, i]
                + alpha2 * Fitv[a] * Fitv[b]
                + alpha3 * (Fitv[a] * Fv[b] + Fv[a] * Fitv[b])
            )
            if a == b:
                val += c0
            A4[a, b] = val

    return P, A4, psi


@njit(cache=True)
def neo_hookean_A6(F00: float, F10: float, F01: float, F11: float, E: float, nu: float):
    """Compute 6th-order hyperelasticity tensor A6 = d^2 P / (dF dF) in shape (4, 4, 4) (Paper Eq. B3).

    Required by 2nd-order forward UQ perturbation (``assemble_uq2_kernel``) and
    1st/2nd-order robust adjoint sensitivity kernels.
    """
    # --- Step 1: Elastic moduli, invariants, and scalar coefficients a1..a5 ---
    mu = E / (2.0 * (1.0 + nu))
    kb = E / (3.0 * (1.0 - 2.0 * nu))

    J = F00 * F11 - F01 * F10
    invJ = 1.0 / J
    I1 = F00 * F00 + F10 * F10 + F01 * F01 + F11 * F11 + 1.0
    Jm23 = J ** (-2.0 / 3.0)
    c0 = mu * Jm23

    a1 = kb * (J * J - J) - (1.0 / 3.0) * c0 * I1
    a2 = kb * (2.0 * J * J - J) + (2.0 / 9.0) * c0 * I1
    a3 = kb * (4.0 * J * J - J) - (4.0 / 27.0) * c0 * I1
    a4 = -(2.0 / 3.0) * c0
    a5 = (4.0 / 9.0) * c0

    # --- Step 2: Populate 2x2 matrices F, F^{-1}, and F^{-T} ---
    F = np.empty((2, 2), dtype=np.float64)
    F[0, 0] = F00
    F[1, 0] = F10
    F[0, 1] = F01
    F[1, 1] = F11

    Fi = np.empty((2, 2), dtype=np.float64)
    Fi[0, 0] = F11 * invJ
    Fi[0, 1] = -F01 * invJ
    Fi[1, 0] = -F10 * invJ
    Fi[1, 1] = F00 * invJ

    Fit = np.empty((2, 2), dtype=np.float64)
    Fit[0, 0] = Fi[0, 0]
    Fit[0, 1] = Fi[1, 0]
    Fit[1, 0] = Fi[0, 1]
    Fit[1, 1] = Fi[1, 1]

    # --- Step 3: Evaluate all 4x4x4 components of A6_{ijklmn} (Paper Eq. B3) ---
    ii = (0, 1, 0, 1)
    jj = (0, 0, 1, 1)

    A6 = np.empty((4, 4, 4), dtype=np.float64)
    for a in range(4):
        i = ii[a]
        j = jj[a]
        Fij = F[i, j]
        Fitij = Fit[i, j]
        Fiji = Fi[j, i]
        for b in range(4):
            k = ii[b]
            l = jj[b]
            Fkl = F[k, l]
            Fitkl = Fit[k, l]
            Fijk = Fi[j, k]
            Fili = Fi[l, i]
            Filk = Fi[l, k]
            Fitil = Fit[i, l]
            d_ik_jl = 1.0 if (i == k and j == l) else 0.0
            for c in range(4):
                m = ii[c]
                n = jj[c]
                Fmn = F[m, n]
                Fitmn = Fit[m, n]
                Film = Fi[l, m]
                Fini = Fi[n, i]
                Fijm = Fi[j, m]
                Fink = Fi[n, k]
                d_im_jn = 1.0 if (i == m and j == n) else 0.0
                d_km_ln = 1.0 if (k == m and l == n) else 0.0

                A6[a, b, c] = (
                    a1 * (Fijk * Film * Fini + Fili * Fijm * Fink)
                    + a2 * (
                        -Fitil * Fijk * Fitmn
                        - Filk * Fijm * Fini
                        - Fiji * Film * Fink
                    )
                    + a3 * Fitij * Fitkl * Fitmn
                    + a4 * (
                        d_im_jn * Filk - Fij * Film * Fink
                        + d_ik_jl * Fitmn
                        - Fitil * Fijk * Fmn
                        + d_km_ln * Fiji - Fkl * Fini * Fijm
                    )
                    + a5 * (
                        Fij * Fitkl * Fitmn
                        + Fitij * Fitkl * Fmn
                        + Fitij * Fkl * Fitmn
                    )
                )
    return A6


@njit(cache=True)
def neo_hookean_A8(F00: float, F10: float, F01: float, F11: float, E: float, nu: float):
    """Compute 8th-order hyperelasticity tensor A8 = d^3 P / (dF dF dF) in shape (4, 4, 4, 4) (Paper Eq. B4).

    Required exclusively by the 2nd-order robust adjoint sensitivity kernel
    (``assemble_adjoint_uq1_kernel``) when differentiating the 2nd-order residual R_kl^[2].
    """
    # --- Step 1: Elastic moduli, invariants, and scalar coefficients b1..b7 ---
    mu = E / (2.0 * (1.0 + nu))
    kb = E / (3.0 * (1.0 - 2.0 * nu))

    J = F00 * F11 - F01 * F10
    invJ = 1.0 / J
    I1 = F00 * F00 + F10 * F10 + F01 * F01 + F11 * F11 + 1.0
    Jm23 = J ** (-2.0 / 3.0)
    c0 = mu * Jm23

    b1 = kb * (J * J - J) - (1.0 / 3.0) * c0 * I1
    b2 = kb * (2.0 * J * J - J) + (2.0 / 9.0) * c0 * I1
    b3 = kb * (4.0 * J * J - J) - (4.0 / 27.0) * c0 * I1
    b4 = -(2.0 / 3.0) * c0
    b5 = (4.0 / 9.0) * c0
    b6 = -(8.0 / 27.0) * c0
    b7 = kb * (8.0 * J * J - J) + (8.0 / 81.0) * c0 * I1

    # --- Step 2: Populate 2x2 matrices F, F^{-1}, and F^{-T} ---
    F = np.empty((2, 2), dtype=np.float64)
    F[0, 0] = F00
    F[1, 0] = F10
    F[0, 1] = F01
    F[1, 1] = F11

    Fi = np.empty((2, 2), dtype=np.float64)
    Fi[0, 0] = F11 * invJ
    Fi[0, 1] = -F01 * invJ
    Fi[1, 0] = -F10 * invJ
    Fi[1, 1] = F00 * invJ

    Fit = np.empty((2, 2), dtype=np.float64)
    Fit[0, 0] = Fi[0, 0]
    Fit[0, 1] = Fi[1, 0]
    Fit[1, 0] = Fi[0, 1]
    Fit[1, 1] = Fi[1, 1]

    # --- Step 3: Evaluate all 4x4x4x4 tensor components of A8_{ijklmnpq} (Paper Eq. B4) ---
    ii = (0, 1, 0, 1)
    jj = (0, 0, 1, 1)

    A8 = np.empty((4, 4, 4, 4), dtype=np.float64)
    for a in range(4):
        i = ii[a]
        j = jj[a]
        for b in range(4):
            k = ii[b]
            l = jj[b]
            d_ik_jl = 1.0 if (i == k and j == l) else 0.0
            for c in range(4):
                m = ii[c]
                n = jj[c]
                d_im_jn = 1.0 if (i == m and j == n) else 0.0
                d_km_ln = 1.0 if (k == m and l == n) else 0.0
                for d in range(4):
                    p = ii[d]
                    q = jj[d]
                    d_ip_jq = 1.0 if (i == p and j == q) else 0.0
                    d_mp_nq = 1.0 if (m == p and n == q) else 0.0
                    d_kp_lq = 1.0 if (k == p and l == q) else 0.0

                    t_b1 = (
                        -Fi[j, p] * Fi[q, k] * Fi[l, m] * Fi[n, i]
                        - Fi[j, k] * Fi[l, p] * Fi[q, m] * Fi[n, i]
                        - Fi[j, k] * Fi[l, m] * Fi[n, p] * Fi[q, i]
                        - Fi[l, p] * Fi[q, i] * Fi[j, m] * Fi[n, k]
                        - Fi[l, i] * Fi[j, p] * Fi[q, m] * Fi[n, k]
                        - Fi[l, i] * Fi[j, m] * Fi[n, p] * Fi[q, k]
                    )

                    t_b2 = (
                        (Fi[j, k] * Fi[l, m] * Fi[n, i] + Fi[l, i] * Fi[j, m] * Fi[n, k]) * Fit[p, q]
                        + Fi[l, p] * Fi[q, i] * Fi[j, k] * Fi[n, m]
                        + Fi[l, i] * Fi[j, p] * Fi[q, k] * Fi[n, m]
                        + Fi[l, i] * Fi[j, k] * Fi[n, p] * Fi[q, m]
                        + Fi[l, p] * Fi[q, k] * Fi[j, m] * Fi[n, i]
                        + Fi[l, k] * Fi[j, p] * Fi[q, m] * Fi[n, i]
                        + Fi[l, k] * Fi[j, m] * Fi[n, p] * Fi[q, i]
                        + Fi[j, p] * Fi[q, i] * Fi[l, m] * Fi[n, k]
                        + Fi[j, i] * Fi[l, p] * Fi[q, m] * Fi[n, k]
                        + Fi[j, i] * Fi[l, m] * Fi[n, p] * Fi[q, k]
                    )

                    t_b3 = (
                        -Fit[i, l] * Fi[j, k] * Fit[m, n] * Fit[p, q]
                        + (-Fi[l, k] * Fi[j, m] * Fi[n, i] - Fi[j, i] * Fi[l, m] * Fi[n, k]) * Fit[p, q]
                        - Fi[j, p] * Fi[q, i] * Fi[l, k] * Fi[n, m]
                        - Fi[j, i] * Fi[l, p] * Fi[q, k] * Fi[n, m]
                        - Fi[j, i] * Fi[l, k] * Fi[n, p] * Fi[q, m]
                    )

                    t_b4 = (
                        -d_im_jn * Fi[l, p] * Fi[q, k]
                        - d_ip_jq * Fi[l, m] * Fi[n, k]
                        + F[i, j] * Fi[l, p] * Fi[q, m] * Fi[n, k]
                        + F[i, j] * Fi[l, m] * Fi[n, p] * Fi[q, k]
                        - d_ik_jl * Fit[m, q] * Fi[n, p]
                        + (Fi[j, k] * Fi[l, m] * Fi[n, i] + Fi[l, i] * Fi[j, m] * Fi[n, k]) * F[p, q]
                        + Fi[q, i] * Fi[l, p] * Fi[j, k] * F[m, n]
                        + Fi[l, i] * Fi[j, p] * Fi[q, k] * F[m, n]
                        - d_mp_nq * Fi[l, i] * Fi[j, k]
                        - d_km_ln * Fi[q, i] * Fi[j, p]
                        - d_kp_lq * Fi[n, i] * Fi[j, m]
                        + F[k, l] * Fi[q, i] * Fi[n, p] * Fi[j, m]
                        + F[k, l] * Fi[n, i] * Fi[q, m] * Fi[j, p]
                    )

                    t_b5 = (
                        (d_im_jn * Fi[l, k] - F[i, j] * Fi[l, m] * Fi[n, k]) * Fit[p, q]
                        + d_ip_jq * Fi[l, k] * Fi[n, m]
                        - F[i, j] * Fi[l, p] * Fi[q, k] * Fi[n, m]
                        - F[i, j] * Fi[l, k] * Fi[n, p] * Fi[q, m]
                        + d_ik_jl * Fit[m, n] * Fit[p, q]
                        - Fit[i, l] * Fi[j, k] * F[m, n] * Fit[p, q]
                        - Fit[i, l] * Fi[j, k] * Fit[m, n] * F[p, q]
                        + (-Fi[l, k] * Fi[j, m] * Fi[n, i] - Fi[j, i] * Fi[l, m] * Fi[n, k]) * F[p, q]
                        + d_mp_nq * Fi[j, i] * Fi[l, k]
                        - Fi[j, p] * Fi[q, i] * Fi[l, k] * F[m, n]
                        - Fi[j, i] * Fi[l, p] * Fi[q, k] * F[m, n]
                        + (d_km_ln * Fi[j, i] - Fi[n, i] * Fi[j, m] * F[k, l]) * Fit[p, q]
                        + d_kp_lq * Fi[j, i] * Fi[n, m]
                        - Fi[j, i] * Fi[q, m] * Fi[n, p] * F[k, l]
                        - Fi[q, i] * Fi[j, p] * Fi[n, m] * F[k, l]
                    )

                    t_b6 = (
                        F[i, j] * Fit[k, l] * Fit[m, n] * Fit[p, q]
                        + Fit[i, j] * Fit[k, l] * F[m, n] * Fit[p, q]
                        + Fit[i, j] * Fit[k, l] * Fit[m, n] * F[p, q]
                        + Fit[i, j] * F[k, l] * Fit[m, n] * Fit[p, q]
                    )

                    t_b7 = Fit[i, j] * Fit[k, l] * Fit[m, n] * Fit[p, q]

                    A8[a, b, c, d] = (
                        b1 * t_b1
                        + b2 * t_b2
                        + b3 * t_b3
                        + b4 * t_b4
                        + b5 * t_b5
                        + b6 * t_b6
                        + b7 * t_b7
                    )
    return A8


# =============================================================================
# === 3. NONLINEAR FEA ASSEMBLY KERNEL (PARALLEL OVER ELEMENTS) ===
# =============================================================================

@njit(parallel=True, cache=True)
def assemble_fe_system_uniform(
    u: np.ndarray,
    lm: np.ndarray,
    xPhys: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    E_min: float,
    dminL: float,
    nu: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    tolj_gauss: float,
    Bm: np.ndarray,
    dvol: np.ndarray,
    Ktl_ele: np.ndarray,
):
    """Assemble element internal forces, tangent stiffness values, and Gauss point states.

    Implements the blended total strain energy (Paper Eq. 12):
        Pi_e = Psi_NL(gamma * u_e; E_simped) + (1 - gamma^2) * 0.5 * u_e^T (E_simpedL * Ktl_ele) u_e
    where ``gamma = gamma(xPhys[e]; c_vec[e], beta0)``. Flags ``distorted[e] = 1`` if any
    Gauss point violates ``det(F) > tolj_gauss`` so the Newton solver can cut back or bump ``c``.
    """
    nele = lm.shape[0]
    lint = Bm.shape[0]

    # --- Preallocate element-level output buffers ---
    Fint_ele = np.zeros((nele, 8), dtype=np.float64)
    K_vals = np.zeros((nele, 64), dtype=np.float64)
    eleF = np.zeros((nele, lint, 4), dtype=np.float64)
    eleP = np.zeros((nele, lint, 4), dtype=np.float64)
    eleA = np.zeros((nele, lint, 4, 4), dtype=np.float64)
    eleEnergy = np.zeros(nele, dtype=np.float64)
    distorted = np.zeros(nele, dtype=np.int8)

    for e in prange(nele):
        # --- Step 1: Evaluate SIMP-penalized moduli and energy-interpolation weight gamma ---
        xf = xPhys[e]
        E0 = E0_vec[e]
        E_simped = pow_d0(xf, pE) * (E0 - E_min) + E_min
        E_minL = dminL * E0
        E_simpedL = pow_d0(xf, pEL) * (E0 - E_minL) + E_minL

        if interp_flag:
            gamma, _, _, _ = heaviside_gamma_derivs(xf, c_vec[e], beta0)
        else:
            gamma = 1.0
        g2 = gamma * gamma
        om_g2 = 1.0 - g2

        # --- Step 2: Gather element nodal displacements u_e (8,) ---
        ue = np.empty(8, dtype=np.float64)
        for a in range(8):
            ue[a] = u[lm[e, a]]

        # --- Step 3: Gauss quadrature loop for nonlinear Neo-Hookean force & tangent ---
        p_nl = np.zeros(8, dtype=np.float64)
        kt_nl = np.zeros((8, 8), dtype=np.float64)
        e_eng = 0.0
        bad = 0

        for ipt in range(lint):
            B = Bm[ipt]
            # Scaled deformation gradient F = I + gamma * grad(u) = I + gamma * B @ ue
            f0 = 1.0
            f1 = 0.0
            f2 = 0.0
            f3 = 1.0
            for a in range(8):
                ua = gamma * ue[a]
                f0 += B[0, a] * ua
                f1 += B[1, a] * ua
                f2 += B[2, a] * ua
                f3 += B[3, a] * ua

            # Check Jacobian determinant J = det(F) for element inversion / distortion
            detF = f0 * f3 - f2 * f1
            if detF <= tolj_gauss or math.isnan(detF) or math.isinf(detF):
                bad = 1
                break

            # Evaluate 1st PK stress P, material tangent A4, and strain energy density psi
            Pt, At, psi = neo_hookean_P_A4(f0, f1, f2, f3, E_simped, nu)
            dv = dvol[ipt]
            e_eng += psi * dv

            # Store converged/trial Gauss states for downstream UQ and adjoint kernels
            eleF[e, ipt, 0] = f0
            eleF[e, ipt, 1] = f1
            eleF[e, ipt, 2] = f2
            eleF[e, ipt, 3] = f3
            for r in range(4):
                eleP[e, ipt, r] = Pt[r]
                for s in range(4):
                    eleA[e, ipt, r, s] = At[r, s]

            # Accumulate nonlinear internal force p_nl += dV * B^T @ P
            for a in range(8):
                acc = 0.0
                for r in range(4):
                    acc += B[r, a] * Pt[r]
                p_nl[a] += dv * acc

            # Accumulate nonlinear tangent stiffness kt_nl += dV * B^T @ A4 @ B
            tmp = np.empty((4, 8), dtype=np.float64)
            for r in range(4):
                for b in range(8):
                    acc = 0.0
                    for s in range(4):
                        acc += At[r, s] * B[s, b]
                    tmp[r, b] = acc
            for a in range(8):
                for b in range(8):
                    acc = 0.0
                    for r in range(4):
                        acc += B[r, a] * tmp[r, b]
                    kt_nl[a, b] += dv * acc

        if bad == 1:
            distorted[e] = 1
            continue

        # --- Step 4: Blend nonlinear and stabilizing linear-elastic element contributions ---
        # K_e = gamma^2 * kt_nl + (1 - gamma^2) * E_simpedL * Ktl_ele
        # Fint_e = gamma * p_nl + (1 - gamma^2) * E_simpedL * Ktl_ele @ ue
        e_lin = 0.0
        for a in range(8):
            pe_a = 0.0
            for b in range(8):
                kl_ab = E_simpedL * Ktl_ele[a, b]
                pe_a += kl_ab * ue[b]
                K_vals[e, a * 8 + b] = g2 * kt_nl[a, b] + om_g2 * kl_ab
            Fint_ele[e, a] = gamma * p_nl[a] + om_g2 * pe_a
            e_lin += 0.5 * ue[a] * pe_a

        eleEnergy[e] = e_eng + om_g2 * e_lin

    return Fint_ele, K_vals, eleF, eleP, eleA, eleEnergy, distorted


# =============================================================================
# === 4. DETERMINISTIC ADJOINT SENSITIVITY KERNEL ===
# =============================================================================

@njit(parallel=True, cache=True)
def compute_det_sensitivity_kernel(
    u: np.ndarray,
    lam: np.ndarray,
    lm: np.ndarray,
    xPhys: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    E_min: float,
    dminL: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    Bm: np.ndarray,
    dvol: np.ndarray,
    Ktl_ele: np.ndarray,
    eleP: np.ndarray,
    eleA: np.ndarray,
) -> np.ndarray:
    """Compute element-wise adjoint residual derivative ``dR/d(xPhys)^T @ lam`` (nele,).

    Used both for deterministic end-compliance sensitivity and as the final zeroth-order
    adjoint contraction ``(dR^[0]/drho_e)^T @ lambda_0`` in robust sensitivity analysis.
    """
    nele = lm.shape[0]
    lint = Bm.shape[0]
    sens = np.zeros(nele, dtype=np.float64)

    for e in prange(nele):
        # --- Step 1: Element moduli, SIMP derivatives, and gamma(xPhys) derivative ---
        xf = xPhys[e]
        E0 = E0_vec[e]
        E_simped = pow_d0(xf, pE) * (E0 - E_min) + E_min
        dE_dxf = (E0 - E_min) * pow_d1(xf, pE)
        E_minL = dminL * E0
        E_simpedL = pow_d0(xf, pEL) * (E0 - E_minL) + E_minL
        dEL_dxf = (E0 - E_minL) * pow_d1(xf, pEL)

        if interp_flag:
            gamma, dg, _, _ = heaviside_gamma_derivs(xf, c_vec[e], beta0)
        else:
            gamma = 1.0
            dg = 0.0

        # --- Step 2: Gather element displacement u_e and adjoint vector lambda_e ---
        ue = np.empty(8, dtype=np.float64)
        le = np.empty(8, dtype=np.float64)
        for a in range(8):
            dof = lm[e, a]
            ue[a] = u[dof]
            le[a] = lam[dof]

        # --- Step 3: Linear energy sensitivity: d[(1 - gamma^2) * E_simpedL]/dxf * (le^T Ktl_ele ue) ---
        c_lin_dxf = -2.0 * gamma * dg * E_simpedL + (1.0 - gamma * gamma) * dEL_dxf
        lin_quad = 0.0
        for a in range(8):
            acc = 0.0
            for b in range(8):
                acc += Ktl_ele[a, b] * ue[b]
            lin_quad += le[a] * acc
        val = c_lin_dxf * lin_quad

        # --- Step 4: Nonlinear Neo-Hookean sensitivity over Gauss points ---
        inv_Es = 1.0 / E_simped
        for ipt in range(lint):
            B = Bm[ipt]
            dv = dvol[ipt]
            Pt = eleP[e, ipt]
            At = eleA[e, ipt]

            # Project nodal vectors onto displacement gradients: Bue = B @ ue, Ble = B @ le
            Bue = np.zeros(4, dtype=np.float64)
            Ble = np.zeros(4, dtype=np.float64)
            for r in range(4):
                s1 = 0.0
                s2 = 0.0
                for a in range(8):
                    s1 += B[r, a] * ue[a]
                    s2 += B[r, a] * le[a]
                Bue[r] = s1
                Ble[r] = s2

            # Apply product & chain rule to gamma * B^T @ P(F(gamma, u), E_simped):
            # dP/dxf = (dE_dxf / E_simped) * Pt + At @ (dg * Bue)
            # le^T d(gamma * B^T P)/dxf = dv * Ble^T ( (dg + gamma * dE_dxf / E_simped)*Pt + gamma*dg*At@Bue )
            coef_P = dg + gamma * dE_dxf * inv_Es
            coef_A = gamma * dg
            dot_val = 0.0
            for r in range(4):
                At_Bue_r = 0.0
                for s in range(4):
                    At_Bue_r += At[r, s] * Bue[s]
                dot_val += Ble[r] * (coef_P * Pt[r] + coef_A * At_Bue_r)
            val += dv * dot_val

        sens[e] = val

    return sens


# =============================================================================
# === 5. SCALAR DERIVATIVE HELPERS FOR STOCHASTIC PERTURBATION (APPENDIX A.11) ===
# =============================================================================

@njit(cache=True)
def compute_element_scalar_derivs_uq1(
    e: int,
    xf: float,
    xopt_e: float,
    c_e: float,
    E0: float,
    E_min: float,
    dminL: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    m1: int,
    m2: int,
    m3: int,
    flg_mat: bool,
    flg_geo: bool,
    proj_active: bool,
    mat_sqrt_lam_V: np.ndarray,   # (nele, m2)
    mat_sig: float,
    geo_sqrt_lam_V: np.ndarray,   # (nele, m3)
    geo_eta0: np.ndarray,         # (nele,)
    geo_lb: float,
    geo_ub: float,
    beta_proj: float,
):
    """Compute scalar values and 1st-order xi-derivatives (dxf/dxi, dE/dxi, dEL/dxi) for element e."""
    # --- Step 1: Nominal SIMP moduli and energy-interpolation weight gamma ---
    m = m1 + m2 + m3
    simpE = pow_d0(xf, pE)
    dsimpE = pow_d1(xf, pE)
    E_simped = simpE * (E0 - E_min) + E_min

    simpEL = pow_d0(xf, pEL)
    dsimpEL = pow_d1(xf, pEL)
    E_minL = dminL * E0
    E_simpedL = simpEL * (E0 - E_minL) + E_minL

    if interp_flag:
        gamma, dg, _, _ = heaviside_gamma_derivs(xf, c_e, beta0)
    else:
        gamma = 1.0
        dg = 0.0

    dxf_dxi = np.zeros(m, dtype=np.float64)
    dE_dxi = np.zeros(m, dtype=np.float64)
    dEL_dxi = np.zeros(m, dtype=np.float64)

    # --- Step 2: Material UQ derivatives w.r.t. lognormal KL modes xi_2 (indices m1..m1+m2-1) ---
    if flg_mat and m2 > 0:
        dE0_factor = E0 * mat_sig
        # Exact derivative of E_simpedL = E0 * (simpEL*(1 - dminL) + dminL) w.r.t. E0
        dEL_dE0 = simpEL * (1.0 - dminL) + dminL
        for k in range(m2):
            dE0_k = dE0_factor * mat_sqrt_lam_V[e, k]
            dE_dxi[m1 + k] = simpE * dE0_k
            dEL_dxi[m1 + k] = dEL_dE0 * dE0_k

    # --- Step 3: Geometric UQ derivatives w.r.t. uniform threshold KL modes xi_3 (indices m1+m2..m-1) ---
    if flg_geo and proj_active and m3 > 0:
        eta0 = geo_eta0[e]
        t2 = math.tanh(beta_proj * (xopt_e - eta0))
        t3 = math.tanh(beta_proj * (1.0 - eta0))
        inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
        coef_geo = (geo_ub - geo_lb) * beta_proj * xf * (t2 - t3) * inv_sqrt2pi
        dE_dxf = (E0 - E_min) * dsimpE
        dEL_dxf = (E0 - E_minL) * dsimpEL
        for k in range(m3):
            dx_k = coef_geo * geo_sqrt_lam_V[e, k]
            idx = m1 + m2 + k
            dxf_dxi[idx] = dx_k
            dE_dxi[idx] = dE_dxf * dx_k
            dEL_dxi[idx] = dEL_dxf * dx_k

    return E_simped, E_simpedL, gamma, dg, dxf_dxi, dE_dxi, dEL_dxi


@njit(cache=True)
def compute_element_scalar_derivs_full(
    e: int,
    xf: float,
    xopt_e: float,
    c_e: float,
    E0: float,
    E_min: float,
    dminL: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    m1: int,
    m2: int,
    m3: int,
    flg_mat: bool,
    flg_geo: bool,
    proj_active: bool,
    mat_sqrt_lam_V: np.ndarray,
    mat_sig: float,
    geo_sqrt_lam_V: np.ndarray,
    geo_eta0: np.ndarray,
    geo_lb: float,
    geo_ub: float,
    beta_proj: float,
):
    """Compute all element scalar derivatives up to 2nd order in xi and 1st order in xPhys (Appendix A.11).

    Evaluates derivatives of ``xPhys``, ``E_simped``, ``E_simpedL``, and ``gamma`` needed by
    the 2nd-order perturbation solver and 1st/2nd-order robust adjoint sensitivity kernels.
    """
    # --- Step 1: Nominal SIMP powers (0th through 3rd derivatives) & gamma derivatives ---
    m = m1 + m2 + m3
    simpE = pow_d0(xf, pE)
    d1_pE = pow_d1(xf, pE)
    d2_pE = pow_d2(xf, pE)
    d3_pE = pow_d3(xf, pE)
    E_simped = simpE * (E0 - E_min) + E_min

    simpEL = pow_d0(xf, pEL)
    d1_pEL = pow_d1(xf, pEL)
    d2_pEL = pow_d2(xf, pEL)
    d3_pEL = pow_d3(xf, pEL)
    E_minL = dminL * E0
    E_simpedL = simpEL * (E0 - E_minL) + E_minL

    if interp_flag:
        gamma, dg, d2g, d3g = heaviside_gamma_derivs(xf, c_e, beta0)
    else:
        gamma = 1.0
        dg = 0.0
        d2g = 0.0
        d3g = 0.0

    dxf_dxi = np.zeros(m, dtype=np.float64)
    d2xf_dxidxf = np.zeros(m, dtype=np.float64)
    d2xf_dxi2 = np.zeros((m, m), dtype=np.float64)
    d3xf_dxi2dxf = np.zeros((m, m), dtype=np.float64)

    dE0_dxi = np.zeros(m, dtype=np.float64)
    d2E0_dxi2 = np.zeros((m, m), dtype=np.float64)

    # --- Step 2: 1st & 2nd derivatives of lognormal E0(xi_2) at xi = 0 ---
    if flg_mat and m2 > 0:
        f1 = E0 * mat_sig
        f2 = E0 * mat_sig * mat_sig
        for k in range(m2):
            vk = mat_sqrt_lam_V[e, k]
            dE0_dxi[m1 + k] = f1 * vk
            for l in range(m2):
                d2E0_dxi2[m1 + k, m1 + l] = f2 * vk * mat_sqrt_lam_V[e, l]

    # --- Step 3: 1st, 2nd, and mixed design derivatives of projected density xf(xopt, eta(xi_3)) ---
    if flg_geo and proj_active and m3 > 0:
        eta0 = geo_eta0[e]
        t1 = math.tanh(beta_proj * eta0)
        t2 = math.tanh(beta_proj * (xopt_e - eta0))
        t3 = math.tanh(beta_proj * (1.0 - eta0))
        ba = geo_ub - geo_lb
        inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
        inv_2pi = 1.0 / (2.0 * math.pi)

        c1 = ba * beta_proj * xf * (t2 - t3) * inv_sqrt2pi
        c1_rho = ba * beta_proj * (2.0 * t2 + t1 - t3) * inv_sqrt2pi
        c2 = ba * ba * 2.0 * beta_proj * beta_proj * xf * t2 * (t2 - t3) * inv_2pi
        c2_rho = (
            ba * ba * 2.0 * beta_proj * beta_proj
            * ((t1 + 2.0 * t2) * (t2 - t3) + t2 * (t1 + t2))
            * inv_2pi
        )
        for k in range(m3):
            vk = geo_sqrt_lam_V[e, k]
            ik = m1 + m2 + k
            dxf_dxi[ik] = c1 * vk
            d2xf_dxidxf[ik] = c1_rho * vk
            for l in range(m3):
                vl = geo_sqrt_lam_V[e, l]
                il = m1 + m2 + l
                d2xf_dxi2[ik, il] = c2 * vk * vl
                d3xf_dxi2dxf[ik, il] = c2_rho * vk * vl

    # --- Step 4: Chain rule for 1st-order & mixed (xi, xPhys) derivatives of E_simped and E_simpedL ---
    # E_simped  = (E0 - E_min)*xf^pE + E_min  (E_min constant)
    # E_simpedL = E0 * ((1 - dminL)*xf^pEL + dminL)
    dE_dxf = (E0 - E_min) * d1_pE
    dEL_dxf = (E0 - E_minL) * d1_pEL
    om_dminL = 1.0 - dminL
    fEL0 = om_dminL * simpEL + dminL

    dE_dxi = np.zeros(m, dtype=np.float64)
    dEL_dxi = np.zeros(m, dtype=np.float64)
    d2E_dxidxf = np.zeros(m, dtype=np.float64)
    d2EL_dxidxf = np.zeros(m, dtype=np.float64)
    for k in range(m):
        dE_dxi[k] = simpE * dE0_dxi[k] + dE_dxf * dxf_dxi[k]
        dEL_dxi[k] = fEL0 * dE0_dxi[k] + dEL_dxf * dxf_dxi[k]
        d2E_dxidxf[k] = (
            d1_pE * dE0_dxi[k]
            + (E0 - E_min) * (d2_pE * dxf_dxi[k] + d1_pE * d2xf_dxidxf[k])
        )
        d2EL_dxidxf[k] = (
            om_dminL * d1_pEL * dE0_dxi[k]
            + (E0 - E_minL) * (d2_pEL * dxf_dxi[k] + d1_pEL * d2xf_dxidxf[k])
        )

    # --- Step 5: Chain rule for 2nd-order (xi_k, xi_l) & 3rd-order mixed (xi_k, xi_l, xPhys) derivatives ---
    d2E_dxi2 = np.zeros((m, m), dtype=np.float64)
    d2EL_dxi2 = np.zeros((m, m), dtype=np.float64)
    d3E_dxi2dxf = np.zeros((m, m), dtype=np.float64)
    d3EL_dxi2dxf = np.zeros((m, m), dtype=np.float64)
    for k in range(m):
        for l in range(m):
            d2E_dxi2[k, l] = (
                simpE * d2E0_dxi2[k, l]
                + d1_pE * (dE0_dxi[k] * dxf_dxi[l] + dxf_dxi[k] * dE0_dxi[l])
                + (E0 - E_min) * (d2_pE * dxf_dxi[k] * dxf_dxi[l] + d1_pE * d2xf_dxi2[k, l])
            )
            d2EL_dxi2[k, l] = (
                fEL0 * d2E0_dxi2[k, l]
                + om_dminL * d1_pEL * (dE0_dxi[k] * dxf_dxi[l] + dxf_dxi[k] * dE0_dxi[l])
                + (E0 - E_minL) * (d2_pEL * dxf_dxi[k] * dxf_dxi[l] + d1_pEL * d2xf_dxi2[k, l])
            )
            d3E_dxi2dxf[k, l] = (
                d1_pE * d2E0_dxi2[k, l]
                + d2_pE * (dE0_dxi[k] * dxf_dxi[l] + dxf_dxi[k] * dE0_dxi[l])
                + d1_pE * (dE0_dxi[k] * d2xf_dxidxf[l] + d2xf_dxidxf[k] * dE0_dxi[l])
                + (E0 - E_min) * (
                    d3_pE * dxf_dxi[k] * dxf_dxi[l]
                    + d2_pE * (d2xf_dxidxf[k] * dxf_dxi[l] + dxf_dxi[k] * d2xf_dxidxf[l] + d2xf_dxi2[k, l])
                    + d1_pE * d3xf_dxi2dxf[k, l]
                )
            )
            d3EL_dxi2dxf[k, l] = (
                om_dminL * d1_pEL * d2E0_dxi2[k, l]
                + om_dminL * d2_pEL * (dE0_dxi[k] * dxf_dxi[l] + dxf_dxi[k] * dE0_dxi[l])
                + om_dminL * d1_pEL * (dE0_dxi[k] * d2xf_dxidxf[l] + d2xf_dxidxf[k] * dE0_dxi[l])
                + (E0 - E_minL) * (
                    d3_pEL * dxf_dxi[k] * dxf_dxi[l]
                    + d2_pEL * (d2xf_dxidxf[k] * dxf_dxi[l] + dxf_dxi[k] * d2xf_dxidxf[l] + d2xf_dxi2[k, l])
                    + d1_pEL * d3xf_dxi2dxf[k, l]
                )
            )

    return (
        E_simped,
        E_simpedL,
        gamma,
        dg,
        d2g,
        d3g,
        dE_dxf,
        dEL_dxf,
        dxf_dxi,
        d2xf_dxidxf,
        d2xf_dxi2,
        d3xf_dxi2dxf,
        dE_dxi,
        dEL_dxi,
        d2E_dxidxf,
        d2EL_dxidxf,
        d2E_dxi2,
        d2EL_dxi2,
        d3E_dxi2dxf,
        d3EL_dxi2dxf,
    )


# =============================================================================
# === 6. FORWARD UQ ASSEMBLY KERNELS (1ST-ORDER AND 2ND-ORDER PERTURBATION) ===
# =============================================================================

@njit(parallel=True, cache=True)
def assemble_uq1_kernel(
    u0: np.ndarray,
    lm: np.ndarray,
    xPhys: np.ndarray,
    xopt: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    E_min: float,
    dminL: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    Bm: np.ndarray,
    dvol: np.ndarray,
    Ktl_ele: np.ndarray,
    eleP: np.ndarray,
    eleA: np.ndarray,
    m1: int,
    m2: int,
    m3: int,
    flg_mat: bool,
    flg_geo: bool,
    proj_active: bool,
    mat_sqrt_lam_V: np.ndarray,
    mat_sig: float,
    geo_sqrt_lam_V: np.ndarray,
    geo_eta0: np.ndarray,
    geo_lb: float,
    geo_ub: float,
    beta_proj: float,
) -> np.ndarray:
    """Assemble 1st-order stochastic perturbation RHS ``g_int1_ele`` of shape (nele, 8, m) (Paper Eq. 38).

    Evaluates the explicit partial derivative ``dF_int / dxi_k`` at ``xi = 0`` for each
    random variable ``k = 0..m-1``. Combined with ``g_ext1``, this solves the linear system:
        K_T * (du / dxi_k) = g_ext1[:, k] - g_int1[:, k].
    """
    nele = lm.shape[0]
    lint = Bm.shape[0]
    m = m1 + m2 + m3
    g_int1_ele = np.zeros((nele, 8, m), dtype=np.float64)

    for e in prange(nele):
        # --- Step 1: Element scalar values & 1st-order xi-derivatives ---
        (
            E_simped,
            E_simpedL,
            gamma,
            dg,
            dxf_dxi,
            dE_dxi,
            dEL_dxi,
        ) = compute_element_scalar_derivs_uq1(
            e, xPhys[e], xopt[e], c_vec[e], E0_vec[e], E_min, dminL,
            pE, pEL, interp_flag, beta0, m1, m2, m3,
            flg_mat, flg_geo, proj_active,
            mat_sqrt_lam_V, mat_sig, geo_sqrt_lam_V, geo_eta0,
            geo_lb, geo_ub, beta_proj,
        )

        # --- Step 2: Gather nominal displacement u0_e and precompute element base vectors ---
        ue = np.empty(8, dtype=np.float64)
        for a in range(8):
            ue[a] = u0[lm[e, a]]

        # Precompute mode-independent element vectors:
        #   kl_u  = Ktl_ele @ ue
        #   p_vec = sum_gp dV * B^T @ P
        #   k1_u  = sum_gp dV * B^T @ A4 @ B @ ue
        kl_u = np.zeros(8, dtype=np.float64)
        for a in range(8):
            acc = 0.0
            for b in range(8):
                acc += Ktl_ele[a, b] * ue[b]
            kl_u[a] = acc

        p_vec = np.zeros(8, dtype=np.float64)
        k1_u = np.zeros(8, dtype=np.float64)
        for ipt in range(lint):
            B = Bm[ipt]
            dv = dvol[ipt]
            Pt = eleP[e, ipt]
            At = eleA[e, ipt]
            Bue = np.zeros(4, dtype=np.float64)
            for r in range(4):
                s1 = 0.0
                for a in range(8):
                    s1 += B[r, a] * ue[a]
                Bue[r] = s1
            At_Bue = np.zeros(4, dtype=np.float64)
            for r in range(4):
                s1 = 0.0
                for s in range(4):
                    s1 += At[r, s] * Bue[s]
                At_Bue[r] = s1
            for a in range(8):
                sp = 0.0
                sk = 0.0
                for r in range(4):
                    sp += B[r, a] * Pt[r]
                    sk += B[r, a] * At_Bue[r]
                p_vec[a] += dv * sp
                k1_u[a] += dv * sk

        # --- Step 3: Combine scalar sensitivities with base vectors for each RV k ---
        inv_Es = 1.0 / E_simped
        om_g2 = 1.0 - gamma * gamma
        for k in range(m):
            dxk = dxf_dxi[k]
            dEk = dE_dxi[k]
            dELk = dEL_dxi[k]
            if dxk == 0.0 and dEk == 0.0 and dELk == 0.0:
                continue
            ck_lin = -2.0 * gamma * dg * dxk * E_simpedL + om_g2 * dELk
            ak_nl = dg * dxk + gamma * dEk * inv_Es
            bk_nl = gamma * dg * dxk
            for a in range(8):
                g_int1_ele[e, a, k] = ck_lin * kl_u[a] + ak_nl * p_vec[a] + bk_nl * k1_u[a]

    return g_int1_ele


@njit(parallel=True, cache=True)
def assemble_uq2_kernel(
    u0: np.ndarray,
    du_dxi: np.ndarray,  # (ndof, m)
    lm: np.ndarray,
    xPhys: np.ndarray,
    xopt: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    E_min: float,
    dminL: float,
    nu: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    Bm: np.ndarray,
    dvol: np.ndarray,
    Ktl_ele: np.ndarray,
    eleF: np.ndarray,
    eleP: np.ndarray,
    eleA: np.ndarray,
    m1: int,
    m2: int,
    m3: int,
    flg_mat: bool,
    flg_geo: bool,
    proj_active: bool,
    mat_sqrt_lam_V: np.ndarray,
    mat_sig: float,
    geo_sqrt_lam_V: np.ndarray,
    geo_eta0: np.ndarray,
    geo_lb: float,
    geo_ub: float,
    beta_proj: float,
) -> np.ndarray:
    """Assemble upper-triangle 2nd-order stochastic perturbation RHS ``g_int2_ele`` (nele, 8, n_pairs) (Paper Eq. 40).

    Evaluates all terms of ``d^2 F_int / (dxi_k dxi_l)`` excluding the unknown ``K_T @ u_kl^[2]``
    LHS term, packed symmetrically for ``0 <= k <= l < m`` (``n_pairs = m*(m+1)/2``).
    Uses the 6th-order Neo-Hookean tensor ``A6 = d^2 P / dF^2`` computed once per Gauss point.
    """
    nele = lm.shape[0]
    lint = Bm.shape[0]
    m = m1 + m2 + m3
    n_pairs = (m * (m + 1)) // 2
    g_int2_ele = np.zeros((nele, 8, n_pairs), dtype=np.float64)

    for e in prange(nele):
        # --- Step 1: Element scalar values & 1st/2nd-order xi-derivatives ---
        (
            E_simped,
            E_simpedL,
            gamma,
            dg,
            d2g,
            _,
            _,
            _,
            dxf_dxi,
            _,
            d2xf_dxi2,
            _,
            dE_dxi,
            dEL_dxi,
            _,
            _,
            d2E_dxi2,
            d2EL_dxi2,
            _,
            _,
        ) = compute_element_scalar_derivs_full(
            e, xPhys[e], xopt[e], c_vec[e], E0_vec[e], E_min, dminL,
            pE, pEL, interp_flag, beta0, m1, m2, m3,
            flg_mat, flg_geo, proj_active,
            mat_sqrt_lam_V, mat_sig, geo_sqrt_lam_V, geo_eta0,
            geo_lb, geo_ub, beta_proj,
        )

        # --- Step 2: Gather u0_e and 1st-order displacement sensitivities du_e/dxi ---
        ue = np.empty(8, dtype=np.float64)
        due = np.empty((8, m), dtype=np.float64)
        for a in range(8):
            dof = lm[e, a]
            ue[a] = u0[dof]
            for k in range(m):
                due[a, k] = du_dxi[dof, k]

        # Precompute linear-energy products Ktl @ ue and Ktl @ due[:, k]
        kl_u0 = np.zeros(8, dtype=np.float64)
        kl_u1 = np.zeros((8, m), dtype=np.float64)
        for a in range(8):
            s0 = 0.0
            for b in range(8):
                s0 += Ktl_ele[a, b] * ue[b]
            kl_u0[a] = s0
            for k in range(m):
                sk = 0.0
                for b in range(8):
                    sk += Ktl_ele[a, b] * due[b, k]
                kl_u1[a, k] = sk

        # Linear-energy scalar helpers for h(rho) = 1 - gamma(rho)^2
        h0 = 1.0 - gamma * gamma
        h1 = -2.0 * gamma * dg
        h2 = -2.0 * (dg * dg + gamma * d2g)
        c_k = np.empty(m, dtype=np.float64)
        for k in range(m):
            c_k[k] = dEL_dxi[k] * h0 + E_simpedL * h1 * dxf_dxi[k]

        # --- Step 3: Precompute Gauss-point B@ue, dF/dxi_k, and A6 ONCE per integration point ---
        Bue_gp = np.zeros((lint, 4), dtype=np.float64)
        dF_gp = np.zeros((lint, m, 4), dtype=np.float64)
        A6_gp = np.empty((lint, 4, 4, 4), dtype=np.float64)

        for ipt in range(lint):
            B = Bm[ipt]
            Fgp = eleF[e, ipt]
            A6_gp[ipt] = neo_hookean_A6(Fgp[0], Fgp[1], Fgp[2], Fgp[3], E_simped, nu)

            for r in range(4):
                s0 = 0.0
                for a in range(8):
                    s0 += B[r, a] * ue[a]
                Bue_gp[ipt, r] = s0

            for k in range(m):
                dg_dxk = dg * dxf_dxi[k]
                for r in range(4):
                    s1 = 0.0
                    for a in range(8):
                        s1 += B[r, a] * due[a, k]
                    dF_gp[ipt, k, r] = dg_dxk * Bue_gp[ipt, r] + gamma * s1

        # --- Step 4: Loop over upper-triangle RV pairs (k, l) and assemble linear + nonlinear RHS ---
        inv_Es = 1.0 / E_simped
        pair = 0
        for k in range(m):
            dxk = dxf_dxi[k]
            dEk = dE_dxi[k]
            ck_val = c_k[k]
            for l in range(k, m):
                dxl = dxf_dxi[l]
                dEl = dE_dxi[l]
                dxkl = d2xf_dxi2[k, l]
                dEkl = d2E_dxi2[k, l]
                cl_val = c_k[l]

                # Sub-step 4a: Stabilizing linear-energy term (Eq. 40, excluding u_kl^[2] on LHS)
                h_kl = h2 * dxk * dxl + h1 * dxkl
                c_kl = (
                    d2EL_dxi2[k, l] * h0
                    + dEL_dxi[k] * h1 * dxl
                    + dEL_dxi[l] * h1 * dxk
                    + E_simpedL * h_kl
                )

                g_tot = np.zeros(8, dtype=np.float64)
                for a in range(8):
                    g_tot[a] = c_kl * kl_u0[a] + ck_val * kl_u1[a, l] + cl_val * kl_u1[a, k]

                # Sub-step 4b: Nonlinear hyperelastic term (Eq. 40, excluding gamma*E*k1*u_kl^[2])
                # Scalar coefficients normalized by E_simped (since Pt, At, A6 include E_simped):
                a_kl_s = (
                    (d2g * dxk * dxl + dg * dxkl)
                    + (dg * dxk * dEl + dg * dxl * dEk + gamma * dEkl) * inv_Es
                )
                a_k_s = dg * dxk + gamma * dEk * inv_Es
                a_l_s = dg * dxl + gamma * dEl * inv_Es
                # v_kl without gamma*u_kl^[2]: (d2g*dxk*dxl + dg*dxkl)*u0 + dg*dxk*ul + dg*dxl*uk
                vkl_u0 = d2g * dxk * dxl + dg * dxkl
                vkl_ul = dg * dxk
                vkl_uk = dg * dxl

                for ipt in range(lint):
                    B = Bm[ipt]
                    dv = dvol[ipt]
                    Pt = eleP[e, ipt]
                    At = eleA[e, ipt]
                    A6 = A6_gp[ipt]
                    dFk = dF_gp[ipt, k]
                    dFl = dF_gp[ipt, l]

                    # Compute B @ v_kl_rhs
                    Bvkl = np.empty(4, dtype=np.float64)
                    for r in range(4):
                        s_uk = 0.0
                        s_ul = 0.0
                        for a in range(8):
                            s_uk += B[r, a] * due[a, k]
                            s_ul += B[r, a] * due[a, l]
                        Bvkl[r] = vkl_u0 * Bue_gp[ipt, r] + vkl_ul * s_ul + vkl_uk * s_uk

                    # Form stress-like 4-vector S_kl:
                    # S_kl = a_kl_s*Pt + At@(a_k_s*dFl + a_l_s*dFk + gamma*Bvkl) + gamma*A6:(dFk x dFl)
                    vec_A = np.empty(4, dtype=np.float64)
                    for r in range(4):
                        vec_A[r] = a_k_s * dFl[r] + a_l_s * dFk[r] + gamma * Bvkl[r]

                    S_kl = np.empty(4, dtype=np.float64)
                    for r in range(4):
                        # At @ vec_A
                        at_v = 0.0
                        for s in range(4):
                            at_v += At[r, s] * vec_A[s]
                        # A6 : (dFk x dFl)
                        a6_v = 0.0
                        for s in range(4):
                            fk_s = dFk[s]
                            for t in range(4):
                                a6_v += A6[r, s, t] * fk_s * dFl[t]
                        S_kl[r] = a_kl_s * Pt[r] + at_v + gamma * a6_v

                    # Integrate element force contribution g_tot += dV * B^T @ S_kl
                    for a in range(8):
                        acc = 0.0
                        for r in range(4):
                            acc += B[r, a] * S_kl[r]
                        g_tot[a] += dv * acc

                for a in range(8):
                    g_int2_ele[e, a, pair] = g_tot[a]
                pair += 1

    return g_int2_ele


# =============================================================================
# === 7. ROBUST ADJOINT SENSITIVITY ASSEMBLY KERNELS (UQ1 & UQ2) ===
# =============================================================================

@njit(parallel=True, cache=True)
def assemble_adjoint_uq1_kernel(
    u0: np.ndarray,
    du_dxi: np.ndarray,      # (ndof, m)
    d2u_dxi2: np.ndarray,    # (ndof, n_pairs) upper-triangle packed
    mukl: np.ndarray,        # (ndof, n_pairs) upper-triangle packed
    lm: np.ndarray,
    xPhys: np.ndarray,
    xopt: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    E_min: float,
    dminL: float,
    nu: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    Bm: np.ndarray,
    dvol: np.ndarray,
    Ktl_ele: np.ndarray,
    eleF: np.ndarray,
    eleP: np.ndarray,
    eleA: np.ndarray,
    m1: int,
    m2: int,
    m3: int,
    flg_mat: bool,
    flg_geo: bool,
    proj_active: bool,
    mat_sqrt_lam_V: np.ndarray,
    mat_sig: float,
    geo_sqrt_lam_V: np.ndarray,
    geo_eta0: np.ndarray,
    geo_lb: float,
    geo_ub: float,
    beta_proj: float,
):
    """Compute element contributions from 2nd-order residual ``R_kl^[2]`` contracted with ``mu_kl``:
        - ``dRkl_du0_ele`` : (nele, 8)    -> RHS feed into 0th-order adjoint equation (lambda_0)
        - ``dRkl_dui_ele`` : (nele, 8, m) -> RHS feed into 1st-order adjoint equations (lambda_k)
        - ``dRkl_dxf_ele`` : (nele,)      -> Direct design sensitivity contribution w.r.t. xPhys

    Implements exact Paper Table A1 / Eqs. (A13)-(A17) and computes A6, A8 ONCE per (ele, ipt).
    """
    nele = lm.shape[0]
    lint = Bm.shape[0]
    m = m1 + m2 + m3
    n_pairs = (m * (m + 1)) // 2

    dRkl_du0_ele = np.zeros((nele, 8), dtype=np.float64)
    dRkl_dui_ele = np.zeros((nele, 8, m), dtype=np.float64)
    dRkl_dxf_ele = np.zeros(nele, dtype=np.float64)

    for e in prange(nele):
        # --- Step 1: Full scalar derivatives up to 2nd order in xi & 1st order in xPhys ---
        (
            E_simped,
            E_simpedL,
            gamma,
            dg,
            d2g,
            d3g,
            dE_dxf,
            dEL_dxf,
            dxf_dxi,
            d2xf_dxidxf,
            d2xf_dxi2,
            d3xf_dxi2dxf,
            dE_dxi,
            dEL_dxi,
            d2E_dxidxf,
            d2EL_dxidxf,
            d2E_dxi2,
            d2EL_dxi2,
            d3E_dxi2dxf,
            d3EL_dxi2dxf,
        ) = compute_element_scalar_derivs_full(
            e, xPhys[e], xopt[e], c_vec[e], E0_vec[e], E_min, dminL,
            pE, pEL, interp_flag, beta0, m1, m2, m3,
            flg_mat, flg_geo, proj_active,
            mat_sqrt_lam_V, mat_sig, geo_sqrt_lam_V, geo_eta0,
            geo_lb, geo_ub, beta_proj,
        )

        # --- Step 2: Gather element state vectors (u0, du_dxi, d2u_dxi2) & adjoint multipliers mukl ---
        ue = np.empty(8, dtype=np.float64)
        due = np.empty((8, m), dtype=np.float64)
        d2ue = np.empty((8, n_pairs), dtype=np.float64)
        mue = np.empty((8, n_pairs), dtype=np.float64)
        for a in range(8):
            dof = lm[e, a]
            ue[a] = u0[dof]
            for k in range(m):
                due[a, k] = du_dxi[dof, k]
            for p in range(n_pairs):
                d2ue[a, p] = d2u_dxi2[dof, p]
                mue[a, p] = mukl[dof, p]

        # Precompute linear stiffness products Ktl @ (ue, due, d2ue, mue)
        kl_u0 = np.zeros(8, dtype=np.float64)
        kl_u1 = np.zeros((8, m), dtype=np.float64)
        kl_u2 = np.zeros((8, n_pairs), dtype=np.float64)
        kl_mu = np.zeros((8, n_pairs), dtype=np.float64)
        for a in range(8):
            s0 = 0.0
            for b in range(8):
                s0 += Ktl_ele[a, b] * ue[b]
            kl_u0[a] = s0
            for k in range(m):
                sk = 0.0
                for b in range(8):
                    sk += Ktl_ele[a, b] * due[b, k]
                kl_u1[a, k] = sk
            for p in range(n_pairs):
                s2 = 0.0
                sm = 0.0
                for b in range(8):
                    s2 += Ktl_ele[a, b] * d2ue[b, p]
                    sm += Ktl_ele[a, b] * mue[b, p]
                kl_u2[a, p] = s2
                kl_mu[a, p] = sm

        # --- Step 3: Precompute per-mode scalar coefficients for linear & nonlinear energies ---
        # Linear energy scalar helpers: h = 1 - gamma^2
        h0 = 1.0 - gamma * gamma
        h1 = -2.0 * gamma * dg
        h2 = -2.0 * (dg * dg + gamma * d2g)
        h3 = -2.0 * (3.0 * dg * d2g + gamma * d3g)

        c_rho = dEL_dxf * h0 + E_simpedL * h1
        c_k = np.empty(m, dtype=np.float64)
        c_krho = np.empty(m, dtype=np.float64)
        for k in range(m):
            dxk = dxf_dxi[k]
            dxkr = d2xf_dxidxf[k]
            hk = h1 * dxk
            hkr = h2 * dxk + h1 * dxkr
            c_k[k] = dEL_dxi[k] * h0 + E_simpedL * hk
            c_krho[k] = d2EL_dxidxf[k] * h0 + dEL_dxi[k] * h1 + dEL_dxf * hk + E_simpedL * hkr

        # Nonlinear scalar helpers (normalized by E_simped so Pt, At, A6, A8 already include E_simped)
        inv_Es = 1.0 / E_simped
        a_rho_s = dg + gamma * dE_dxf * inv_Es
        a_k_s = np.empty(m, dtype=np.float64)
        a_krho_s = np.empty(m, dtype=np.float64)
        b_k_s = np.empty(m, dtype=np.float64)
        for k in range(m):
            dxk = dxf_dxi[k]
            dxkr = d2xf_dxidxf[k]
            gk = dg * dxk
            gkr = d2g * dxk + dg * dxkr
            a_k_s[k] = gk + gamma * dE_dxi[k] * inv_Es
            a_krho_s[k] = gkr + (dg * dE_dxi[k] + gk * dE_dxf + gamma * d2E_dxidxf[k]) * inv_Es
            b_k_s[k] = gamma * gk

        # --- Step 4: Precompute Gauss-point gradients (B @ u, dF_k) and A6, A8 ONCE per ipt ---
        Bue_gp = np.zeros((lint, 4), dtype=np.float64)
        Bdu_gp = np.zeros((lint, m, 4), dtype=np.float64)
        Bd2u_gp = np.zeros((lint, n_pairs, 4), dtype=np.float64)
        Bmu_gp = np.zeros((lint, n_pairs, 4), dtype=np.float64)
        dF_gp = np.zeros((lint, m, 4), dtype=np.float64)
        A6_gp = np.empty((lint, 4, 4, 4), dtype=np.float64)
        A8_gp = np.empty((lint, 4, 4, 4, 4), dtype=np.float64)

        for ipt in range(lint):
            B = Bm[ipt]
            Fgp = eleF[e, ipt]
            A6_gp[ipt] = neo_hookean_A6(Fgp[0], Fgp[1], Fgp[2], Fgp[3], E_simped, nu)
            A8_gp[ipt] = neo_hookean_A8(Fgp[0], Fgp[1], Fgp[2], Fgp[3], E_simped, nu)

            for r in range(4):
                s0 = 0.0
                for a in range(8):
                    s0 += B[r, a] * ue[a]
                Bue_gp[ipt, r] = s0

            for k in range(m):
                gk = dg * dxf_dxi[k]
                for r in range(4):
                    s1 = 0.0
                    for a in range(8):
                        s1 += B[r, a] * due[a, k]
                    Bdu_gp[ipt, k, r] = s1
                    dF_gp[ipt, k, r] = gk * Bue_gp[ipt, r] + gamma * s1

            for p in range(n_pairs):
                for r in range(4):
                    s2 = 0.0
                    sm = 0.0
                    for a in range(8):
                        s2 += B[r, a] * d2ue[a, p]
                        sm += B[r, a] * mue[a, p]
                    Bd2u_gp[ipt, p, r] = s2
                    Bmu_gp[ipt, p, r] = sm

        # --- Step 5: Accumulate (dR_kl/du0, dR_kl/du_i, dR_kl/dxPhys) over upper-triangle pairs (k, l) ---
        acc_du0 = np.zeros(8, dtype=np.float64)
        acc_dui = np.zeros((8, m), dtype=np.float64)
        acc_dxf = 0.0

        pair = 0
        for k in range(m):
            dxk = dxf_dxi[k]
            dxkr = d2xf_dxidxf[k]
            gk = dg * dxk
            gkr = d2g * dxk + dg * dxkr
            ak = a_k_s[k]
            akr = a_krho_s[k]
            bk = b_k_s[k]
            ck = c_k[k]
            ckr = c_krho[k]
            hk = h1 * dxk
            hkr = h2 * dxk + h1 * dxkr

            for l in range(k, m):
                dxl = dxf_dxi[l]
                dxlr = d2xf_dxidxf[l]
                dxkl = d2xf_dxi2[k, l]
                dxklr = d3xf_dxi2dxf[k, l]

                gl = dg * dxl
                glr = d2g * dxl + dg * dxlr
                gkl = d2g * dxk * dxl + dg * dxkl
                gklr = d3g * dxk * dxl + d2g * (dxkr * dxl + dxk * dxlr + dxkl) + dg * dxklr

                al = a_k_s[l]
                alr = a_krho_s[l]
                bl = b_k_s[l]
                cl = c_k[l]
                clr = c_krho[l]
                hl = h1 * dxl
                hlr = h2 * dxl + h1 * dxlr

                # Sub-step 5a: Pair-wise scalar coefficients for linear & nonlinear energies
                hkl = h2 * dxk * dxl + h1 * dxkl
                hklr = h3 * dxk * dxl + h2 * (dxkr * dxl + dxk * dxlr + dxkl) + h1 * dxklr
                c_kl = (
                    d2EL_dxi2[k, l] * h0
                    + dEL_dxi[k] * hl
                    + dEL_dxi[l] * hk
                    + E_simpedL * hkl
                )
                c_klr = (
                    d3EL_dxi2dxf[k, l] * h0
                    + d2EL_dxi2[k, l] * h1
                    + d2EL_dxidxf[k] * hl + dEL_dxi[k] * hlr
                    + d2EL_dxidxf[l] * hk + dEL_dxi[l] * hkr
                    + dEL_dxf * hkl + E_simpedL * hklr
                )

                a_kl_s = (
                    gkl
                    + (gk * dE_dxi[l] + gl * dE_dxi[k] + gamma * d2E_dxi2[k, l]) * inv_Es
                )
                b_kl_s = gamma * gkl
                a_klr_s = (
                    gklr
                    + (
                        gkl * dE_dxf
                        + gkr * dE_dxi[l] + gk * d2E_dxidxf[l]
                        + glr * dE_dxi[k] + gl * d2E_dxidxf[k]
                        + dg * d2E_dxi2[k, l] + gamma * d3E_dxi2dxf[k, l]
                    ) * inv_Es
                )

                # Sub-step 5b: Linear energy contributions (exact Table A1 / Eqs. A13, A16, A17)
                # 1) dRkl_dxf_mukl (linear): mue^T @ (c_klr*kl_u0 + ckr*kl_u1[l] + clr*kl_u1[k] + c_rho*kl_u2[pair])
                lin_dxf = 0.0
                for a in range(8):
                    mu_a = mue[a, pair]
                    lin_dxf += mu_a * (
                        c_klr * kl_u0[a]
                        + ckr * kl_u1[a, l]
                        + clr * kl_u1[a, k]
                        + c_rho * kl_u2[a, pair]
                    )
                    # 2) dRkl_du0_mukl (linear): c_kl * kl_mu[pair]
                    acc_du0[a] += c_kl * kl_mu[a, pair]
                    # 3) dRkl_dui_mukl (linear): i==k gets cl*kl_mu, i==l gets ck*kl_mu
                    acc_dui[a, k] += cl * kl_mu[a, pair]
                    acc_dui[a, l] += ck * kl_mu[a, pair]
                acc_dxf += lin_dxf

                # Sub-step 5c: Nonlinear hyperelastic contractions over Gauss points
                coef_k1_du0 = a_kl_s * gamma + ak * gl + al * gk + b_kl_s
                coef_k1_uk = al * gamma + bl
                coef_k1_ul = ak * gamma + bk

                for ipt in range(lint):
                    B = Bm[ipt]
                    dv = dvol[ipt]
                    Pt = eleP[e, ipt]
                    At = eleA[e, ipt]
                    A6 = A6_gp[ipt]
                    A8 = A8_gp[ipt]

                    Bue = Bue_gp[ipt]
                    Bduk = Bdu_gp[ipt, k]
                    Bdul = Bdu_gp[ipt, l]
                    Bd2u = Bd2u_gp[ipt, pair]
                    Bmu = Bmu_gp[ipt, pair]
                    vk = dF_gp[ipt, k]   # B @ v_k
                    vl = dF_gp[ipt, l]   # B @ v_l

                    # Build perturbed deformation-gradient derivatives: B @ v_kl, v_krho, v_lrho, v_klrho
                    vkl = np.empty(4, dtype=np.float64)
                    vkr = np.empty(4, dtype=np.float64)
                    vlr = np.empty(4, dtype=np.float64)
                    vklr = np.empty(4, dtype=np.float64)
                    for r in range(4):
                        vkl[r] = gkl * Bue[r] + gk * Bdul[r] + gl * Bduk[r] + gamma * Bd2u[r]
                        vkr[r] = gkr * Bue[r] + dg * Bduk[r]
                        vlr[r] = glr * Bue[r] + dg * Bdul[r]
                        vklr[r] = gklr * Bue[r] + gkr * Bdul[r] + glr * Bduk[r] + dg * Bd2u[r]

                    # Contract adjoint gradient Bmu with A4, A6, and A8 tensors
                    At_Bmu = np.zeros(4, dtype=np.float64)
                    for s in range(4):
                        acc = 0.0
                        for r in range(4):
                            acc += Bmu[r] * At[r, s]
                        At_Bmu[s] = acc

                    M6 = np.zeros((4, 4), dtype=np.float64)
                    for s in range(4):
                        for t in range(4):
                            acc = 0.0
                            for r in range(4):
                                acc += Bmu[r] * A6[r, s, t]
                            M6[s, t] = acc

                    w8 = np.zeros(4, dtype=np.float64)
                    for q in range(4):
                        acc = 0.0
                        for r in range(4):
                            bm_r = Bmu[r]
                            for s in range(4):
                                vks = bm_r * vk[s]
                                for t in range(4):
                                    acc += vks * vl[t] * A8[r, s, t, q]
                        w8[q] = acc

                    # --- 1) dRkl_dxf_mukl (Eq. A13) ---
                    # Term 1: a_klr_s * (Bmu . Pt) + gamma * dg * (w8 . Bue)
                    dxf_gp = 0.0
                    for r in range(4):
                        dxf_gp += a_klr_s * Bmu[r] * Pt[r] + gamma * dg * w8[r] * Bue[r]

                    # Term 2: At_Bmu . (a_kl_s*dg*Bue + akr*vl + ak*vlr + alr*vk + al*vkr + a_rho_s*vkl + gamma*vklr)
                    for s in range(4):
                        v_lin = (
                            a_kl_s * dg * Bue[s]
                            + akr * vl[s] + ak * vlr[s]
                            + alr * vk[s] + al * vkr[s]
                            + a_rho_s * vkl[s] + gamma * vklr[s]
                        )
                        dxf_gp += At_Bmu[s] * v_lin

                    # Term 3: M6 : { ak*dg*(Bue x vl) + al*dg*(Bue x vk) + a_rho_s*(vk x vl)
                    #                + gamma*(vlr x vk + vkr x vl + dg*(Bue x vkl)) }
                    for s in range(4):
                        for t in range(4):
                            tens = (
                                ak * dg * Bue[s] * vl[t]
                                + al * dg * Bue[s] * vk[t]
                                + a_rho_s * vk[s] * vl[t]
                                + gamma * (vlr[s] * vk[t] + vkr[s] * vl[t] + dg * Bue[s] * vkl[t])
                            )
                            dxf_gp += M6[s, t] * tens

                    acc_dxf += dv * dxf_gp

                    # --- 2) dRkl_du0_mukl (Eq. A16 with dF/du0 = gamma * B -> b0 = gamma^2) ---
                    # dRkl_du0^T @ mu = sum_ipt dv * B^T @ ( coef_k1_du0 * At_Bmu + M6 @ v_comb + gamma^2 * w8 )
                    g2 = gamma * gamma
                    v_comb = np.empty(4, dtype=np.float64)
                    for s in range(4):
                        v_comb[s] = coef_k1_ul * vl[s] + coef_k1_uk * vk[s] + g2 * vkl[s]

                    rhs_du0 = np.empty(4, dtype=np.float64)
                    for t in range(4):
                        m6_v = 0.0
                        for s in range(4):
                            m6_v += M6[s, t] * v_comb[s]
                        rhs_du0[t] = coef_k1_du0 * At_Bmu[t] + m6_v + g2 * w8[t]

                    for a in range(8):
                        acc = 0.0
                        for t in range(4):
                            acc += B[t, a] * rhs_du0[t]
                        acc_du0[a] += dv * acc

                    # --- 3) dRkl_dui_mukl (Eq. A17 with dF/du_i = gamma * B -> b0 = gamma^2) ---
                    # For i == k: (al*gamma + bl)*At_Bmu + gamma^2 * (M6^T @ vl)
                    # For i == l: (ak*gamma + bk)*At_Bmu + gamma^2 * (M6^T @ vk)
                    rhs_uk = np.empty(4, dtype=np.float64)
                    rhs_ul = np.empty(4, dtype=np.float64)
                    for t in range(4):
                        m6_vl = 0.0
                        m6_vk = 0.0
                        for s in range(4):
                            m6_vl += M6[s, t] * vl[s]
                            m6_vk += M6[s, t] * vk[s]
                        rhs_uk[t] = coef_k1_uk * At_Bmu[t] + g2 * m6_vl
                        rhs_ul[t] = coef_k1_ul * At_Bmu[t] + g2 * m6_vk

                    for a in range(8):
                        sk_a = 0.0
                        sl_a = 0.0
                        for t in range(4):
                            sk_a += B[t, a] * rhs_uk[t]
                            sl_a += B[t, a] * rhs_ul[t]
                        acc_dui[a, k] += dv * sk_a
                        acc_dui[a, l] += dv * sl_a

                pair += 1

        # --- Step 6: Store element totals into global output arrays ---
        for a in range(8):
            dRkl_du0_ele[e, a] = acc_du0[a]
            for k in range(m):
                dRkl_dui_ele[e, a, k] = acc_dui[a, k]
        dRkl_dxf_ele[e] = acc_dxf

    return dRkl_du0_ele, dRkl_dui_ele, dRkl_dxf_ele


@njit(parallel=True, cache=True)
def assemble_adjoint_uq2_kernel(
    u0: np.ndarray,
    du_dxi: np.ndarray,    # (ndof, m)
    lambdak: np.ndarray,   # (ndof, m)
    lm: np.ndarray,
    xPhys: np.ndarray,
    xopt: np.ndarray,
    c_vec: np.ndarray,
    E0_vec: np.ndarray,
    E_min: float,
    dminL: float,
    nu: float,
    pE: float,
    pEL: float,
    interp_flag: bool,
    beta0: float,
    Bm: np.ndarray,
    dvol: np.ndarray,
    Ktl_ele: np.ndarray,
    eleF: np.ndarray,
    eleP: np.ndarray,
    eleA: np.ndarray,
    m1: int,
    m2: int,
    m3: int,
    flg_mat: bool,
    flg_geo: bool,
    proj_active: bool,
    mat_sqrt_lam_V: np.ndarray,
    mat_sig: float,
    geo_sqrt_lam_V: np.ndarray,
    geo_eta0: np.ndarray,
    geo_lb: float,
    geo_ub: float,
    beta_proj: float,
):
    """Compute element contributions from 1st-order residual ``R_k^[1]`` contracted with ``lambda_k`` (Eqs. A9, A11):
        - ``dRk_du0_ele`` : (nele, 8) -> RHS feed into 0th-order adjoint equation (lambda_0)
        - ``dRk_dxf_ele`` : (nele,)   -> Direct design sensitivity contribution w.r.t. xPhys
    """
    nele = lm.shape[0]
    lint = Bm.shape[0]
    m = m1 + m2 + m3

    dRk_du0_ele = np.zeros((nele, 8), dtype=np.float64)
    dRk_dxf_ele = np.zeros(nele, dtype=np.float64)

    for e in prange(nele):
        # --- Step 1: Element scalar values & 1st-order xi / mixed (xi, xPhys) derivatives ---
        (
            E_simped,
            E_simpedL,
            gamma,
            dg,
            d2g,
            _,
            dE_dxf,
            dEL_dxf,
            dxf_dxi,
            d2xf_dxidxf,
            _,
            _,
            dE_dxi,
            dEL_dxi,
            d2E_dxidxf,
            d2EL_dxidxf,
            _,
            _,
            _,
            _,
        ) = compute_element_scalar_derivs_full(
            e, xPhys[e], xopt[e], c_vec[e], E0_vec[e], E_min, dminL,
            pE, pEL, interp_flag, beta0, m1, m2, m3,
            flg_mat, flg_geo, proj_active,
            mat_sqrt_lam_V, mat_sig, geo_sqrt_lam_V, geo_eta0,
            geo_lb, geo_ub, beta_proj,
        )

        # --- Step 2: Gather element state vectors (u0, du_dxi) & 1st-order adjoints lambdak ---
        ue = np.empty(8, dtype=np.float64)
        due = np.empty((8, m), dtype=np.float64)
        le = np.empty((8, m), dtype=np.float64)
        for a in range(8):
            dof = lm[e, a]
            ue[a] = u0[dof]
            for k in range(m):
                due[a, k] = du_dxi[dof, k]
                le[a, k] = lambdak[dof, k]

        # Precompute linear stiffness products Ktl @ (ue, due, le)
        kl_u0 = np.zeros(8, dtype=np.float64)
        kl_u1 = np.zeros((8, m), dtype=np.float64)
        kl_lam = np.zeros((8, m), dtype=np.float64)
        for a in range(8):
            s0 = 0.0
            for b in range(8):
                s0 += Ktl_ele[a, b] * ue[b]
            kl_u0[a] = s0
            for k in range(m):
                s1 = 0.0
                sl = 0.0
                for b in range(8):
                    s1 += Ktl_ele[a, b] * due[b, k]
                    sl += Ktl_ele[a, b] * le[b, k]
                kl_u1[a, k] = s1
                kl_lam[a, k] = sl

        # --- Step 3: Precompute scalar helpers & Gauss-point gradients / A6 tensor ---
        h0 = 1.0 - gamma * gamma
        h1 = -2.0 * gamma * dg
        h2 = -2.0 * (dg * dg + gamma * d2g)
        c_rho = dEL_dxf * h0 + E_simpedL * h1
        inv_Es = 1.0 / E_simped
        b_rho_s = 2.0 * gamma * dg + gamma * gamma * dE_dxf * inv_Es

        Bue_gp = np.zeros((lint, 4), dtype=np.float64)
        Bdu_gp = np.zeros((lint, m, 4), dtype=np.float64)
        Blam_gp = np.zeros((lint, m, 4), dtype=np.float64)
        A6_gp = np.empty((lint, 4, 4, 4), dtype=np.float64)

        for ipt in range(lint):
            B = Bm[ipt]
            Fgp = eleF[e, ipt]
            A6_gp[ipt] = neo_hookean_A6(Fgp[0], Fgp[1], Fgp[2], Fgp[3], E_simped, nu)
            for r in range(4):
                s0 = 0.0
                for a in range(8):
                    s0 += B[r, a] * ue[a]
                Bue_gp[ipt, r] = s0
            for k in range(m):
                for r in range(4):
                    s1 = 0.0
                    sl = 0.0
                    for a in range(8):
                        s1 += B[r, a] * due[a, k]
                        sl += B[r, a] * le[a, k]
                    Bdu_gp[ipt, k, r] = s1
                    Blam_gp[ipt, k, r] = sl

        # --- Step 4: Accumulate (dR_k/du0, dR_k/dxPhys) summed over all random variables k = 0..m-1 ---
        acc_du0 = np.zeros(8, dtype=np.float64)
        acc_dxf = 0.0

        for k in range(m):
            dxk = dxf_dxi[k]
            dxkr = d2xf_dxidxf[k]
            gk = dg * dxk
            gkr = d2g * dxk + dg * dxkr

            hk = h1 * dxk
            hkr = h2 * dxk + h1 * dxkr
            c_k = dEL_dxi[k] * h0 + E_simpedL * hk
            c_kr = d2EL_dxidxf[k] * h0 + dEL_dxi[k] * h1 + dEL_dxf * hk + E_simpedL * hkr

            a_k_s = gk + gamma * dE_dxi[k] * inv_Es
            a_kr_s = gkr + (dg * dE_dxi[k] + gk * dE_dxf + gamma * d2E_dxidxf[k]) * inv_Es
            b_k_s = gamma * gk
            b_kr_s = (
                dg * gk + gamma * gkr + gamma * gk * dE_dxf * inv_Es
            )

            # Sub-step 4a: Linear energy terms
            for a in range(8):
                acc_dxf += le[a, k] * (c_kr * kl_u0[a] + c_rho * kl_u1[a, k])
                acc_du0[a] += c_k * kl_lam[a, k]

            # Sub-step 4b: Nonlinear hyperelastic terms over Gauss points (Paper Eqs. A9 & A11)
            coef_k1_du0 = gamma * a_k_s + b_k_s
            for ipt in range(lint):
                B = Bm[ipt]
                dv = dvol[ipt]
                Pt = eleP[e, ipt]
                At = eleA[e, ipt]
                A6 = A6_gp[ipt]
                Bue = Bue_gp[ipt]
                Bduk = Bdu_gp[ipt, k]
                Blam = Blam_gp[ipt, k]

                vk = np.empty(4, dtype=np.float64)
                for r in range(4):
                    vk[r] = gk * Bue[r] + gamma * Bduk[r]

                At_Blam = np.zeros(4, dtype=np.float64)
                for s in range(4):
                    acc = 0.0
                    for r in range(4):
                        acc += Blam[r] * At[r, s]
                    At_Blam[s] = acc

                M6 = np.zeros((4, 4), dtype=np.float64)
                for s in range(4):
                    for t in range(4):
                        acc = 0.0
                        for r in range(4):
                            acc += Blam[r] * A6[r, s, t]
                        M6[s, t] = acc

                # Paper Eq. A9: dRk_dxf_lambdak (direct design derivative contribution)
                dxf_gp = 0.0
                for r in range(4):
                    dxf_gp += a_kr_s * Blam[r] * Pt[r]
                    dxf_gp += At_Blam[r] * ((a_k_s * dg + b_kr_s) * Bue[r] + b_rho_s * Bduk[r])
                for s in range(4):
                    for t in range(4):
                        dxf_gp += M6[s, t] * (
                            b_k_s * dg * Bue[s] * Bue[t]
                            + gamma * gamma * dg * Bue[s] * Bduk[t]
                        )
                acc_dxf += dv * dxf_gp

                # Paper Eq. A11: dRk_du0_lambdak (RHS feed for 0th-order adjoint lambda_0)
                rhs_du0 = np.empty(4, dtype=np.float64)
                for t in range(4):
                    m6_vk = 0.0
                    for s in range(4):
                        m6_vk += M6[s, t] * vk[s]
                    rhs_du0[t] = coef_k1_du0 * At_Blam[t] + gamma * gamma * m6_vk

                for a in range(8):
                    acc = 0.0
                    for t in range(4):
                        acc += B[t, a] * rhs_du0[t]
                    acc_du0[a] += dv * acc

        # --- Step 5: Store element totals into global output arrays ---
        for a in range(8):
            dRk_du0_ele[e, a] = acc_du0[a]
        dRk_dxf_ele[e] = acc_dxf

    return dRk_du0_ele, dRk_dxf_ele


# =============================================================================
# === 8. GLOBAL SCATTER-ADD ASSEMBLY HELPERS ===
# =============================================================================

@njit(cache=True)
def scatter_add_1d(lm: np.ndarray, ele_vecs: np.ndarray, ndof: int) -> np.ndarray:
    """Assemble (nele, 8) element vectors into a global (ndof,) vector using DOF map ``lm``."""
    out = np.zeros(ndof, dtype=np.float64)
    nele = lm.shape[0]
    for e in range(nele):
        for a in range(8):
            out[lm[e, a]] += ele_vecs[e, a]
    return out


@njit(cache=True)
def scatter_add_2d(lm: np.ndarray, ele_mats: np.ndarray, ndof: int) -> np.ndarray:
    """Assemble (nele, 8, ncols) multi-column element matrices into a global (ndof, ncols) matrix."""
    ncols = ele_mats.shape[2]
    out = np.zeros((ndof, ncols), dtype=np.float64)
    nele = lm.shape[0]
    for e in range(nele):
        for a in range(8):
            dof = lm[e, a]
            for c in range(ncols):
                out[dof, c] += ele_mats[e, a, c]
    return out
