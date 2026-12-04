"""2D Q4 finite element shape functions, Gauss quadrature, and reference matrices.

Matches MATLAB ``get_element_data_topopt.m``. All 2D gradient/stress tensors follow
the column-major 4-component ordering [11, 21, 12, 22] = [du_x/dx, du_y/dx, du_x/dy, du_y/dy],
which aligns directly with the vectorized constitutive kernels in ``rto.kernels``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


# =============================================================================
# === 1. PRECOMPUTED Q4 REFERENCE ELEMENT DATA ===
# =============================================================================

@dataclass
class ElementData:
    """Precomputed Q4 reference element matrices (matching ``get_element_data_topopt.m``).

    On a uniform structured rectangular mesh, all elements share identical geometry,
    so these reference operators (``Bm``, ``dvol``, ``Ktl_ele``) are computed once
    and reused across all ``nele`` elements during assembly and adjoint solves.
    """

    lint: int               # Total number of Gauss integration points (1, 4, or 9)
    shp: np.ndarray         # (3, 4, lint) shape function table: [dN/dx, dN/dy, N] at each Gauss point
    Bm: np.ndarray          # (lint, 4, 8) full displacement gradient operator: grad(u) = Bm @ u_e in [11, 21, 12, 22] order
    BmL: np.ndarray         # (lint, 4, 8) symmetric small-strain operator: sym(grad(u)) = BmL @ u_e for linear energy
    jac: np.ndarray         # (lint,) element area measure det(J) * w_g [mm^2] per Gauss point
    dvol: np.ndarray        # (lint,) element volume measure thickness * det(J) * w_g [mm^3] per Gauss point
    CL: np.ndarray          # (4, 4) unit-E plane-strain linear elasticity tensor in [11, 21, 12, 22] order
    Ktl_ele: np.ndarray     # (8, 8) unit-E small-strain linear stiffness matrix integral(BmL^T CL BmL dV)
    vol_ele: float          # Total reference element volume sum(dvol) [mm^3]


# =============================================================================
# === 2. GAUSS-LEGENDRE QUADRATURE RULES (2D PARENT SQUARE [-1, 1]^2) ===
# =============================================================================

def gauss_points_2d(intp: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Return 2D Gauss-Legendre quadrature points (lint, 2) and weights (lint,).

    Args:
        intp: Integration order per coordinate direction:
            1 -> 1x1 reduced integration (1 point)
            2 -> 2x2 standard full Q4 integration (4 points, default)
            3 -> 3x3 higher-order integration (9 points)
    """
    # --- 1x1 reduced quadrature (center point, weight 4) ---
    if intp == 1:
        pts = np.array([[0.0, 0.0]], dtype=np.float64)
        wts = np.array([4.0], dtype=np.float64)
        return pts, wts

    # --- 2x2 standard full Q4 quadrature (4 symmetric points at +/-1/sqrt(3)) ---
    if intp == 2:
        g = np.sqrt(1.0 / 3.0)
        pts = np.array(
            [[-g, -g], [g, -g], [g, g], [-g, g]], dtype=np.float64
        )
        wts = np.ones(4, dtype=np.float64)
        return pts, wts

    # --- 3x3 tensor-product quadrature (9 points at +/-sqrt(3/5), 0) ---
    if intp == 3:
        g = np.sqrt(0.6)
        lr = np.array([-1, 1, 1, -1, 0, 1, 0, -1, 0], dtype=np.float64)
        lz = np.array([-1, -1, 1, 1, -1, 0, 1, 0, 0], dtype=np.float64)
        lw = np.array([25, 25, 25, 25, 40, 40, 40, 40, 64], dtype=np.float64) / 81.0
        pts = np.column_stack([g * lr, g * lz])
        return pts, lw
    raise ValueError(f"Unsupported quadrature order intp={intp}")


# =============================================================================
# === 3. BILINEAR Q4 SHAPE FUNCTIONS & ISOPARAMETRIC JACOBIAN ===
# =============================================================================

def q4_shape_functions(xi: float, eta: float, xl: np.ndarray) -> Tuple[np.ndarray, float]:
    """Compute Q4 bilinear shape functions and global spatial derivatives at (xi, eta).

    Args:
        xi, eta: Parent element natural coordinates in [-1, 1].
        xl: (4, 2) element nodal coordinates [[x1, y1], ..., [x4, y4]] in CCW order.

    Returns:
        shp: (3, 4) array where shp[0] = dN/dx, shp[1] = dN/dy, shp[2] = N.
        xsj: Determinant det(J) of the isoparametric mapping Jacobian.
    """
    # --- Step 1: Bilinear parent shape functions N_a(xi, eta) and natural derivatives ---
    sm = 0.5 * (1.0 - xi)
    sp = 0.5 * (1.0 + xi)
    tm = 0.5 * (1.0 - eta)
    tp = 0.5 * (1.0 + eta)

    N = np.array([sm * tm, sp * tm, sp * tp, sm * tp], dtype=np.float64)
    dN_dxi = np.array([-0.5 * tm, 0.5 * tm, 0.5 * tp, -0.5 * tp], dtype=np.float64)
    dN_deta = np.array([-0.5 * sm, -0.5 * sp, 0.5 * sp, 0.5 * sm], dtype=np.float64)

    # --- Step 2: Isoparametric Jacobian J = d(x, y)/d(xi, eta) and determinant det(J) ---
    # Jacobian J = [dx/dxi, dy/dxi; dx/deta, dy/deta]
    J00 = np.dot(dN_dxi, xl[:, 0])
    J01 = np.dot(dN_dxi, xl[:, 1])
    J10 = np.dot(dN_deta, xl[:, 0])
    J11 = np.dot(dN_deta, xl[:, 1])
    xsj = J00 * J11 - J01 * J10

    # --- Step 3: Push-forward derivatives to physical coordinates via J^{-1} ---
    inv_det = 1.0 / xsj
    dN_dx = (J11 * dN_dxi - J01 * dN_deta) * inv_det
    dN_dy = (-J10 * dN_dxi + J00 * dN_deta) * inv_det

    shp = np.vstack([dN_dx, dN_dy, N])
    return shp, float(xsj)


# =============================================================================
# === 4. UNIT-E PLANE-STRAIN LINEAR ELASTICITY TENSOR ===
# =============================================================================

def compute_unit_linear_CL(nu: float) -> np.ndarray:
    """Compute 4x4 plane-strain linear elasticity tensor for unit E=1 in [11, 21, 12, 22] order.

    Matches ``get_element_data_topopt.m``:
        C = 3*kb*P_vol + 2*mu*P_dev^s restricted to 2D components [11, 21, 12, 22],
    so that scaling by ``E_simpedL`` yields the stabilizing linear-energy tangent.
    """
    # Unit-modulus bulk modulus kb and shear modulus mu (with E = 1.0)
    kb = 1.0 / (3.0 * (1.0 - 2.0 * nu))
    mu = 1.0 / (2.0 * (1.0 + nu))
    lam_plus_2mu = kb + (4.0 / 3.0) * mu
    lam = kb - (2.0 / 3.0) * mu

    # Assemble 4x4 constitutive matrix acting on [eps_11, eps_21, eps_12, eps_22]
    CL = np.array(
        [
            [lam_plus_2mu, 0.0, 0.0, lam],
            [0.0, mu, mu, 0.0],
            [0.0, mu, mu, 0.0],
            [lam, 0.0, 0.0, lam_plus_2mu],
        ],
        dtype=np.float64,
    )
    return CL


# =============================================================================
# === 5. REFERENCE ELEMENT OPERATOR BUILDER ===
# =============================================================================

def build_element_data(xl: np.ndarray, thickness: float, nu: float, intp: int = 2) -> ElementData:
    """Precompute Q4 element matrices (Bm, BmL, dvol, Ktl_ele) for a reference element ``xl`` (4, 2)."""
    # --- Step 1: Initialize quadrature points and output arrays ---
    pts, wts = gauss_points_2d(intp)
    lint = len(wts)
    shp = np.zeros((3, 4, lint), dtype=np.float64)
    Bm = np.zeros((lint, 4, 8), dtype=np.float64)
    BmL = np.zeros((lint, 4, 8), dtype=np.float64)
    jac = np.zeros(lint, dtype=np.float64)

    CL = compute_unit_linear_CL(nu)
    Ktl = np.zeros((8, 8), dtype=np.float64)

    # --- Step 2: Loop over Gauss points to assemble Bm, BmL, and linear stiffness Ktl ---
    for ipt in range(lint):
        s_ipt, xsj = q4_shape_functions(pts[ipt, 0], pts[ipt, 1], xl)
        shp[:, :, ipt] = s_ipt
        jac[ipt] = xsj * wts[ipt]

        # Full displacement gradient operator Bm: [du_x/dx, du_y/dx, du_x/dy, du_y/dy]^T = Bm @ u_e
        B = np.zeros((4, 8), dtype=np.float64)
        for a in range(4):
            B[0, 2 * a] = s_ipt[0, a]      # du_x/dx
            B[1, 2 * a + 1] = s_ipt[0, a]  # du_y/dx
            B[2, 2 * a] = s_ipt[1, a]      # du_x/dy
            B[3, 2 * a + 1] = s_ipt[1, a]  # du_y/dy
        Bm[ipt] = B

        # Symmetric small-strain operator BmL: eps_12 = eps_21 = 0.5 * (du_x/dy + du_y/dx)
        BL = B.copy()
        shear = 0.5 * (B[1, :] + B[2, :])
        BL[1, :] = shear
        BL[2, :] = shear
        BmL[ipt] = BL

        # Accumulate unit-E small-strain element stiffness Ktl = int(BmL^T CL BmL dV)
        dvol_i = thickness * jac[ipt]
        Ktl += dvol_i * (BL.T @ CL @ BL)

    # --- Step 3: Package volume weights and reference matrices ---
    dvol = thickness * jac
    vol_ele = float(np.sum(dvol))
    return ElementData(
        lint=lint,
        shp=shp,
        Bm=Bm,
        BmL=BmL,
        jac=jac,
        dvol=dvol,
        CL=CL,
        Ktl_ele=Ktl,
        vol_ele=vol_ele,
    )
