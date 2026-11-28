"""2D Q4 finite element shape functions, quadrature, and reference matrices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class ElementData:
    """Precomputed Q4 reference element matrices (matching get_element_data_topopt.m)."""

    lint: int               # Number of Gauss points (4 for 2x2)
    shp: np.ndarray         # (3, 4, lint) [dN/dx, dN/dy, N]
    Bm: np.ndarray          # (lint, 4, 8) displacement gradient operator
    BmL: np.ndarray         # (lint, 4, 8) symmetric small-strain gradient operator
    jac: np.ndarray         # (lint,) Jacobian * weight
    dvol: np.ndarray        # (lint,) thickness * jac
    CL: np.ndarray          # (4, 4) unit-E plane strain linear elasticity tensor
    Ktl_ele: np.ndarray     # (8, 8) unit-E linear stiffness matrix
    vol_ele: float          # Element volume (area * thickness)


def gauss_points_2d(intp: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Return 2D Gauss quadrature points (lint, 2) and weights (lint,)."""
    if intp == 1:
        pts = np.array([[0.0, 0.0]], dtype=np.float64)
        wts = np.array([4.0], dtype=np.float64)
        return pts, wts
    if intp == 2:
        g = np.sqrt(1.0 / 3.0)
        pts = np.array(
            [[-g, -g], [g, -g], [g, g], [-g, g]], dtype=np.float64
        )
        wts = np.ones(4, dtype=np.float64)
        return pts, wts
    if intp == 3:
        g = np.sqrt(0.6)
        lr = np.array([-1, 1, 1, -1, 0, 1, 0, -1, 0], dtype=np.float64)
        lz = np.array([-1, -1, 1, 1, -1, 0, 1, 0, 0], dtype=np.float64)
        lw = np.array([25, 25, 25, 25, 40, 40, 40, 40, 64], dtype=np.float64) / 81.0
        pts = np.column_stack([g * lr, g * lz])
        return pts, lw
    raise ValueError(f"Unsupported quadrature order intp={intp}")


def q4_shape_functions(xi: float, eta: float, xl: np.ndarray) -> Tuple[np.ndarray, float]:
    """Compute Q4 shape functions and global derivatives at natural coords (xi, eta).

    Args:
        xi, eta: Natural coordinates in [-1, 1].
        xl: (4, 2) nodal coordinates [[x1, y1], ..., [x4, y4]].

    Returns:
        shp: (3, 4) where shp[0] = dN/dx, shp[1] = dN/dy, shp[2] = N.
        xsj: Determinant of the Jacobian matrix.
    """
    sm = 0.5 * (1.0 - xi)
    sp = 0.5 * (1.0 + xi)
    tm = 0.5 * (1.0 - eta)
    tp = 0.5 * (1.0 + eta)

    N = np.array([sm * tm, sp * tm, sp * tp, sm * tp], dtype=np.float64)
    dN_dxi = np.array([-0.5 * tm, 0.5 * tm, 0.5 * tp, -0.5 * tp], dtype=np.float64)
    dN_deta = np.array([-0.5 * sm, -0.5 * sp, 0.5 * sp, 0.5 * sm], dtype=np.float64)

    # Jacobian J = [dx/dxi, dy/dxi; dx/deta, dy/deta]
    J00 = np.dot(dN_dxi, xl[:, 0])
    J01 = np.dot(dN_dxi, xl[:, 1])
    J10 = np.dot(dN_deta, xl[:, 0])
    J11 = np.dot(dN_deta, xl[:, 1])
    xsj = J00 * J11 - J01 * J10

    inv_det = 1.0 / xsj
    dN_dx = (J11 * dN_dxi - J01 * dN_deta) * inv_det
    dN_dy = (-J10 * dN_dxi + J00 * dN_deta) * inv_det

    shp = np.vstack([dN_dx, dN_dy, N])
    return shp, float(xsj)


def compute_unit_linear_CL(nu: float) -> np.ndarray:
    """Compute 4x4 plane-strain linear elasticity tensor for unit E in [11, 21, 12, 22] order.

    Matches get_element_data_topopt.m:
        C = 3*kb*P_vol + 2*mu*P_dev^s restricted to 2D components [11, 21, 12, 22].
    """
    kb = 1.0 / (3.0 * (1.0 - 2.0 * nu))
    mu = 1.0 / (2.0 * (1.0 + nu))
    lam_plus_2mu = kb + (4.0 / 3.0) * mu
    lam = kb - (2.0 / 3.0) * mu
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


def build_element_data(xl: np.ndarray, thickness: float, nu: float, intp: int = 2) -> ElementData:
    """Precompute Q4 element matrices for a reference element with coordinates xl (4, 2)."""
    pts, wts = gauss_points_2d(intp)
    lint = len(wts)
    shp = np.zeros((3, 4, lint), dtype=np.float64)
    Bm = np.zeros((lint, 4, 8), dtype=np.float64)
    BmL = np.zeros((lint, 4, 8), dtype=np.float64)
    jac = np.zeros(lint, dtype=np.float64)

    CL = compute_unit_linear_CL(nu)
    Ktl = np.zeros((8, 8), dtype=np.float64)

    for ipt in range(lint):
        s_ipt, xsj = q4_shape_functions(pts[ipt, 0], pts[ipt, 1], xl)
        shp[:, :, ipt] = s_ipt
        jac[ipt] = xsj * wts[ipt]

        B = np.zeros((4, 8), dtype=np.float64)
        for a in range(4):
            B[0, 2 * a] = s_ipt[0, a]      # du_x/dx
            B[1, 2 * a + 1] = s_ipt[0, a]  # du_y/dx
            B[2, 2 * a] = s_ipt[1, a]      # du_x/dy
            B[3, 2 * a + 1] = s_ipt[1, a]  # du_y/dy
        Bm[ipt] = B

        BL = B.copy()
        shear = 0.5 * (B[1, :] + B[2, :])
        BL[1, :] = shear
        BL[2, :] = shear
        BmL[ipt] = BL

        dvol_i = thickness * jac[ipt]
        Ktl += dvol_i * (BL.T @ CL @ BL)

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
