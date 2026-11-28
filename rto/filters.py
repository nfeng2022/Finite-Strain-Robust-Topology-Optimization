"""Density filter, Heaviside projection, and geometrical symmetry operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


def build_density_filter(
    centroids: np.ndarray,
    radius: float,
    filter_type: str = "hat",
    active_elements: Optional[np.ndarray] = None,
) -> sparse.csr_matrix:
    """Build sparse row-normalized density filter matrix H (nele x nele) using cKDTree.

    Matches get_neighbor_list.m (linear hat kernel w_pq = max(r - ||X_p - X_q||, 0)).
    """
    nele = centroids.shape[0]
    if radius <= 0.0:
        return sparse.eye(nele, format="csr", dtype=np.float64)

    if active_elements is not None:
        active_idx = np.asarray(active_elements, dtype=np.int32)
        sub_c = centroids[active_idx]
        tree = cKDTree(sub_c)
        pairs = tree.query_pairs(r=radius, output_type="ndarray")
        # Include self-pairs and symmetric pairs
        i_local = np.concatenate([np.arange(len(active_idx)), pairs[:, 0], pairs[:, 1]])
        j_local = np.concatenate([np.arange(len(active_idx)), pairs[:, 1], pairs[:, 0]])
        dists = np.linalg.norm(sub_c[i_local] - sub_c[j_local], axis=1)
        wts = np.maximum(radius - dists, 0.0)
        rows = active_idx[i_local]
        cols = active_idx[j_local]

        # Fixed (non-active) elements get identity rows
        mask_active = np.zeros(nele, dtype=bool)
        mask_active[active_idx] = True
        fixed_idx = np.flatnonzero(~mask_active)
        if len(fixed_idx) > 0:
            rows = np.concatenate([rows, fixed_idx])
            cols = np.concatenate([cols, fixed_idx])
            wts = np.concatenate([wts, np.ones(len(fixed_idx), dtype=np.float64)])
    else:
        tree = cKDTree(centroids)
        pairs = tree.query_pairs(r=radius, output_type="ndarray")
        self_idx = np.arange(nele, dtype=np.int32)
        if len(pairs) > 0:
            rows = np.concatenate([self_idx, pairs[:, 0], pairs[:, 1]])
            cols = np.concatenate([self_idx, pairs[:, 1], pairs[:, 0]])
        else:
            rows = self_idx
            cols = self_idx
        dists = np.linalg.norm(centroids[rows] - centroids[cols], axis=1)
        if filter_type == "hat":
            wts = np.maximum(radius - dists, 0.0)
        else:
            wts = np.maximum(radius - dists, 0.0)

    H = sparse.coo_matrix((wts, (rows, cols)), shape=(nele, nele), dtype=np.float64).tocsr()
    row_sums = np.asarray(H.sum(axis=1)).ravel()
    row_sums[row_sums == 0.0] = 1.0
    inv_row = sparse.diags(1.0 / row_sums)
    return (inv_row @ H).tocsr()


def heaviside_project(
    x_filt: np.ndarray,
    beta: float,
    eta: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply smooth Heaviside projection (Eq. 3) and return (rho, drho/dx_filt)."""
    denom = np.tanh(beta * eta) + np.tanh(beta * (1.0 - eta))
    th = np.tanh(beta * (x_filt - eta))
    rho = (np.tanh(beta * eta) + th) / denom
    drho = beta * (1.0 - th * th) / denom
    return rho, drho


@dataclass
class SymmetryOperator:
    """Enforces geometrical symmetry on a structured 2D mesh (matches MATLAB symm_type).

    Supported symmetry types:
        21: vertical mirror (|)
        22: horizontal mirror (-)
        23: main diagonal mirror (\\)  [requires nelx == nely]
        24: anti-diagonal mirror (/)  [requires nelx == nely]
        41: quarter symmetry (+)
        42: diagonal quarter symmetry (X) [requires nelx == nely]
        8:  eighth symmetry (+X) [requires nelx == nely]
    """

    nelx: int
    nely: int
    symm_type: int
    sym_cells: List[Tuple[np.ndarray, np.ndarray]]  # list of (elem_ids_0based, weights)
    n_reduced: int
    nele: int
    _full_to_red_idx: np.ndarray  # (nele,) index into reduced vector for fast backward map

    @classmethod
    def create(cls, nelx: int, nely: int, symm_type: int) -> "SymmetryOperator":
        nele = nelx * nely
        # Element grid M[row, col] matching MATLAB:
        # M = flip(reshape(0:nele-1, nelx, nely)', 1) -> row 0 is top (y=Ly), row nely-1 is bottom (y=0)
        M = np.arange(nele, dtype=np.int32).reshape(nely, nelx)[::-1, :]

        cells: List[Tuple[np.ndarray, np.ndarray]] = []

        if symm_type == 21:  # Vertical mirror |
            half = nelx // 2
            M1 = M[:, :half].ravel(order="F")
            M2 = M[:, (nelx - half) :][:, ::-1].ravel(order="F")
            w1 = np.ones(len(M1), dtype=np.float64)
            w2 = np.ones(len(M2), dtype=np.float64)
            if nelx % 2 == 1:
                mid = M[:, half].ravel()
                w_mid = np.full(len(mid), 0.5, dtype=np.float64)
                M1 = np.concatenate([M1, mid])
                M2 = np.concatenate([M2, mid])
                w1 = np.concatenate([w1, w_mid])
                w2 = np.concatenate([w2, w_mid])
            cells = [(M1, w1), (M2, w2)]

        elif symm_type == 22:  # Horizontal mirror -
            half = nely // 2
            M1 = M[:half, :].ravel(order="F")
            M2 = M[(nely - half) :, :][::-1, :].ravel(order="F")
            w1 = np.ones(len(M1), dtype=np.float64)
            w2 = np.ones(len(M2), dtype=np.float64)
            if nely % 2 == 1:
                mid = M[half, :].ravel()
                w_mid = np.full(len(mid), 0.5, dtype=np.float64)
                M1 = np.concatenate([M1, mid])
                M2 = np.concatenate([M2, mid])
                w1 = np.concatenate([w1, w_mid])
                w2 = np.concatenate([w2, w_mid])
            cells = [(M1, w1), (M2, w2)]

        elif symm_type == 41:  # Quarter symmetry +
            hx = nelx // 2
            hy = nely // 2
            M1 = M[:hy, :hx].ravel(order="F")
            M2 = M[(nely - hy) :, :hx][::-1, :].ravel(order="F")
            M3 = M[(nely - hy) :, (nelx - hx) :][::-1, ::-1].ravel(order="F")
            M4 = M[:hy, (nelx - hx) :][:, ::-1].ravel(order="F")
            w = np.ones(len(M1), dtype=np.float64)
            w1, w2, w3, w4 = w.copy(), w.copy(), w.copy(), w.copy()

            if nely % 2 == 1:
                mid_h_l = M[hy, :hx].ravel()
                mid_h_r = M[hy, (nelx - hx) :][::-1].ravel()
                wh = np.full(hx, 0.5, dtype=np.float64)
                M1 = np.concatenate([M1, mid_h_l]); w1 = np.concatenate([w1, wh])
                M2 = np.concatenate([M2, mid_h_l]); w2 = np.concatenate([w2, wh])
                M3 = np.concatenate([M3, mid_h_r]); w3 = np.concatenate([w3, wh])
                M4 = np.concatenate([M4, mid_h_r]); w4 = np.concatenate([w4, wh])
            if nelx % 2 == 1:
                mid_v_t = M[:hy, hx].ravel()
                mid_v_b = M[(nely - hy) :, hx][::-1].ravel()
                wv = np.full(hy, 0.5, dtype=np.float64)
                M1 = np.concatenate([M1, mid_v_t]); w1 = np.concatenate([w1, wv])
                M4 = np.concatenate([M4, mid_v_t]); w4 = np.concatenate([w4, wv])
                M2 = np.concatenate([M2, mid_v_b]); w2 = np.concatenate([w2, wv])
                M3 = np.concatenate([M3, mid_v_b]); w3 = np.concatenate([w3, wv])
            if nelx % 2 == 1 and nely % 2 == 1:
                ctr = np.array([M[hy, hx]], dtype=np.int32)
                wc = np.array([0.25], dtype=np.float64)
                M1 = np.concatenate([M1, ctr]); w1 = np.concatenate([w1, wc])
                M2 = np.concatenate([M2, ctr]); w2 = np.concatenate([w2, wc])
                M3 = np.concatenate([M3, ctr]); w3 = np.concatenate([w3, wc])
                M4 = np.concatenate([M4, ctr]); w4 = np.concatenate([w4, wc])
            cells = [(M1, w1), (M2, w2), (M3, w3), (M4, w4)]

        elif symm_type in (23, 24):  # Diagonal \ or /
            if nelx != nely:
                raise ValueError(f"Diagonal symmetry ({symm_type}) requires nelx == nely")
            Mref = M if symm_type == 23 else np.rot90(M)
            r_u, c_u = np.triu_indices(nelx, k=1)
            M1 = Mref[r_u, c_u].astype(np.int32)
            M2 = Mref[c_u, r_u].astype(np.int32)
            diag_e = np.diag(Mref).astype(np.int32)
            w1 = np.concatenate([np.ones(len(M1)), np.full(len(diag_e), 0.5)])
            w2 = w1.copy()
            M1 = np.concatenate([M1, diag_e])
            M2 = np.concatenate([M2, diag_e])
            cells = [(M1, w1), (M2, w2)]

        else:
            raise ValueError(f"Unsupported symmetry type: {symm_type}")

        n_red = len(cells[0][0])
        full_to_red = np.empty(nele, dtype=np.int32)
        for ids, _ in cells:
            full_to_red[ids] = np.arange(n_red, dtype=np.int32)

        return cls(
            nelx=nelx,
            nely=nely,
            symm_type=symm_type,
            sym_cells=cells,
            n_reduced=n_red,
            nele=nele,
            _full_to_red_idx=full_to_red,
        )

    def symmetrize(self, x_full: np.ndarray) -> np.ndarray:
        """Project full density vector onto the symmetric subspace."""
        x_red = self.forward_vars(x_full)
        return self.backward_vars(x_red)

    def forward_vars(self, x_full: np.ndarray) -> np.ndarray:
        """Map full (nele,) or (nele, k) design variables to reduced (n_reduced,) space."""
        ncell = len(self.sym_cells)
        acc = np.zeros((self.n_reduced,) + x_full.shape[1:], dtype=np.float64)
        for ids, _ in self.sym_cells:
            acc += x_full[ids]
        return acc / float(ncell)

    def forward_grads(self, grad_full: np.ndarray) -> np.ndarray:
        """Sum weighted gradients from full space to reduced design space (chain rule)."""
        acc = np.zeros((self.n_reduced,) + grad_full.shape[1:], dtype=np.float64)
        for ids, w in self.sym_cells:
            if grad_full.ndim == 1:
                acc += grad_full[ids] * w
            else:
                acc += grad_full[ids] * w[:, None]
        return acc

    def backward_vars(self, x_red: np.ndarray) -> np.ndarray:
        """Expand reduced (n_reduced,) or (n_reduced, k) variables back to full mesh."""
        return x_red[self._full_to_red_idx].copy()
