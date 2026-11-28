"""Finite element mesh representation, FEAP parser, and structured Q4 mesh generator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class FEMesh:
    """2D Q4 finite element mesh with DOF numbering, supports, and loads."""

    coords: np.ndarray            # (nnodes, 2) float64 nodal coordinates (x, y)
    conn: np.ndarray              # (nele, 4) int32 0-indexed Q4 connectivity (CCW)
    nelx: int                     # Structured grid X count (0 if unstructured)
    nely: int                     # Structured grid Y count (0 if unstructured)
    support_mask: np.ndarray      # (nnodes, 2) bool, True where DOF is constrained
    nodal_loads: np.ndarray       # (nloads, 3) float64 [node_idx_0based, fx, fy]
    nodal_disps: np.ndarray       # (ndisps, 3) float64 [node_idx_0based, ux, uy]

    # Derived DOF & sparse assembly metadata
    ndof: int = 0
    lm: np.ndarray = None         # (nele, 8) int32 element DOF map
    free_dof: np.ndarray = None   # (nfree,) int32
    supp_dof: np.ndarray = None   # (nsupp,) int32
    P_all: np.ndarray = None      # (ndof,) float64
    D_all: np.ndarray = None      # (ndof,) float64
    Pf: np.ndarray = None         # (nfree,) float64
    Us: np.ndarray = None         # (nsupp,) float64
    centroids: np.ndarray = None  # (nele, 2) float64
    k_rows: np.ndarray = None     # (64*nele,) int32 for COO sparse stiffness assembly
    k_cols: np.ndarray = None     # (64*nele,) int32
    is_uniform: bool = False      # True if all Q4 elements share identical geometry

    def __post_init__(self) -> None:
        self.coords = np.asarray(self.coords, dtype=np.float64)
        self.conn = np.asarray(self.conn, dtype=np.int32)
        self.support_mask = np.asarray(self.support_mask, dtype=bool)
        if self.nodal_loads is None or len(self.nodal_loads) == 0:
            self.nodal_loads = np.zeros((0, 3), dtype=np.float64)
        else:
            self.nodal_loads = np.asarray(self.nodal_loads, dtype=np.float64)
        if self.nodal_disps is None or len(self.nodal_disps) == 0:
            self.nodal_disps = np.zeros((0, 3), dtype=np.float64)
        else:
            self.nodal_disps = np.asarray(self.nodal_disps, dtype=np.float64)
        self._build_dof_tables()

    @property
    def nnodes(self) -> int:
        return self.coords.shape[0]

    @property
    def nele(self) -> int:
        return self.conn.shape[0]

    @property
    def disp_control(self) -> bool:
        return len(self.nodal_loads) == 0 and len(self.nodal_disps) > 0

    def _build_dof_tables(self) -> None:
        nnodes = self.nnodes
        nele = self.nele
        self.ndof = 2 * nnodes

        # Element DOF map: for node n, DOFs are (2*n, 2*n+1)
        lm = np.empty((nele, 8), dtype=np.int32)
        for a in range(4):
            lm[:, 2 * a] = 2 * self.conn[:, a]
            lm[:, 2 * a + 1] = 2 * self.conn[:, a] + 1
        self.lm = lm

        # Support mask includes nonzero prescribed displacements
        supp_mask = self.support_mask.copy()
        for row in self.nodal_disps:
            nid = int(row[0])
            if row[1] != 0.0:
                supp_mask[nid, 0] = True
            if row[2] != 0.0:
                supp_mask[nid, 1] = True

        supp_flat = supp_mask.reshape(-1)
        self.supp_dof = np.flatnonzero(supp_flat).astype(np.int32)
        self.free_dof = np.flatnonzero(~supp_flat).astype(np.int32)

        # External nodal loads & prescribed displacements
        P_all = np.zeros(self.ndof, dtype=np.float64)
        for row in self.nodal_loads:
            nid = int(row[0])
            P_all[2 * nid] += row[1]
            P_all[2 * nid + 1] += row[2]
        self.P_all = P_all
        self.Pf = P_all[self.free_dof].copy()

        D_all = np.zeros(self.ndof, dtype=np.float64)
        for row in self.nodal_disps:
            nid = int(row[0])
            if supp_mask[nid, 0]:
                D_all[2 * nid] = row[1]
            if supp_mask[nid, 1]:
                D_all[2 * nid + 1] = row[2]
        self.D_all = D_all
        self.Us = D_all[self.supp_dof].copy()

        # Element centroids
        elem_xy = self.coords[self.conn]  # (nele, 4, 2)
        self.centroids = elem_xy.mean(axis=1)

        # Check uniformity (all elements have identical local edge vectors)
        ref_rel = elem_xy[0] - elem_xy[0, 0:1]
        rel = elem_xy - elem_xy[:, 0:1, :]
        self.is_uniform = bool(np.allclose(rel, ref_rel[None, :, :], rtol=1e-10, atol=1e-10))

        # Precompute sparse COO indices for stiffness assembly (row-major 8x8 per element)
        # Entry (e, a, b) -> row lm[e, a], col lm[e, b]
        self.k_rows = np.repeat(lm, 8, axis=1).ravel()
        self.k_cols = np.tile(lm, (1, 8)).ravel()

    def set_uniform_nodal_load(self, fx: float, fy: float) -> None:
        """Override all loaded nodes with a uniform nodal load (fx, fy)."""
        if len(self.nodal_loads) == 0:
            return
        self.nodal_loads[:, 1] = fx
        self.nodal_loads[:, 2] = fy
        P_all = np.zeros(self.ndof, dtype=np.float64)
        for row in self.nodal_loads:
            nid = int(row[0])
            P_all[2 * nid] += row[1]
            P_all[2 * nid + 1] += row[2]
        self.P_all = P_all
        self.Pf = P_all[self.free_dof].copy()

    def get_loaded_node_dofs(self) -> np.ndarray:
        """Return (nloads, 2) int32 array of [dof_x, dof_y] for loaded nodes."""
        if len(self.nodal_loads) == 0:
            return np.zeros((0, 2), dtype=np.int32)
        nids = self.nodal_loads[:, 0].astype(np.int32)
        return np.column_stack([2 * nids, 2 * nids + 1])


def parse_feap_mesh(
    filepath: str | Path,
    nelx: int = 0,
    nely: int = 0,
) -> FEMesh:
    """Parse a 2D FEAP input file (matching MATLAB get_input_data.m)."""
    filepath = Path(filepath)
    with filepath.open("r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f]

    # Line 1 is header, line 2 has: nnodes nele nmat space_dim max_node_dof max_ele_node
    header_nums = [int(float(tok)) for tok in lines[1].split()]
    nnodes = header_nums[0]
    nele = header_nums[1]
    space_dim = header_nums[3]
    max_node_dof = header_nums[4]
    max_ele_node = header_nums[5]
    if space_dim != 2 or max_node_dof != 2 or max_ele_node != 4:
        raise ValueError(
            f"Only 2D 4-node plane elements supported, got dim={space_dim}, "
            f"dof={max_node_dof}, nen={max_ele_node}"
        )

    def find_section(name: str) -> int:
        for idx, line in enumerate(lines):
            if line == name:
                return idx + 1
        return -1

    # Coordinates
    idx = find_section("COORdinates ALL")
    if idx < 0:
        raise ValueError("Missing 'COORdinates ALL' section")
    coords = np.zeros((nnodes, 2), dtype=np.float64)
    for k in range(nnodes):
        parts = lines[idx + k].split()
        nid = int(parts[0]) - 1
        coords[nid, 0] = float(parts[2])
        coords[nid, 1] = float(parts[3])

    # Elements
    idx = find_section("ELEMents ALL")
    if idx < 0:
        raise ValueError("Missing 'ELEMents ALL' section")
    conn = np.zeros((nele, 4), dtype=np.int32)
    for k in range(nele):
        parts = lines[idx + k].split()
        eid = int(parts[0]) - 1
        # Columns: eid, 0, mat_id, n1, n2, n3, n4
        conn[eid, 0] = int(parts[3]) - 1
        conn[eid, 1] = int(parts[4]) - 1
        conn[eid, 2] = int(parts[5]) - 1
        conn[eid, 3] = int(parts[6]) - 1

    def read_numeric_block(start_idx: int, ncols: int) -> List[List[float]]:
        rows: List[List[float]] = []
        if start_idx < 0:
            return rows
        i = start_idx
        while i < len(lines):
            s = lines[i]
            if not s:
                break
            parts = s.split()
            if len(parts) < ncols:
                break
            try:
                vals = [float(p) for p in parts[:ncols]]
            except ValueError:
                break
            rows.append(vals)
            i += 1
        return rows

    # Boundary conditions
    bc_rows = read_numeric_block(find_section("BOUNdary conditions"), 4)
    support_mask = np.zeros((nnodes, 2), dtype=bool)
    for r in bc_rows:
        nid = int(r[0]) - 1
        if int(r[2]) != 0:
            support_mask[nid, 0] = True
        if int(r[3]) != 0:
            support_mask[nid, 1] = True

    # Force conditions
    fc_rows = read_numeric_block(find_section("FORCe conditions"), 4)
    nodal_loads = np.array(
        [[int(r[0]) - 1, r[2], r[3]] for r in fc_rows], dtype=np.float64
    ) if fc_rows else np.zeros((0, 3), dtype=np.float64)

    # Displacement conditions
    dc_rows = read_numeric_block(find_section("DISPlacement conditions"), 4)
    nodal_disps = np.array(
        [[int(r[0]) - 1, r[2], r[3]] for r in dc_rows], dtype=np.float64
    ) if dc_rows else np.zeros((0, 3), dtype=np.float64)

    # Infer nelx, nely for structured rectangular meshes if not given
    if nelx == 0 or nely == 0:
        ux = np.unique(np.round(coords[:, 0], 8))
        uy = np.unique(np.round(coords[:, 1], 8))
        if (len(ux) - 1) * (len(uy) - 1) == nele:
            nelx = len(ux) - 1
            nely = len(uy) - 1

    return FEMesh(
        coords=coords,
        conn=conn,
        nelx=nelx,
        nely=nely,
        support_mask=support_mask,
        nodal_loads=nodal_loads,
        nodal_disps=nodal_disps,
    )


def build_rect_mesh(
    Lx: float,
    Ly: float,
    nelx: int,
    nely: int,
    support_nodes_x: Optional[np.ndarray] = None,
    support_nodes_y: Optional[np.ndarray] = None,
    nodal_loads: Optional[np.ndarray] = None,
) -> FEMesh:
    """Generate a structured 2D rectangular Q4 mesh matching FEAP node/element ordering.

    Nodes are numbered bottom-to-top, left-to-right:
        nid(ix, iy) = iy * (nelx + 1) + ix
    Elements are numbered bottom-to-top, left-to-right:
        eid(ex, ey) = ey * nelx + ex
    Connectivity is CCW: [bl, br, tr, tl].
    """
    xs = np.linspace(0.0, Lx, nelx + 1)
    ys = np.linspace(0.0, Ly, nely + 1)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    coords = np.column_stack([xx.ravel(), yy.ravel()])

    nnodes = (nelx + 1) * (nely + 1)
    nele = nelx * nely
    ex = np.arange(nelx, dtype=np.int32)
    ey = np.arange(nely, dtype=np.int32)
    EX, EY = np.meshgrid(ex, ey, indexing="xy")
    bl = EY.ravel() * (nelx + 1) + EX.ravel()
    br = bl + 1
    tr = bl + (nelx + 1) + 1
    tl = bl + (nelx + 1)
    conn = np.column_stack([bl, br, tr, tl]).astype(np.int32)

    support_mask = np.zeros((nnodes, 2), dtype=bool)
    if support_nodes_x is not None:
        support_mask[np.asarray(support_nodes_x, dtype=np.int32), 0] = True
    if support_nodes_y is not None:
        support_mask[np.asarray(support_nodes_y, dtype=np.int32), 1] = True

    loads = (
        np.asarray(nodal_loads, dtype=np.float64)
        if nodal_loads is not None
        else np.zeros((0, 3), dtype=np.float64)
    )
    return FEMesh(
        coords=coords,
        conn=conn,
        nelx=nelx,
        nely=nely,
        support_mask=support_mask,
        nodal_loads=loads,
        nodal_disps=np.zeros((0, 3), dtype=np.float64),
    )


def write_feap_mesh(mesh: FEMesh, filepath: str | Path, title: str = "FEAP 2D Q4 Mesh") -> Path:
    """Write a 2D Q4 FEMesh to FEAP .txt format compatible with parse_feap_mesh()."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        f"FEAP * * {title}",
        f"  {mesh.nnodes}  {mesh.nele}  1  2  2  4",
        "",
        "COORdinates ALL",
    ]
    for i, (x, y) in enumerate(mesh.coords, start=1):
        lines.append(f"  {i:6d}  0  {x:16.8E}  {y:16.8E}")
    lines.extend(["", "ELEMents ALL"])
    for e, nodes in enumerate(mesh.conn, start=1):
        n1, n2, n3, n4 = (int(nodes[0]) + 1, int(nodes[1]) + 1, int(nodes[2]) + 1, int(nodes[3]) + 1)
        lines.append(f"  {e:6d}  0  1  {n1:6d}  {n2:6d}  {n3:6d}  {n4:6d}")
    lines.extend(["", "BOUNdary conditions"])
    for i in range(mesh.nnodes):
        bx = int(mesh.support_mask[i, 0])
        by = int(mesh.support_mask[i, 1])
        if bx or by:
            lines.append(f"  {i + 1:6d}  0  {bx}  {by}")
    if len(mesh.nodal_loads) > 0:
        lines.extend(["", "FORCe conditions"])
        for row in mesh.nodal_loads:
            nid = int(row[0]) + 1
            lines.append(f"  {nid:6d}  0  {row[1]:16.8E}  {row[2]:16.8E}")
    lines.extend(["", "END", "STOP", ""])
    filepath.write_text("\n".join(lines), encoding="utf-8")
    return filepath
