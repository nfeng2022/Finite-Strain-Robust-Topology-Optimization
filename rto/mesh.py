"""Finite element mesh representation, FEAP parser, and structured Q4 mesh generator.

Provides:
    - ``FEMesh``          : Central 2D Q4 mesh container with precomputed DOF maps,
                            boundary conditions, external load vectors, centroids,
                            and sparse COO assembly indices.
    - ``parse_feap_mesh`` : Reads 2D FEAP input files (matching MATLAB ``get_input_data.m``).
    - ``build_rect_mesh`` : Programmatically builds structured rectangular Q4 meshes.
    - ``write_feap_mesh`` : Exports an ``FEMesh`` back to FEAP text format.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np


# =============================================================================
# === 1. FINITE ELEMENT MESH CONTAINER ===
# =============================================================================

@dataclass
class FEMesh:
    """2D Q4 finite element mesh with DOF numbering, supports, and loads."""

    # --- Primary Mesh Geometry & Boundary Conditions ---
    coords: np.ndarray            # (nnodes, 2) float64 nodal coordinates (x, y) [mm]
    conn: np.ndarray              # (nele, 4) int32 0-indexed Q4 node connectivity in CCW order [bl, br, tr, tl]
    nelx: int                     # Structured grid element count along X (0 if unstructured)
    nely: int                     # Structured grid element count along Y (0 if unstructured)
    support_mask: np.ndarray      # (nnodes, 2) bool, True where nodal DOF (u_x or u_y) is constrained
    nodal_loads: np.ndarray       # (nloads, 3) float64 rows [node_idx_0based, fx, fy] [N]
    nodal_disps: np.ndarray       # (ndisps, 3) float64 rows [node_idx_0based, ux, uy] [mm]

    # --- Derived DOF Partitioning & Sparse Assembly Metadata (Populated in __post_init__) ---
    ndof: int = 0                 # Total global degrees of freedom (2 * nnodes)
    lm: np.ndarray = None         # (nele, 8) int32 element-to-global DOF gather/scatter map
    free_dof: np.ndarray = None   # (nfree,) int32 unconstrained global DOF indices
    supp_dof: np.ndarray = None   # (nsupp,) int32 constrained/prescribed global DOF indices
    P_all: np.ndarray = None      # (ndof,) float64 full external nodal force vector [N]
    D_all: np.ndarray = None      # (ndof,) float64 full prescribed displacement vector [mm]
    Pf: np.ndarray = None         # (nfree,) float64 external force vector restricted to free DOFs [N]
    Us: np.ndarray = None         # (nsupp,) float64 prescribed displacements restricted to supported DOFs [mm]
    centroids: np.ndarray = None  # (nele, 2) float64 element centroid coordinates (x_c, y_c) [mm]
    k_rows: np.ndarray = None     # (64*nele,) int32 row indices for COO sparse global stiffness K_T assembly
    k_cols: np.ndarray = None     # (64*nele,) int32 column indices for COO sparse global stiffness K_T assembly
    is_uniform: bool = False      # True if all Q4 elements share identical shape/size (enables single reference ElementData)

    def __post_init__(self) -> None:
        """Sanitize array dtypes/shapes and precompute all DOF & sparse-assembly tables."""
        # --- Normalize input arrays to consistent contiguous NumPy dtypes ---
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
        """Total number of nodes in the mesh."""
        return self.coords.shape[0]

    @property
    def nele(self) -> int:
        """Total number of Q4 elements in the mesh."""
        return self.conn.shape[0]

    @property
    def disp_control(self) -> bool:
        """Return True if loading is purely displacement-controlled (no nodal forces)."""
        return len(self.nodal_loads) == 0 and len(self.nodal_disps) > 0

    def _build_dof_tables(self) -> None:
        """Build element DOF connectivity, free/supported partitions, load vectors, and COO indices."""
        # --- Step 1: Element-to-global DOF location matrix lm (nele, 8) ---
        nnodes = self.nnodes
        nele = self.nele
        self.ndof = 2 * nnodes

        # Element DOF map: for node n, DOFs are (2*n, 2*n+1) corresponding to (u_x, u_y)
        lm = np.empty((nele, 8), dtype=np.int32)
        for a in range(4):
            lm[:, 2 * a] = 2 * self.conn[:, a]
            lm[:, 2 * a + 1] = 2 * self.conn[:, a] + 1
        self.lm = lm

        # --- Step 2: Partition global DOFs into supported (Dirichlet) vs. free DOFs ---
        # Support mask automatically marks any DOF with nonzero prescribed displacement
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

        # --- Step 3: Assemble global external nodal load vector P_all and free-DOF slice Pf ---
        P_all = np.zeros(self.ndof, dtype=np.float64)
        for row in self.nodal_loads:
            nid = int(row[0])
            P_all[2 * nid] += row[1]
            P_all[2 * nid + 1] += row[2]
        self.P_all = P_all
        self.Pf = P_all[self.free_dof].copy()

        # --- Step 4: Assemble prescribed displacement vector D_all and supported-DOF slice Us ---
        D_all = np.zeros(self.ndof, dtype=np.float64)
        for row in self.nodal_disps:
            nid = int(row[0])
            if supp_mask[nid, 0]:
                D_all[2 * nid] = row[1]
            if supp_mask[nid, 1]:
                D_all[2 * nid + 1] = row[2]
        self.D_all = D_all
        self.Us = D_all[self.supp_dof].copy()

        # --- Step 5: Compute element centroids & test mesh geometric uniformity ---
        elem_xy = self.coords[self.conn]  # (nele, 4, 2)
        self.centroids = elem_xy.mean(axis=1)

        # Check uniformity (all elements have identical local edge vectors relative to node 0)
        ref_rel = elem_xy[0] - elem_xy[0, 0:1]
        rel = elem_xy - elem_xy[:, 0:1, :]
        self.is_uniform = bool(np.allclose(rel, ref_rel[None, :, :], rtol=1e-10, atol=1e-10))

        # --- Step 6: Precompute sparse COO (row, col) indices for 8x8 element stiffness assembly ---
        # Entry (e, a, b) maps to global matrix position (lm[e, a], lm[e, b]) in row-major order
        self.k_rows = np.repeat(lm, 8, axis=1).ravel()
        self.k_cols = np.tile(lm, (1, 8)).ravel()

    def set_uniform_nodal_load(self, fx: float, fy: float) -> None:
        """Override all loaded nodes with a uniform nodal load (fx, fy) and rebuild P_all / Pf."""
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
        """Return (nloads, 2) int32 array of global [dof_x, dof_y] indices for all loaded nodes."""
        if len(self.nodal_loads) == 0:
            return np.zeros((0, 2), dtype=np.int32)
        nids = self.nodal_loads[:, 0].astype(np.int32)
        return np.column_stack([2 * nids, 2 * nids + 1])


# =============================================================================
# === 2. FEAP INPUT FILE PARSER ===
# =============================================================================

def parse_feap_mesh(
    filepath: str | Path,
    nelx: int = 0,
    nely: int = 0,
) -> FEMesh:
    """Parse a 2D Q4 FEAP input file (matching MATLAB ``get_input_data.m``).

    Args:
        filepath: Path to FEAP ``.txt`` mesh file containing COORdinates, ELEMents,
            BOUNdary, FORCe, and optional DISPlacement sections.
        nelx, nely: Optional structured grid counts (auto-inferred from unique X/Y
            coordinates if left as 0).
    """
    # --- Step 1: Read file lines and validate 2D 4-node Q4 header ---
    filepath = Path(filepath)
    with filepath.open("r", encoding="utf-8", errors="ignore") as f:
        lines = [line.strip() for line in f]

    # Line 1 is title banner; line 2 has: nnodes nele nmat space_dim max_node_dof max_ele_node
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
        """Locate the first data line index immediately following a FEAP section header."""
        for idx, line in enumerate(lines):
            if line == name:
                return idx + 1
        return -1

    # --- Step 2: Parse nodal coordinates (1-based FEAP IDs -> 0-based Python indices) ---
    idx = find_section("COORdinates ALL")
    if idx < 0:
        raise ValueError("Missing 'COORdinates ALL' section")
    coords = np.zeros((nnodes, 2), dtype=np.float64)
    for k in range(nnodes):
        parts = lines[idx + k].split()
        nid = int(parts[0]) - 1
        coords[nid, 0] = float(parts[2])
        coords[nid, 1] = float(parts[3])

    # --- Step 3: Parse element connectivity table (CCW Q4 node ordering) ---
    idx = find_section("ELEMents ALL")
    if idx < 0:
        raise ValueError("Missing 'ELEMents ALL' section")
    conn = np.zeros((nele, 4), dtype=np.int32)
    for k in range(nele):
        parts = lines[idx + k].split()
        eid = int(parts[0]) - 1
        # FEAP element columns: eid, 0, mat_id, n1, n2, n3, n4
        conn[eid, 0] = int(parts[3]) - 1
        conn[eid, 1] = int(parts[4]) - 1
        conn[eid, 2] = int(parts[5]) - 1
        conn[eid, 3] = int(parts[6]) - 1

    def read_numeric_block(start_idx: int, ncols: int) -> List[List[float]]:
        """Read contiguous numeric rows under a FEAP section until a blank/non-numeric line."""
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

    # --- Step 4: Parse Dirichlet boundary conditions (BOUNdary conditions) ---
    bc_rows = read_numeric_block(find_section("BOUNdary conditions"), 4)
    support_mask = np.zeros((nnodes, 2), dtype=bool)
    for r in bc_rows:
        nid = int(r[0]) - 1
        if int(r[2]) != 0:
            support_mask[nid, 0] = True
        if int(r[3]) != 0:
            support_mask[nid, 1] = True

    # --- Step 5: Parse nodal external forces & prescribed displacements ---
    fc_rows = read_numeric_block(find_section("FORCe conditions"), 4)
    nodal_loads = np.array(
        [[int(r[0]) - 1, r[2], r[3]] for r in fc_rows], dtype=np.float64
    ) if fc_rows else np.zeros((0, 3), dtype=np.float64)

    dc_rows = read_numeric_block(find_section("DISPlacement conditions"), 4)
    nodal_disps = np.array(
        [[int(r[0]) - 1, r[2], r[3]] for r in dc_rows], dtype=np.float64
    ) if dc_rows else np.zeros((0, 3), dtype=np.float64)

    # --- Step 6: Auto-detect structured rectangular grid counts (nelx, nely) ---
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


# =============================================================================
# === 3. STRUCTURED RECTANGULAR Q4 MESH GENERATOR ===
# =============================================================================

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
    # --- Step 1: Generate structured nodal coordinates on [0, Lx] x [0, Ly] ---
    xs = np.linspace(0.0, Lx, nelx + 1)
    ys = np.linspace(0.0, Ly, nely + 1)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    coords = np.column_stack([xx.ravel(), yy.ravel()])

    # --- Step 2: Build CCW 4-node element connectivity [bottom-left, bottom-right, top-right, top-left] ---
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

    # --- Step 3: Populate support mask and nodal load array ---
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


# =============================================================================
# === 4. FEAP MESH EXPORTER ===
# =============================================================================

def write_feap_mesh(mesh: FEMesh, filepath: str | Path, title: str = "FEAP 2D Q4 Mesh") -> Path:
    """Write a 2D Q4 ``FEMesh`` to FEAP ``.txt`` format compatible with ``parse_feap_mesh()``."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # --- Write header & nodal coordinates (converting 0-based -> 1-based FEAP IDs) ---
    lines: List[str] = [
        f"FEAP * * {title}",
        f"  {mesh.nnodes}  {mesh.nele}  1  2  2  4",
        "",
        "COORdinates ALL",
    ]
    for i, (x, y) in enumerate(mesh.coords, start=1):
        lines.append(f"  {i:6d}  0  {x:16.8E}  {y:16.8E}")

    # --- Write Q4 element connectivity block ---
    lines.extend(["", "ELEMents ALL"])
    for e, nodes in enumerate(mesh.conn, start=1):
        n1, n2, n3, n4 = (int(nodes[0]) + 1, int(nodes[1]) + 1, int(nodes[2]) + 1, int(nodes[3]) + 1)
        lines.append(f"  {e:6d}  0  1  {n1:6d}  {n2:6d}  {n3:6d}  {n4:6d}")

    # --- Write constrained boundary conditions & nodal force conditions ---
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

    # --- Terminate FEAP input deck and flush to disk ---
    lines.extend(["", "END", "STOP", ""])
    filepath.write_text("\n".join(lines), encoding="utf-8")
    return filepath
