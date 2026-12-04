"""HDF5 (.h5) analysis data writer and ParaView XDMF (.xmf) temporal visualization exporter.

HDF5 group layout created by ``HDF5XDMFWriter``:
  - ``/mesh``    : static 3D nodal coordinates (z=0), Q4 connectivity, element centroids
  - ``/config``  : serialized JSON copy of ProblemConfig for full reproducibility
  - ``/uq``      : (robust runs) KL eigenvalues, eigenvectors, and nominal fields
  - ``/steps``   : per-snapshot cell/nodal fields (density, displacement, stress, energy, sensitivity)
  - ``/history`` : full per-iteration scalar convergence arrays
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import List, Optional
import h5py
import numpy as np

from .config import ProblemConfig
from .mesh import FEMesh
from .random_field import UQData


# =============================================================================
# === HDF5 ARCHIVE & PARAVIEW XDMF WRITER ===
# =============================================================================


class HDF5XDMFWriter:
    """Streams complete topology optimization data into HDF5 (.h5) and writes
    ParaView-compatible XDMF (.xmf) temporal collection files.

    ParaView usage:
        Open `<prefix>.xmf` in ParaView (File -> Open -> XDMF Reader / Xdmf3ReaderS).
        - Color cells by `density` (physical density rho in [0, 1])
        - Apply 'Warp By Vector' using `displacement` to inspect finite-strain deformation
        - Step through time to animate the topology optimization history
    """

    def __init__(
        self,
        output_prefix: str | Path,
        mesh: FEMesh,
        config: ProblemConfig,
        uq_data: Optional[UQData] = None,
    ) -> None:
        """Create HDF5 file and write static mesh, problem configuration, and UQ KL metadata."""
        # --- Sub-step 1: Resolve output file paths and create HDF5 container ---
        self.prefix = Path(output_prefix)
        self.prefix.parent.mkdir(parents=True, exist_ok=True)
        self.h5_path = self.prefix.with_suffix(".h5")
        self.xmf_path = self.prefix.with_suffix(".xmf")
        self.mesh = mesh
        self.config = config

        self.snapshot_iters: List[int] = []
        self._h5 = h5py.File(self.h5_path, "w")

        # --- Sub-step 2: Write static mesh geometry (3D XYZ with z=0 for ParaView) & Q4 connectivity ---
        grp_mesh = self._h5.create_group("mesh")
        nodes_3d = np.zeros((mesh.nnodes, 3), dtype=np.float64)
        nodes_3d[:, :2] = mesh.coords
        grp_mesh.create_dataset("nodes", data=nodes_3d)
        grp_mesh.create_dataset("connectivity", data=mesh.conn.astype(np.int32))
        grp_mesh.create_dataset("centroids", data=mesh.centroids)
        grp_mesh.attrs["nnodes"] = mesh.nnodes
        grp_mesh.attrs["nele"] = mesh.nele
        grp_mesh.attrs["nelx"] = mesh.nelx
        grp_mesh.attrs["nely"] = mesh.nely

        # --- Sub-step 3: Store serialized configuration metadata for reproducibility ---
        grp_cfg = self._h5.create_group("config")
        grp_cfg.attrs["name"] = config.name
        grp_cfg.attrs["config_json"] = json.dumps(
            asdict(config), default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)
        )

        # --- Sub-step 4: Store UQ Karhunen-Loeve modes & nominal random fields (robust runs only) ---
        if uq_data is not None and config.uq.any_active:
            grp_uq = self._h5.create_group("uq")
            grp_uq.attrs["m"] = uq_data.m
            grp_uq.attrs["m1_load"] = uq_data.m1
            grp_uq.attrs["m2_material"] = uq_data.m2
            grp_uq.attrs["m3_geometric"] = uq_data.m3
            grp_uq.attrs["alpha"] = config.uq.alpha
            if uq_data.flg_material:
                grp_uq.create_dataset("material_E0", data=uq_data.E0)
                grp_uq.create_dataset("material_kl_lam", data=uq_data.mat_lam)
                grp_uq.create_dataset("material_kl_modes", data=uq_data.mat_V)
            if uq_data.flg_geometric:
                grp_uq.create_dataset("geometric_eta0", data=uq_data.eta0)
                grp_uq.create_dataset("geometric_kl_lam", data=uq_data.geo_lam)
                grp_uq.create_dataset("geometric_kl_modes", data=uq_data.geo_V)

        self._steps_grp = self._h5.create_group("steps")
        self._h5.flush()

    def write_snapshot(
        self,
        iteration: int,
        x_design: np.ndarray,
        x_filtered: np.ndarray,
        density: np.ndarray,
        u: np.ndarray,
        strain_energy: np.ndarray,
        eleP: np.ndarray,
        sensitivity: np.ndarray,
    ) -> None:
        """Write one optimization iteration snapshot (densities, displacement, stress, energy, sensitivity)."""
        # --- Sub-step: Create/overwrite iteration subgroup /steps/iter_XXXX ---
        tag = f"iter_{iteration:04d}"
        if tag in self._steps_grp:
            del self._steps_grp[tag]
        grp = self._steps_grp.create_group(tag)
        grp.attrs["iteration"] = int(iteration)

        # --- Sub-step: Reshape 2D displacement to 3D vector & compute element PK1 stress norm ---
        # Nodal displacement vector (nnodes, 3) with u_z = 0 for ParaView Warp By Vector
        disp_3d = np.zeros((self.mesh.nnodes, 3), dtype=np.float64)
        disp_3d[:, 0] = u[0::2]
        disp_3d[:, 1] = u[1::2]

        # Element-averaged 1st Piola-Kirchhoff Frobenius stress norm ||P||_F
        pk1_norm = np.sqrt(np.mean(np.sum(eleP ** 2, axis=2), axis=1))

        # --- Sub-step: Write gzip-compressed datasets and flush to disk ---
        grp.create_dataset("x_design", data=x_design.astype(np.float64), compression="gzip")
        grp.create_dataset("x_filtered", data=x_filtered.astype(np.float64), compression="gzip")
        grp.create_dataset("density", data=density.astype(np.float64), compression="gzip")
        grp.create_dataset("displacement", data=disp_3d, compression="gzip")
        grp.create_dataset("strain_energy", data=strain_energy.astype(np.float64), compression="gzip")
        grp.create_dataset("pk1_stress_norm", data=pk1_norm.astype(np.float64), compression="gzip")
        grp.create_dataset("sensitivity", data=sensitivity.astype(np.float64), compression="gzip")

        if iteration not in self.snapshot_iters:
            self.snapshot_iters.append(int(iteration))
        self._h5.flush()

    def write_history(self, history: dict) -> None:
        """Store full iteration-by-iteration scalar optimization history arrays in /history."""
        if "history" in self._h5:
            del self._h5["history"]
        grp = self._h5.create_group("history")
        for key, vals in history.items():
            grp.create_dataset(key, data=np.asarray(vals))
        self._h5.flush()

    def write_xdmf(self) -> None:
        """Generate ParaView XDMF (.xmf) temporal collection file pointing to the .h5 datasets."""
        h5_name = self.h5_path.name
        nnodes = self.mesh.nnodes
        nele = self.mesh.nele

        # --- Sub-step: XML header and temporal Grid collection wrapper ---
        lines = [
            '<?xml version="1.0" ?>',
            '<!DOCTYPE Xdmf SYSTEM "Xdmf.dtd" []>',
            '<Xdmf Version="2.0">',
            "  <Domain>",
            '    <Grid Name="TopologyOptimization" GridType="Collection" CollectionType="Temporal">',
        ]

        # --- Sub-step: Emit one Uniform Q4 Grid entry per recorded iteration snapshot ---
        for it in sorted(self.snapshot_iters):
            tag = f"iter_{it:04d}"
            lines.extend([
                f'      <Grid Name="Iteration_{it:04d}" GridType="Uniform">',
                f'        <Time Value="{it}"/>',
                f'        <Topology TopologyType="Quadrilateral" NumberOfElements="{nele}">',
                f'          <DataItem Format="HDF" NumberType="Int" Dimensions="{nele} 4">',
                f"            {h5_name}:/mesh/connectivity",
                "          </DataItem>",
                "        </Topology>",
                '        <Geometry GeometryType="XYZ">',
                f'          <DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{nnodes} 3">',
                f"            {h5_name}:/mesh/nodes",
                "          </DataItem>",
                "        </Geometry>",
                '        <Attribute Name="density" AttributeType="Scalar" Center="Cell">',
                f'          <DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{nele}">',
                f"            {h5_name}:/steps/{tag}/density",
                "          </DataItem>",
                "        </Attribute>",
                '        <Attribute Name="x_filtered" AttributeType="Scalar" Center="Cell">',
                f'          <DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{nele}">',
                f"            {h5_name}:/steps/{tag}/x_filtered",
                "          </DataItem>",
                "        </Attribute>",
                '        <Attribute Name="x_design" AttributeType="Scalar" Center="Cell">',
                f'          <DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{nele}">',
                f"            {h5_name}:/steps/{tag}/x_design",
                "          </DataItem>",
                "        </Attribute>",
                '        <Attribute Name="strain_energy" AttributeType="Scalar" Center="Cell">',
                f'          <DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{nele}">',
                f"            {h5_name}:/steps/{tag}/strain_energy",
                "          </DataItem>",
                "        </Attribute>",
                '        <Attribute Name="pk1_stress_norm" AttributeType="Scalar" Center="Cell">',
                f'          <DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{nele}">',
                f"            {h5_name}:/steps/{tag}/pk1_stress_norm",
                "          </DataItem>",
                "        </Attribute>",
                '        <Attribute Name="sensitivity" AttributeType="Scalar" Center="Cell">',
                f'          <DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{nele}">',
                f"            {h5_name}:/steps/{tag}/sensitivity",
                "          </DataItem>",
                "        </Attribute>",
                '        <Attribute Name="displacement" AttributeType="Vector" Center="Node">',
                f'          <DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{nnodes} 3">',
                f"            {h5_name}:/steps/{tag}/displacement",
                "          </DataItem>",
                "        </Attribute>",
                "      </Grid>",
            ])

        # --- Sub-step: Close XML tags and write .xmf file ---
        lines.extend([
            "    </Grid>",
            "  </Domain>",
            "</Xdmf>",
        ])
        self.xmf_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def close(self) -> None:
        """Finalize XDMF index file and close the underlying HDF5 handle."""
        self.write_xdmf()
        self._h5.close()
