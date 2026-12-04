"""Visualization utilities: animated topology evolution GIFs & convergence plots from HDF5.

Reads HDF5 archives produced by ``HDF5XDMFWriter`` and renders:
  1. Single-run evolution GIFs (undeformed or warped finite-strain topology + live
     objective/volume convergence history).
  2. Side-by-side comparison GIFs contrasting Deterministic vs. Robust topology evolution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
from PIL import Image


# =============================================================================
# === GRID RESHAPING HELPER ===
# =============================================================================


def _render_density_grid(density: np.ndarray, nelx: int, nely: int) -> np.ndarray:
    """Reshape element density vector (bottom-to-top, left-to-right) to image array (top-to-bottom)."""
    return density.reshape(nely, nelx)[::-1, :]


# =============================================================================
# === SINGLE-RUN TOPOLOGY EVOLUTION + CONVERGENCE HISTORY GIF ===
# =============================================================================


def generate_optimization_gif(
    h5_path: str | Path,
    gif_path: str | Path,
    title: str = "Topology Optimization",
    fps: int = 10,
    max_frames: int = 70,
    cmap: str = "coolwarm",
    show_deformed: bool = False,
    deform_scale: float = 1.0,
    dpi: int = 96,
) -> Path:
    """Generate an animated GIF showing topology evolution alongside convergence history."""
    h5_path = Path(h5_path)
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    with h5py.File(h5_path, "r") as f:
        # --- Sub-step 1: Load mesh dimensions, scalar histories, and subsample snapshots ---
        nelx = int(f["mesh"].attrs["nelx"])
        nely = int(f["mesh"].attrs["nely"])
        nodes = f["mesh/nodes"][:, :2]
        conn = f["mesh/connectivity"][:]

        iters_hist = f["history/iteration"][:]
        obj_hist = f["history/objective"][:]
        vol_hist = f["history/volume_fraction"][:]
        std_hist = f["history/std_compliance"][:]
        is_robust = bool(np.any(std_hist > 1e-12))

        step_keys = sorted(f["steps"].keys())
        if len(step_keys) > max_frames:
            idx = np.linspace(0, len(step_keys) - 1, max_frames).round().astype(int)
            idx = np.unique(np.append(idx, len(step_keys) - 1))
            step_keys = [step_keys[i] for i in idx]

        # --- Sub-step 2: Select figure aspect ratio and axis limits from mesh geometry ---
        aspect = nelx / float(nely)
        if aspect >= 1.8:
            figsize = (10.8, 4.2)
            width_ratios = [1.35, 1.0]
        elif aspect <= 0.6:
            figsize = (10.2, 5.8)
            width_ratios = [0.75, 1.35]
        else:
            figsize = (9.8, 4.7)
            width_ratios = [1.05, 1.05]

        obj_ymin = float(np.min(obj_hist)) * 0.92
        obj_ymax = float(np.max(obj_hist)) * 1.08
        vol_target = float(vol_hist[-1])

        # --- Sub-step 3: Render each snapshot frame (left: density field, right: convergence curve) ---
        for key in step_keys:
            grp = f["steps"][key]
            it_val = int(grp.attrs["iteration"])
            rho = grp["density"][:]

            fig, (ax_top, ax_conv) = plt.subplots(
                1, 2, figsize=figsize, dpi=dpi,
                gridspec_kw={"width_ratios": width_ratios},
            )
            fig.patch.set_facecolor("white")

            # Left panel: undeformed image grid or finite-strain warped Q4 polygon mesh
            if show_deformed:
                disp = grp["displacement"][:, :2]
                pts = nodes + deform_scale * disp
                verts = pts[conn]
                pc = PolyCollection(verts, array=rho, cmap=cmap, edgecolor="none")
                pc.set_clim(0.0, 1.0)
                ax_top.add_collection(pc)
                ax_top.autoscale_view()
                ax_top.set_aspect("equal")
            else:
                img = _render_density_grid(rho, nelx, nely)
                ax_top.imshow(
                    img, cmap=cmap, vmin=0.0, vmax=1.0,
                    interpolation="bilinear", aspect="equal",
                )
            ax_top.set_xticks([])
            ax_top.set_yticks([])
            for spine in ax_top.spines.values():
                spine.set_edgecolor("#444444")
                spine.set_linewidth(0.8)

            h_idx = int(np.searchsorted(iters_hist, it_val))
            h_idx = min(h_idx, len(iters_hist) - 1)
            cur_obj = obj_hist[h_idx]
            cur_vol = vol_hist[h_idx]
            if aspect <= 0.6:
                top_title = f"{title}\nIter {it_val} | Obj={cur_obj:.1f}\nVol={cur_vol:.3f}"
                title_fs = 9.5
            else:
                top_title = f"{title}\nIter {it_val} | Obj = {cur_obj:.2f} | Vol = {cur_vol:.3f}"
                title_fs = 10.5
            ax_top.set_title(
                top_title,
                fontsize=title_fs, fontweight="bold", pad=8,
            )

            # Right panel: dual-axis objective & volume fraction convergence curves
            mask = iters_hist <= it_val
            ax_conv.plot(
                iters_hist[mask], obj_hist[mask], color="#1f4e79", lw=2.0, label="Objective"
            )
            ax_conv.scatter(
                [iters_hist[h_idx]], [obj_hist[h_idx]], color="#1f4e79", s=30, zorder=5
            )
            ax_conv.set_xlim(0, float(iters_hist[-1]) * 1.02)
            ax_conv.set_ylim(obj_ymin, obj_ymax)
            ax_conv.set_xlabel("Iteration", fontsize=9.5)
            ax_conv.set_ylabel(
                "Robust Objective (E[f] + α Std[f])" if is_robust else "End Compliance f₀",
                color="#1f4e79", fontsize=9.5,
            )
            ax_conv.tick_params(axis="y", labelcolor="#1f4e79", labelsize=8.5)
            ax_conv.tick_params(axis="x", labelsize=8.5)
            ax_conv.grid(True, linestyle="--", alpha=0.35)

            ax_vol = ax_conv.twinx()
            ax_vol.plot(
                iters_hist[mask], vol_hist[mask], color="#c0392b", lw=1.6, ls="--", label="Volume frac."
            )
            ax_vol.set_ylim(max(0.0, vol_target - 0.15), min(1.0, vol_target + 0.15))
            ax_vol.set_ylabel("Volume Fraction", color="#c0392b", fontsize=9.5)
            ax_vol.tick_params(axis="y", labelcolor="#c0392b", labelsize=8.5)
            ax_conv.set_title("Convergence History", fontsize=10.5, fontweight="bold", pad=8)

            # Rasterize figure canvas into quantized PIL palette frame
            fig.tight_layout(pad=1.2)
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            img_rgb = Image.fromarray(rgba[:, :, :3].copy())
            frames.append(img_rgb.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
            plt.close(fig)

    # --- Sub-step 4: Encode animated GIF with an extended pause on the converged design ---
    durations = [int(1000 / fps)] * len(frames)
    if durations:
        durations[-1] = 2200

    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return gif_path


# =============================================================================
# === SIDE-BY-SIDE DETERMINISTIC VS. ROBUST COMPARISON GIF ===
# =============================================================================


def generate_comparison_gif(
    det_h5: str | Path,
    rob_h5: str | Path,
    gif_path: str | Path,
    example_title: str,
    rob_subtitle: str = "Robust Design",
    fps: int = 10,
    max_frames: int = 70,
    cmap: str = "coolwarm",
    dpi: int = 96,
) -> Path:
    """Generate a side-by-side animated GIF comparing Deterministic vs. Robust topology evolution."""
    det_h5 = Path(det_h5)
    rob_h5 = Path(rob_h5)
    gif_path = Path(gif_path)
    gif_path.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    with h5py.File(det_h5, "r") as fd, h5py.File(rob_h5, "r") as fr:
        # --- Sub-step 1: Synchronize snapshot timelines across both HDF5 archives ---
        nelx_d, nely_d = int(fd["mesh"].attrs["nelx"]), int(fd["mesh"].attrs["nely"])
        nelx_r, nely_r = int(fr["mesh"].attrs["nelx"]), int(fr["mesh"].attrs["nely"])

        keys_d = sorted(fd["steps"].keys())
        keys_r = sorted(fr["steps"].keys())
        n_frames = min(max_frames, max(len(keys_d), len(keys_r)))
        idx_d = np.linspace(0, len(keys_d) - 1, n_frames).round().astype(int)
        idx_r = np.linspace(0, len(keys_r) - 1, n_frames).round().astype(int)

        iters_d = fd["history/iteration"][:]
        obj_d = fd["history/objective"][:]
        iters_r = fr["history/iteration"][:]
        obj_r = fr["history/objective"][:]

        aspect = nelx_r / float(nely_r)
        if aspect >= 1.8:
            figsize = (11.0, 3.8)
        elif aspect <= 0.6:
            figsize = (8.4, 6.4)
        else:
            figsize = (9.4, 4.9)

        # --- Sub-step 2: Render paired Deterministic (left) and Robust (right) frames ---
        for k in range(n_frames):
            gd = fd["steps"][keys_d[idx_d[k]]]
            gr = fr["steps"][keys_r[idx_r[k]]]
            it_d = int(gd.attrs["iteration"])
            it_r = int(gr.attrs["iteration"])
            rho_d = _render_density_grid(gd["density"][:], nelx_d, nely_d)
            rho_r = _render_density_grid(gr["density"][:], nelx_r, nely_r)

            hd = min(int(np.searchsorted(iters_d, it_d)), len(iters_d) - 1)
            hr = min(int(np.searchsorted(iters_r, it_r)), len(iters_r) - 1)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, dpi=dpi)
            fig.patch.set_facecolor("white")
            fig.suptitle(example_title, fontsize=12, fontweight="bold", y=0.98)

            ax1.imshow(rho_d, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="bilinear")
            if aspect <= 0.6:
                ax1.set_title(f"Deterministic\nIter {it_d} | f₀ = {obj_d[hd]:.1f}", fontsize=9.5, pad=6)
            else:
                ax1.set_title(f"Deterministic (Iter {it_d}, f₀={obj_d[hd]:.2f})", fontsize=10, pad=6)
            ax1.set_xticks([]); ax1.set_yticks([])

            ax2.imshow(rho_r, cmap=cmap, vmin=0.0, vmax=1.0, interpolation="bilinear")
            if aspect <= 0.6:
                ax2.set_title(f"{rob_subtitle}\nIter {it_r} | Obj = {obj_r[hr]:.1f}", fontsize=9.5, pad=6)
            else:
                ax2.set_title(f"{rob_subtitle} (Iter {it_r}, Obj={obj_r[hr]:.2f})", fontsize=10, pad=6)
            ax2.set_xticks([]); ax2.set_yticks([])

            fig.tight_layout(rect=[0, 0, 1, 0.92], w_pad=2.2)
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            img_rgb = Image.fromarray(rgba[:, :, :3].copy())
            frames.append(img_rgb.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
            plt.close(fig)

    # --- Sub-step 3: Save looping comparison GIF with extended hold on final designs ---
    durations = [int(1000 / fps)] * len(frames)
    if durations:
        durations[-1] = 2400

    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return gif_path
