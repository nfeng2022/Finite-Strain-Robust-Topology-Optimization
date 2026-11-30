"""Generate publication-grade 2D design problem setup schematics for README.md.

Creates three vector-crisp engineering diagrams under docs/figures/:
  1. compression_block_setup.png  (Example 1: 300 x 300 mm Compression Block)
  2. clamped_beam_setup.png       (Example 2: 300 x 100 mm Clamped Beam)
  3. pinned_column_setup.png      (Example 3: 1200 x 3600 mm Pinned Column)

All dimensions, solid non-design regions, boundary conditions, applied loads,
and uncertainty settings match the FEAP mesh files, model property cards, and
N. Feng, G. Zhang, and K. Khandelwal, IJNME 2025; 126:e70143.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

# =============================================================================
# Unified Publication Color Palette & Typography
# =============================================================================
C_DOMAIN_FILL = "#DCE8F5"
C_DOMAIN_EDGE = "#1E3A5F"
C_SOLID_FILL = "#374151"
C_SOLID_EDGE = "#111827"
C_LOAD = "#C81E1E"
C_SUPPORT = "#1F2937"
C_SUPPORT_FILL = "#E5E7EB"
C_SYM = "#2563EB"
C_DIM = "#334155"
C_CARD_BG = "#F8FAFC"
C_CARD_EDGE = "#CBD5E1"
C_HEADER = "#1E3A5F"
C_TEXT = "#0F172A"
C_SUBTEXT = "#475569"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "none",
})

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# Reusable Engineering Drawing Primitives
# =============================================================================

def draw_clamped_wall(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    side: str = "bottom",
    hatch_len: float = 12.0,
    n_hatches: int = 24,
) -> None:
    """Draw a mechanical clamped boundary (heavy line + 45-deg ground hatch)."""
    ax.plot([x0, x1], [y0, y1], color=C_SUPPORT, lw=2.4, solid_capstyle="butt", zorder=6)
    ts = np.linspace(0.02, 0.98, n_hatches)
    if side == "bottom":
        for t in ts:
            px = x0 + t * (x1 - x0)
            ax.plot([px, px - 0.65 * hatch_len], [y0, y0 - hatch_len], color=C_SUPPORT, lw=1.05, zorder=5)
    elif side == "left":
        for t in ts:
            py = y0 + t * (y1 - y0)
            ax.plot([x0, x0 - hatch_len], [py, py - 0.65 * hatch_len], color=C_SUPPORT, lw=1.05, zorder=5)
    elif side == "right":
        for t in ts:
            py = y0 + t * (y1 - y0)
            ax.plot([x0, x0 + hatch_len], [py, py - 0.65 * hatch_len], color=C_SUPPORT, lw=1.05, zorder=5)


def draw_pin_support(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    hatch_h: float | None = None,
) -> None:
    """Draw a standard mechanical pin support (triangle + hinge circle + ground hatch)."""
    if hatch_h is None:
        hatch_h = 0.45 * h
    tri = Polygon(
        [[cx, cy], [cx - 0.5 * w, cy - h], [cx + 0.5 * w, cy - h]],
        closed=True,
        facecolor=C_SUPPORT_FILL,
        edgecolor=C_SUPPORT,
        lw=1.7,
        zorder=7,
    )
    ax.add_patch(tri)
    r_pin = 0.14 * h
    ax.add_patch(Circle((cx, cy), r_pin, facecolor="white", edgecolor=C_SUPPORT, lw=1.6, zorder=8))
    gx0, gx1 = cx - 0.72 * w, cx + 0.72 * w
    gy = cy - h
    ax.plot([gx0, gx1], [gy, gy], color=C_SUPPORT, lw=2.0, zorder=7)
    for t in np.linspace(0.08, 0.94, 7):
        px = gx0 + t * (gx1 - gx0)
        ax.plot([px, px - 0.55 * hatch_h], [gy, gy - hatch_h], color=C_SUPPORT, lw=1.0, zorder=6)


def draw_side_roller_support(
    ax: plt.Axes,
    cx: float,
    cy: float,
    w: float,
    h: float,
    side: str = "right",
) -> None:
    """Draw a vertical-guide roller restraining ux=0 while permitting free uy."""
    sgn = 1.0 if side == "right" else -1.0
    tri = Polygon(
        [[cx, cy], [cx + sgn * w, cy + 0.5 * h], [cx + sgn * w, cy - 0.5 * h]],
        closed=True,
        facecolor=C_SUPPORT_FILL,
        edgecolor=C_SUPPORT,
        lw=1.6,
        zorder=7,
    )
    ax.add_patch(tri)
    r_pin = 0.14 * h
    ax.add_patch(Circle((cx, cy), r_pin, facecolor="white", edgecolor=C_SUPPORT, lw=1.5, zorder=8))
    r_wheel = 0.16 * h
    wx = cx + sgn * (w + r_wheel)
    for wy in (cy - 0.28 * h, cy + 0.28 * h):
        ax.add_patch(Circle((wx, wy), r_wheel, facecolor="white", edgecolor=C_SUPPORT, lw=1.4, zorder=8))
    gx = cx + sgn * (w + 2.0 * r_wheel)
    gy0, gy1 = cy - 0.72 * h, cy + 0.72 * h
    ax.plot([gx, gx], [gy0, gy1], color=C_SUPPORT, lw=2.0, zorder=7)
    hatch_l = 0.42 * w
    for t in np.linspace(0.08, 0.94, 6):
        py = gy0 + t * (gy1 - gy0)
        ax.plot([gx, gx + sgn * hatch_l], [py, py - 0.55 * hatch_l], color=C_SUPPORT, lw=1.0, zorder=6)


def draw_dim_line(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    text: str,
    offset: float = 0.0,
    orientation: str = "horizontal",
    ext_gap: float = 4.0,
    ext_over: float = 5.0,
    text_offset: float = 0.0,
    fontsize: float = 10.0,
    text_rot: float = 0.0,
) -> None:
    """Draw an engineering dimension line with extension ticks and double-headed arrow."""
    x0, y0 = p0
    x1, y1 = p1
    if orientation == "horizontal":
        yd = y0 + offset
        sgn = 1.0 if offset >= 0 else -1.0
        if abs(offset) > ext_gap:
            ax.plot([x0, x0], [y0 + sgn * ext_gap, yd + sgn * ext_over], color=C_DIM, lw=0.85, zorder=3)
            ax.plot([x1, x1], [y1 + sgn * ext_gap, yd + sgn * ext_over], color=C_DIM, lw=0.85, zorder=3)
        arrow = FancyArrowPatch(
            (x0, yd), (x1, yd),
            arrowstyle="<|-|>", mutation_scale=10, lw=1.1, color=C_DIM, zorder=4,
        )
        ax.add_patch(arrow)
        ax.text(
            0.5 * (x0 + x1), yd + text_offset, text,
            ha="center", va="center", fontsize=fontsize, color=C_TEXT, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=2.0), zorder=9,
        )
    else:
        xd = x0 + offset
        sgn = 1.0 if offset >= 0 else -1.0
        if abs(offset) > ext_gap:
            ax.plot([x0 + sgn * ext_gap, xd + sgn * ext_over], [y0, y0], color=C_DIM, lw=0.85, zorder=3)
            ax.plot([x1 + sgn * ext_gap, xd + sgn * ext_over], [y1, y1], color=C_DIM, lw=0.85, zorder=3)
        arrow = FancyArrowPatch(
            (xd, y0), (xd, y1),
            arrowstyle="<|-|>", mutation_scale=10, lw=1.1, color=C_DIM, zorder=4,
        )
        ax.add_patch(arrow)
        ax.text(
            xd + text_offset, 0.5 * (y0 + y1), text,
            ha="center", va="center", rotation=text_rot, fontsize=fontsize, color=C_TEXT, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="none", pad=2.0), zorder=9,
        )


def draw_coord_triad(ax: plt.Axes, ox: float, oy: float, length: float, fontsize: float = 10.0) -> None:
    """Draw a clean 2D (x, y) coordinate triad."""
    ax.add_patch(FancyArrowPatch((ox, oy), (ox + length, oy), arrowstyle="-|>", mutation_scale=10, lw=1.5, color=C_TEXT, zorder=9))
    ax.add_patch(FancyArrowPatch((ox, oy), (ox, oy + length), arrowstyle="-|>", mutation_scale=10, lw=1.5, color=C_TEXT, zorder=9))
    ax.text(ox + length + 0.18 * length, oy, r"$x$", ha="left", va="center", fontsize=fontsize, color=C_TEXT, fontweight="bold")
    ax.text(ox, oy + length + 0.18 * length, r"$y$", ha="center", va="bottom", fontsize=fontsize, color=C_TEXT, fontweight="bold")


def draw_distributed_down_load(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y_edge: float,
    arrow_h: float,
    n_arrows: int = 9,
    lw: float = 1.4,
    mutation_scale: float = 11.0,
) -> None:
    """Draw uniformly distributed downward force arrows with a top distribution bar."""
    y_top = y_edge + arrow_h
    ax.plot([x0, x1], [y_top, y_top], color=C_LOAD, lw=2.0, zorder=8)
    for px in np.linspace(x0, x1, n_arrows):
        arr = FancyArrowPatch(
            (px, y_top), (px, y_edge),
            arrowstyle="-|>", mutation_scale=mutation_scale, lw=lw, color=C_LOAD, zorder=8,
            shrinkA=0, shrinkB=0,
        )
        ax.add_patch(arr)


def draw_legend_card(
    ax: plt.Axes,
    title: str,
    sections: list[tuple[str, list[str]]],
    show_swatches: bool = True,
) -> None:
    """Render a clean engineering specification card inside an axis (0..1 coords)."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    card = FancyBboxPatch(
        (0.01, 0.01), 0.98, 0.98,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor=C_CARD_BG, edgecolor=C_CARD_EDGE, lw=1.3, zorder=1,
    )
    ax.add_patch(card)

    header = FancyBboxPatch(
        (0.01, 0.895), 0.98, 0.095,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor=C_HEADER, edgecolor=C_HEADER, lw=1.0, zorder=2,
    )
    ax.add_patch(header)
    ax.add_patch(Rectangle((0.0, 0.885), 1.0, 0.03, facecolor=C_HEADER, edgecolor="none", zorder=2))
    ax.text(0.5, 0.94, title, ha="center", va="center", color="white", fontsize=10.8, fontweight="bold", zorder=3)

    y = 0.855
    if show_swatches:
        ax.text(0.05, y, "LEGEND", fontsize=8.4, fontweight="bold", color=C_HEADER, va="top")
        y -= 0.042
        ax.add_patch(Rectangle((0.055, y - 0.024), 0.065, 0.030, facecolor=C_DOMAIN_FILL, edgecolor=C_DOMAIN_EDGE, lw=1.2))
        ax.text(0.135, y - 0.009, "Design domain", fontsize=8.7, color=C_TEXT, va="center")
        ax.add_patch(Rectangle((0.50, y - 0.024), 0.065, 0.030, facecolor=C_SOLID_FILL, edgecolor=C_SOLID_EDGE, hatch="////", lw=1.1))
        ax.text(0.58, y - 0.009, "Solid non-design", fontsize=8.7, color=C_TEXT, va="center")
        y -= 0.048
        ax.add_patch(FancyArrowPatch((0.055, y - 0.009), (0.120, y - 0.009), arrowstyle="-|>", mutation_scale=9, lw=1.8, color=C_LOAD))
        ax.text(0.135, y - 0.009, "Applied load", fontsize=8.7, color=C_TEXT, va="center")
        ax.plot([0.50, 0.565], [y - 0.009, y - 0.009], color=C_SYM, ls="-.", lw=1.4)
        ax.text(0.58, y - 0.009, "Symmetry axis", fontsize=8.7, color=C_TEXT, va="center")
        y -= 0.042
        ax.plot([0.04, 0.96], [y, y], color=C_CARD_EDGE, lw=0.9)
        y -= 0.028

    for sec_title, lines in sections:
        ax.text(0.05, y, sec_title, fontsize=8.4, fontweight="bold", color=C_HEADER, va="top")
        y -= 0.036
        for ln in lines:
            ax.text(0.062, y, f"•  {ln}", fontsize=8.5, color=C_TEXT, va="top")
            y -= 0.040
        y -= 0.015


# =============================================================================
# Figure 1: Example 1 — Compression Block (300 x 300 mm)
# =============================================================================

def generate_compression_block() -> Path:
    fig = plt.figure(figsize=(11.8, 6.2), dpi=240, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.38, 1.0], wspace=0.04, left=0.02, right=0.98, top=0.90, bottom=0.05)
    fig.suptitle(
        "Example 1: Compression Block — Design Problem Setup (Section 7.1, RD-10)",
        fontsize=13.5, fontweight="bold", color=C_TEXT, y=0.96,
    )

    ax = fig.add_subplot(gs[0, 0])
    ax.set_aspect("equal")
    ax.axis("off")

    L, H = 300.0, 300.0
    t_solid_vis = 9.0  # Visually crisp band; exact height 3.75 mm annotated

    # Design domain
    ax.add_patch(Rectangle((0, 0), L, H - t_solid_vis, facecolor=C_DOMAIN_FILL, edgecolor="none", zorder=1))
    # Top solid non-design layer
    ax.add_patch(
        Rectangle(
            (0, H - t_solid_vis), L, t_solid_vis,
            facecolor=C_SOLID_FILL, edgecolor=C_SOLID_EDGE, hatch="////", lw=1.1, zorder=2,
        )
    )
    # Outer boundary frame
    ax.add_patch(Rectangle((0, 0), L, H, facecolor="none", edgecolor=C_DOMAIN_EDGE, lw=2.0, zorder=4))

    # Vertical symmetry axis (type 21) — kept below the masked domain text box
    ax.plot([0.5 * L, 0.5 * L], [-14, H + 52], color=C_SYM, ls="-.", lw=1.35, zorder=5)
    ax.text(0.5 * L + 8, 38, "Symmetry\naxis (21)", fontsize=8.6, color=C_SYM, ha="left", va="center", fontweight="bold", zorder=7)

    # Label inside domain (zorder=8 with opaque domain-colored mask so symmetry line does not cross text)
    ax.text(
        0.5 * L, 0.50 * H,
        "Design Domain\n" + r"$300 \times 300\ \mathrm{mm}$" + "\n" + r"($t = 10\ \mathrm{mm}$, plane strain)",
        ha="center", va="center", fontsize=10.2, color=C_DOMAIN_EDGE, fontweight="bold",
        bbox=dict(facecolor=C_DOMAIN_FILL, edgecolor="none", alpha=1.0, pad=5.0), zorder=8,
    )

    # Bottom clamped BC (ux = uy = 0)
    draw_clamped_wall(ax, 0.0, 0.0, L, 0.0, side="bottom", hatch_len=13.0, n_hatches=26)
    ax.text(0.5 * L, -24.0, r"Fixed base: $u_x = u_y = 0$ ($y = 0$)", ha="center", va="top", fontsize=9.5, color=C_SUPPORT, fontweight="bold")

    # Top uniformly distributed downward load
    draw_distributed_down_load(ax, 0.0, L, H, arrow_h=38.0, n_arrows=11, lw=1.5, mutation_scale=11)
    ax.text(
        0.5 * L, H + 46.0,
        r"Uniform compressive load: $F_y = -12.88\ \mathrm{N}$",
        ha="center", va="bottom", fontsize=10.2, color=C_LOAD, fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=9,
    )

    # Callout for thin 3.75 mm solid non-design top layer — plenty of right headroom
    ax.annotate(
        "Solid non-design layer\n" + r"(height = $3.75\ \mathrm{mm}$)",
        xy=(L + 2.0, H - 0.5 * t_solid_vis),
        xytext=(L + 24.0, H - 46.0),
        ha="left", va="center", fontsize=8.8, color=C_SOLID_EDGE, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SOLID_EDGE, lw=1.2, connectionstyle="arc3,rad=-0.16"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.32"),
        zorder=9,
    )

    # Dimensions
    draw_dim_line(ax, (0, 0), (L, 0), r"$300\ \mathrm{mm}$", offset=-54.0, orientation="horizontal", ext_gap=18.0, ext_over=6.0, fontsize=9.8)
    draw_dim_line(ax, (0, 0), (0, H), r"$300\ \mathrm{mm}$", offset=-38.0, orientation="vertical", ext_gap=5.0, ext_over=6.0, fontsize=9.8, text_rot=90)

    # Coordinate triad
    draw_coord_triad(ax, -78.0, -58.0, 34.0, fontsize=10.2)

    ax.set_xlim(-96, 488)
    ax.set_ylim(-78, 378)

    # Right-hand specification panel
    ax_info = fig.add_subplot(gs[0, 1])
    draw_legend_card(
        ax_info,
        "Problem Parameters & Uncertainties",
        [
            ("GEOMETRY & MATERIAL", [
                r"Domain: $300 \times 300\ \mathrm{mm}$, thickness $t = 10\ \mathrm{mm}$",
                r"Solid non-design: top $300 \times 3.75\ \mathrm{mm}$ layer",
                r"Neo-Hookean: $E_0 = 0.85\ \mathrm{MPa}$, $\nu = 0.4$, $V_f = 0.50$",
                r"Mesh: $80\times 80$ (Det) / $160\times 160$ Q4 (Robust RD-10)",
            ]),
            ("BOUNDARY CONDITIONS & LOAD", [
                r"Bottom ($y = 0$): fully clamped ($u_x = u_y = 0$)",
                r"Top ($y = 300$): uniform load $F_y = -12.88\ \mathrm{N}$",
                r"Symmetry: vertical centerline (type 21)",
            ]),
            ("ROBUST MODE (PAPER RD-10, FIG. 20a)", [
                r"Load UQ: $\sigma_F/|F_y| = 3.95\%$ ($\mathbf{\Sigma}_P = 10^{-5}\mathbf{I}$)",
                r"Material UQ: $E \sim \mathrm{LN}(0.85,\,0.0625)$, $l_c=(20,\infty)\ \mathrm{mm}$",
                r"Geometric UQ: $\bar{\eta} \sim \mathcal{U}[0.3,\,0.8]$, $l_c=(20,\infty)\ \mathrm{mm}$",
                r"Objective: $\mathcal{F}_0 = \mathbb{E}[f_0] + \alpha\,\mathrm{Std}[f_0]$ ($\alpha = 1.0$, $m=20$)",
            ]),
        ],
    )

    out = OUT_DIR / "compression_block_setup.png"
    fig.savefig(out, dpi=240, facecolor="white")
    plt.close(fig)
    return out


# =============================================================================
# Figure 2: Example 2 — Clamped Beam (300 x 100 mm)
# =============================================================================

def generate_clamped_beam() -> Path:
    fig = plt.figure(figsize=(11.8, 6.5), dpi=240, facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 0.94], hspace=0.06, left=0.03, right=0.97, top=0.90, bottom=0.04)
    fig.suptitle(
        "Example 2: Clamped Beam — Design Problem Setup (Section 7.2 & Appendix D, RD-7)",
        fontsize=13.5, fontweight="bold", color=C_TEXT, y=0.96,
    )

    ax = fig.add_subplot(gs[0, 0])
    ax.set_aspect("equal")
    ax.axis("off")

    L, H = 300.0, 100.0
    pad_w = 10.0
    pad_h_vis = 6.5  # Visually crisp; exact 3.75 mm labeled

    # Design domain
    ax.add_patch(Rectangle((0, 0), L, H, facecolor=C_DOMAIN_FILL, edgecolor=C_DOMAIN_EDGE, lw=2.0, zorder=1))

    # Top-center solid load pad (10 x 3.75 mm)
    ax.add_patch(
        Rectangle(
            (0.5 * L - 0.5 * pad_w, H - pad_h_vis), pad_w, pad_h_vis,
            facecolor=C_SOLID_FILL, edgecolor=C_SOLID_EDGE, hatch="////", lw=1.2, zorder=3,
        )
    )

    # Domain label (cleanly in left half, away from symmetry axis)
    ax.text(
        0.24 * L, 0.50 * H,
        "Design Domain\n" + r"$300 \times 100\ \mathrm{mm}$" + "\n" + r"($t = 100\ \mathrm{mm}$, plane strain)",
        ha="center", va="center", fontsize=10.0, color=C_DOMAIN_EDGE, fontweight="bold", zorder=4,
    )

    # Vertical symmetry axis (type 21)
    ax.plot([0.5 * L, 0.5 * L], [-12, H + 42], color=C_SYM, ls="-.", lw=1.35, zorder=5)
    ax.text(0.5 * L + 6, 20.0, "Symmetry\naxis (21)", fontsize=8.8, color=C_SYM, ha="left", va="center", fontweight="bold", zorder=6)

    # Left & Right clamped walls (ux = uy = 0)
    draw_clamped_wall(ax, 0.0, 0.0, 0.0, H, side="left", hatch_len=11.0, n_hatches=12)
    draw_clamped_wall(ax, L, 0.0, L, H, side="right", hatch_len=11.0, n_hatches=12)
    ax.text(-16.0, 0.5 * H, "Clamped\n" + r"$u_x = u_y = 0$", ha="right", va="center", fontsize=9.2, color=C_SUPPORT, fontweight="bold")
    ax.text(L + 16.0, 0.5 * H, "Clamped\n" + r"$u_x = u_y = 0$", ha="left", va="center", fontsize=9.2, color=C_SUPPORT, fontweight="bold")

    # Top-center distributed downward load (Py = -810 N over 10 mm pad)
    draw_distributed_down_load(ax, 0.5 * L - 0.5 * pad_w, 0.5 * L + 0.5 * pad_w, H, arrow_h=30.0, n_arrows=5, lw=1.4, mutation_scale=10)
    ax.text(
        0.5 * L + 12.0, H + 26.0,
        r"$P_y = -810\ \mathrm{N}$" + "\n(distributed over 10 mm pad)",
        ha="left", va="center", fontsize=9.6, color=C_LOAD, fontweight="bold", zorder=9,
    )

    # Callout for solid non-design load pad
    ax.annotate(
        "Solid non-design pad\n" + r"($10 \times 3.75\ \mathrm{mm}$)",
        xy=(0.5 * L - 0.5 * pad_w, H - 0.5 * pad_h_vis),
        xytext=(0.5 * L - 88.0, H + 24.0),
        ha="center", va="center", fontsize=8.8, color=C_SOLID_EDGE, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SOLID_EDGE, lw=1.2, connectionstyle="arc3,rad=0.18"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.3"),
        zorder=9,
    )

    # Dimensions — 100 mm placed cleanly past the right "Clamped" label (offset = 92)
    draw_dim_line(ax, (0, 0), (L, 0), r"$300\ \mathrm{mm}$", offset=-24.0, orientation="horizontal", ext_gap=4.0, ext_over=4.5, fontsize=9.8)
    draw_dim_line(ax, (L, 0), (L, H), r"$100\ \mathrm{mm}$", offset=92.0, orientation="vertical", ext_gap=76.0, ext_over=5.0, fontsize=9.8, text_rot=90)

    # Coordinate triad
    draw_coord_triad(ax, -76.0, -34.0, 26.0, fontsize=10.2)

    ax.set_xlim(-96, 418)
    ax.set_ylim(-44, 154)

    # Bottom structured specification strip (2 well-padded columns inside one card)
    ax_bot = fig.add_subplot(gs[1, 0])
    ax_bot.set_xlim(0, 1)
    ax_bot.set_ylim(0, 1)
    ax_bot.axis("off")

    card = FancyBboxPatch(
        (0.01, 0.03), 0.98, 0.94,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor=C_CARD_BG, edgecolor=C_CARD_EDGE, lw=1.3, zorder=1,
    )
    ax_bot.add_patch(card)

    # Top visual legend strip
    lx = 0.04
    ly = 0.85
    ax_bot.add_patch(Rectangle((lx, ly - 0.04), 0.034, 0.08, facecolor=C_DOMAIN_FILL, edgecolor=C_DOMAIN_EDGE, lw=1.2))
    ax_bot.text(lx + 0.044, ly, "Design domain", fontsize=9.0, color=C_TEXT, va="center", fontweight="bold")
    ax_bot.add_patch(Rectangle((lx + 0.22, ly - 0.04), 0.034, 0.08, facecolor=C_SOLID_FILL, edgecolor=C_SOLID_EDGE, hatch="////", lw=1.1))
    ax_bot.text(lx + 0.264, ly, "Solid non-design pad", fontsize=9.0, color=C_TEXT, va="center", fontweight="bold")
    ax_bot.add_patch(FancyArrowPatch((lx + 0.50, ly), (lx + 0.54, ly), arrowstyle="-|>", mutation_scale=10, lw=2.0, color=C_LOAD))
    ax_bot.text(lx + 0.55, ly, "Applied load", fontsize=9.0, color=C_TEXT, va="center", fontweight="bold")
    ax_bot.plot([lx + 0.72, lx + 0.76], [ly, ly], color=C_SYM, ls="-.", lw=1.5)
    ax_bot.text(lx + 0.77, ly, "Vertical symmetry axis", fontsize=9.0, color=C_TEXT, va="center", fontweight="bold")

    ax_bot.plot([0.03, 0.97], [0.73, 0.73], color=C_CARD_EDGE, lw=1.0)
    ax_bot.plot([0.50, 0.50], [0.09, 0.69], color=C_CARD_EDGE, lw=1.0)

    # Left column: Geometry, Material & BCs (concise so plenty of margin before x = 0.50)
    ax_bot.text(0.035, 0.66, "GEOMETRY, MATERIAL & BOUNDARY CONDITIONS", fontsize=8.6, fontweight="bold", color=C_HEADER, va="top")
    left_lines = [
        r"Domain: $300 \times 100\ \mathrm{mm}$, $t = 100\ \mathrm{mm}$ ($120\times 40$ / $240\times 80$ Q4)",
        r"Solid pad: top-center $10 \times 3.75\ \mathrm{mm}$ ($x \in [145,\,155]$)",
        r"Neo-Hookean: $E_0 = 10\ \mathrm{MPa}$, $\nu = 0.4$, $V_f = 0.20$",
        r"BCs & Load: ends clamped ($u_x=u_y=0$); $P_y=-810\ \mathrm{N}$",
    ]
    for i, ln in enumerate(left_lines):
        ax_bot.text(0.04, 0.55 - i * 0.125, f"•  {ln}", fontsize=8.4, color=C_TEXT, va="top")

    # Right column: Robust UQ Settings (RD-7, Fig. A9a)
    ax_bot.text(0.525, 0.66, "ROBUST OPTIMIZATION SETTINGS (PAPER RD-7, FIG. A9a)", fontsize=8.6, fontweight="bold", color=C_HEADER, va="top")
    right_lines = [
        r"Load UQ: $\sigma_P / |P_y| = 6.67\%$ ($\mathbf{\Sigma}_P = 36\mathbf{I}$)",
        r"Material UQ: $E \sim \mathrm{Lognormal}(10,\,4)$, $l_c = (90,\,\infty)\ \mathrm{mm}$",
        r"Random variables: $m = 5$ (2 load + 3 material KL modes)",
        r"Objective: $\mathcal{F}_0 = \mathbb{E}[f_0] + \alpha\,\mathrm{Std}[f_0]$ with $\alpha = 0.0$",
    ]
    for i, ln in enumerate(right_lines):
        ax_bot.text(0.53, 0.55 - i * 0.125, f"•  {ln}", fontsize=8.4, color=C_TEXT, va="top")

    out = OUT_DIR / "clamped_beam_setup.png"
    fig.savefig(out, dpi=240, facecolor="white")
    plt.close(fig)
    return out


# =============================================================================
# Figure 3: Example 3 — 2D Pinned Column (1200 x 3600 mm)
# =============================================================================

def generate_pinned_column() -> Path:
    fig = plt.figure(figsize=(12.2, 7.6), dpi=240, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.04, left=0.02, right=0.98, top=0.91, bottom=0.04)
    fig.suptitle(
        "Example 3: Pinned Column — Design Problem Setup (Section 7.3.1, RD-2)",
        fontsize=13.5, fontweight="bold", color=C_TEXT, y=0.965,
    )

    ax = fig.add_subplot(gs[0, 0])
    ax.set_aspect("equal")
    ax.axis("off")

    L, H = 1200.0, 3600.0
    pad_w = 150.0
    pad_h = 88.0

    # Design domain
    ax.add_patch(Rectangle((0, 0), L, H, facecolor=C_DOMAIN_FILL, edgecolor=C_DOMAIN_EDGE, lw=2.0, zorder=1))

    # Top and bottom solid non-design end pads
    ax.add_patch(
        Rectangle(
            (0.5 * L - 0.5 * pad_w, 0.0), pad_w, pad_h,
            facecolor=C_SOLID_FILL, edgecolor=C_SOLID_EDGE, hatch="////", lw=1.2, zorder=3,
        )
    )
    ax.add_patch(
        Rectangle(
            (0.5 * L - 0.5 * pad_w, H - pad_h), pad_w, pad_h,
            facecolor=C_SOLID_FILL, edgecolor=C_SOLID_EDGE, hatch="////", lw=1.2, zorder=3,
        )
    )

    # Quarter-symmetry axes (type 41)
    ax.plot([0.5 * L, 0.5 * L], [-90, H + 110], color=C_SYM, ls="-.", lw=1.3, zorder=5)
    ax.plot([-90, L + 110], [0.5 * H, 0.5 * H], color=C_SYM, ls="-.", lw=1.3, zorder=5)
    ax.text(L + 130, 0.5 * H, "Quarter\nsymmetry\n(type 41)", fontsize=8.8, color=C_SYM, ha="left", va="center", fontweight="bold")

    # Domain label (zorder=8 with solid domain fill mask so symmetry axis doesn't strike text)
    ax.text(
        0.5 * L, 0.65 * H,
        "Design Domain\n" + r"$1200 \times 3600\ \mathrm{mm}$" + "\n" + r"($t = 100\ \mathrm{mm}$)",
        ha="center", va="center", fontsize=9.8, color=C_DOMAIN_EDGE, fontweight="bold",
        bbox=dict(facecolor=C_DOMAIN_FILL, edgecolor="none", alpha=1.0, pad=5.0), zorder=8,
    )

    # Bottom center pin support (ux = uy = 0)
    draw_pin_support(ax, 0.5 * L, 0.0, w=230.0, h=200.0, hatch_h=85.0)
    # Pin label cleanly outside right extension line with leader arrow
    ax.annotate(
        "Pin support\n" + r"$u_x = u_y = 0$",
        xy=(0.5 * L + 90.0, -135.0),
        xytext=(L + 180.0, -210.0),
        ha="left", va="center", fontsize=9.0, color=C_SUPPORT, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SUPPORT, lw=1.15, connectionstyle="arc3,rad=-0.10"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.28"),
        zorder=9,
    )

    # Top center roller support — clean compact side roller on the right side of the top solid pad
    # Place roller hinge on top edge right beside load arrows, and label cleanly outside right edge!
    roller_x = 0.5 * L + 0.5 * pad_w + 18.0
    draw_side_roller_support(ax, roller_x, H - 0.5 * pad_h, w=130.0, h=155.0, side="right")
    ax.annotate(
        "Roller support\n" + r"$u_x = 0$ ($u_y$ free)",
        xy=(roller_x + 195.0, H - 0.5 * pad_h + 20.0),
        xytext=(L + 180.0, H + 150.0),
        ha="left", va="center", fontsize=9.0, color=C_SUPPORT, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SUPPORT, lw=1.15, connectionstyle="arc3,rad=0.14"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.28"),
        zorder=9,
    )

    # Top downward compressive load (Py = -1500 N)
    draw_distributed_down_load(ax, 0.5 * L - 65.0, 0.5 * L + 65.0, H, arrow_h=340.0, n_arrows=3, lw=1.7, mutation_scale=11)
    ax.text(
        0.5 * L, H + 385.0,
        r"$P_y = -1500\ \mathrm{N}$",
        ha="center", va="bottom", fontsize=10.8, color=C_LOAD, fontweight="bold", zorder=9,
    )

    # Callouts for top & bottom solid pads — placed cleanly on the RIGHT side (zero collision with 3600 mm left dim!)
    ax.annotate(
        "Top solid pad\n" + r"($100 \times 48\ \mathrm{mm}$)",
        xy=(0.5 * L + 0.5 * pad_w, H - 0.85 * pad_h),
        xytext=(L + 180.0, H - 440.0),
        ha="left", va="center", fontsize=8.8, color=C_SOLID_EDGE, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SOLID_EDGE, lw=1.15, connectionstyle="arc3,rad=-0.14"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.28"),
        zorder=9,
    )
    ax.annotate(
        "Bottom solid pad\n" + r"($100 \times 48\ \mathrm{mm}$)",
        xy=(0.5 * L + 0.5 * pad_w, 0.5 * pad_h),
        xytext=(L + 180.0, 310.0),
        ha="left", va="center", fontsize=8.8, color=C_SOLID_EDGE, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=C_SOLID_EDGE, lw=1.15, connectionstyle="arc3,rad=0.14"),
        bbox=dict(facecolor="white", edgecolor=C_CARD_EDGE, boxstyle="round,pad=0.28"),
        zorder=9,
    )

    # Dimensions — completely unobstructed on the left and bottom!
    draw_dim_line(ax, (0, 0), (L, 0), r"$1200\ \mathrm{mm}$", offset=-385.0, orientation="horizontal", ext_gap=20.0, ext_over=40.0, fontsize=9.8)
    draw_dim_line(ax, (0, 0), (0, H), r"$3600\ \mathrm{mm}$", offset=-240.0, orientation="vertical", ext_gap=30.0, ext_over=40.0, fontsize=9.8, text_rot=90)

    # Coordinate triad — clean bottom-left
    draw_coord_triad(ax, -560.0, -400.0, 250.0, fontsize=10.2)

    ax.set_xlim(-700, 2320)
    ax.set_ylim(-510, 4220)

    # Right column: Zoomed top pad detail + Parameter & UQ Card
    gs_r = gs[0, 1].subgridspec(2, 1, height_ratios=[0.78, 1.35], hspace=0.08)

    ax_det = fig.add_subplot(gs_r[0, 0])
    ax_det.set_xlim(0, 1)
    ax_det.set_ylim(0, 1)
    ax_det.axis("off")

    det_card = FancyBboxPatch(
        (0.01, 0.02), 0.98, 0.96,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor=C_CARD_BG, edgecolor=C_CARD_EDGE, lw=1.3, zorder=1,
    )
    ax_det.add_patch(det_card)
    ax_det.text(0.5, 0.92, "END-PAD DETAIL (EXACT FEAP MESH SPANS)", ha="center", va="top", fontsize=9.0, fontweight="bold", color=C_HEADER)

    ax_det.add_patch(Rectangle((0.10, 0.14), 0.80, 0.44, facecolor=C_DOMAIN_FILL, edgecolor=C_DOMAIN_EDGE, lw=1.4, zorder=2))
    ax_det.add_patch(Rectangle((0.31, 0.35), 0.38, 0.23, facecolor=C_SOLID_FILL, edgecolor=C_SOLID_EDGE, hatch="////", lw=1.2, zorder=3))
    ax_det.text(0.50, 0.465, "Solid Pad\n" + r"$100 \times 48\ \mathrm{mm}$", ha="center", va="center", fontsize=8.3, color="white", fontweight="bold", zorder=4)
    for px in (0.43, 0.50, 0.57):
        ax_det.add_patch(FancyArrowPatch((px, 0.77), (px, 0.58), arrowstyle="-|>", mutation_scale=9, lw=1.5, color=C_LOAD, zorder=5))
        ax_det.plot(px, 0.58, "o", color=C_LOAD, ms=3.5, zorder=6)
    ax_det.plot([0.43, 0.57], [0.77, 0.77], color=C_LOAD, lw=1.7, zorder=5)
    ax_det.text(0.50, 0.80, r"$3 \times (-500\ \mathrm{N}) = -1500\ \mathrm{N}$", ha="center", va="bottom", fontsize=8.2, color=C_LOAD, fontweight="bold")
    ax_det.annotate("", xy=(0.31, 0.24), xytext=(0.69, 0.24), arrowprops=dict(arrowstyle="<|-|>", color=C_DIM, lw=1.0))
    ax_det.text(0.50, 0.20, r"Solid width $100\ \mathrm{mm}$ ($x \in [550,\,650]$)", ha="center", va="top", fontsize=7.9, color=C_TEXT)
    ax_det.text(0.67, 0.67, "Load / BC span:\n" + r"$40\ \mathrm{mm}$ ($x \in [580,\,620]$)", ha="left", va="center", fontsize=7.7, color=C_SUBTEXT)

    ax_info = fig.add_subplot(gs_r[1, 0])
    draw_legend_card(
        ax_info,
        "Problem Parameters & Uncertainties",
        [
            ("GEOMETRY & MATERIAL", [
                r"Domain: $1200 \times 3600\ \mathrm{mm}$, thickness $t = 100\ \mathrm{mm}$",
                r"Solid pads: top & bottom center $100 \times 48\ \mathrm{mm}$",
                r"Neo-Hookean: $E_0 = 3.0\ \mathrm{MPa}$, $\nu = 0.4$, $V_f = 0.25$",
                r"Mesh: $60 \times 180$ Q4 elements ($r = 36\ \mathrm{mm}$)",
            ]),
            ("BOUNDARY CONDITIONS & LOAD", [
                r"Bottom center ($x \in [580,620],\,y=0$): Pin ($u_x = u_y = 0$)",
                r"Top center ($x \in [580,620],\,y=3600$): Roller ($u_x = 0$)",
                r"Applied load: $P_y = -1500\ \mathrm{N}$ at top-center span",
            ]),
            ("ROBUST MODE (PAPER RD-2, FIG. 38b)", [
                r"Material UQ: $E \sim \mathrm{LN}(3.0,\,0.5625)$, $l_c=(100,\infty)\ \mathrm{mm}$",
                r"KL expansion: $m = 7$ modes ($>91.5\%$ variance)",
                r"Objective: $\mathcal{F}_0 = \mathbb{E}[f_0] + \alpha\,\mathrm{Std}[f_0]$ ($\alpha = 1.0$)",
            ]),
        ],
    )

    out = OUT_DIR / "pinned_column_setup.png"
    fig.savefig(out, dpi=240, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = generate_compression_block()
    p2 = generate_clamped_beam()
    p3 = generate_pinned_column()
    print("Generated 2D setup figures:")
    for p in (p1, p2, p3):
        print(f"  - {p}")
