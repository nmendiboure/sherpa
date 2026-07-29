#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Supplementary figure: QMC (Sobol) design used by SHERPA.

Three conceptual panels, single row, A4 text width:

    A  Space-filling property     random uniform vs scrambled Sobol
    B  Continuous Sobol -> discrete parameter grid  (snapping + collisions)
    C  Sequentially extensible design               S[0:N] + S[N:2N] = S[0:2N]

Only the *concept* is illustrated; the panels use the same construction as
sherpa (`Sobol(d, scramble=True, seed=...)`, `fast_forward(cursor_start)`,
`i_j = floor(u_j * m_j)`, `theta_j = G_j[i_j]`).
"""

from __future__ import annotations

import matplotlib as mpl

mpl.use("agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, Rectangle
from scipy.stats import qmc

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #

MPL_CARLITO_FONT = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Carlito"],
    "font.cursive": ["Carlito"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Carlito",
    "mathtext.it": "Carlito:italic",
    "mathtext.bf": "Carlito:bold",
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# figure geometry (inches) -- A4 text width is ~ 6.9 in (175 mm)
FIG_WIDTH = 7.0
FIG_HEIGHT = 2.35
WIDTH_RATIOS = (1.0, 1.0, 1.25, 1.25)
WSPACE = 0.30
MARGINS = dict(left=0.015, right=0.985, bottom=0.02, top=0.86)

# sampling
SEED = 20240917          # fixed scramble seed, shared by every batch
DIM = 6                  # design dimension in sherpa (only 2 axes are shown)
N_A = 256                # points in panel A
N_BATCH = 128            # points per batch in panel C (power of 2)
GRID_B = 5               # grid levels per axis in panel B
CURSOR_B = 147           # cursor offset used for panel B
GRID_C = 16              # grid levels per axis in panel C
N_SNAP = 8               # continuous points drawn in panel B

# colours
C_RANDOM = "#9aa0a6"
C_SOBOL = "#2f6fb2"
C_BATCH1 = "#2f6fb2"
C_BATCH2 = "#e07b39"
C_GRID = "#d8d8d8"
C_OPEN = "#8b8b8b"
C_CLASH = "#c0392b"
C_CELL_BG = "#eef3f9"
C_CLASH_BG = "#fbeceb"
C_TEXT = "#222222"

# markers
MS_CLOUD = 3.2           # panel A
MS_POINT = 4.5           # panels B, C
LW_GRID = 0.5
LW_SPINE = 0.8


# --------------------------------------------------------------------------- #
# Sampling helpers (mirror the sherpa implementation)
# --------------------------------------------------------------------------- #

def sobol_batch(n: int, cursor_start: int = 0, d: int = DIM, seed: int = SEED) -> np.ndarray:
    """Return `n` points of the *same* scrambled Sobol stream, starting at `cursor_start`."""
    engine = qmc.Sobol(d=d, scramble=True, seed=seed)
    if cursor_start:
        engine.fast_forward(cursor_start)
    return engine.random(n)


def u_to_index(u: np.ndarray, m: int) -> np.ndarray:
    """u in [0,1)^d  ->  grid index  i_j = floor(u_j * m_j)."""
    return np.clip(np.floor(u * m).astype(int), 0, m - 1)


def index_to_value(i: np.ndarray, m: int) -> np.ndarray:
    """Allowed parameter value G_j[i_j]; here G_j = cell centres of a regular grid."""
    return (i + 0.5) / m


# --------------------------------------------------------------------------- #
# Axes cosmetics
# --------------------------------------------------------------------------- #

def square_axes(ax, label_x=r"$p_1$", label_y=r"$p_2$", pad=0.02):
    ax.set_xlim(-pad, 1 + pad)
    ax.set_ylim(-pad, 1 + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(LW_SPINE)
        s.set_color("#555555")
    if label_x:
        ax.set_xlabel(label_x, labelpad=1.5, color=C_TEXT)
    if label_y:
        ax.set_ylabel(label_y, labelpad=1.5, color=C_TEXT)


def draw_grid(ax, m: int, color=C_GRID, lw=LW_GRID):
    edges = np.linspace(0, 1, m + 1)
    for e in edges:
        ax.axvline(e, color=color, lw=lw, zorder=0)
        ax.axhline(e, color=color, lw=lw, zorder=0)


def panel_label(ax, letter: str, title: str):
    ax.set_title(title, pad=6, color=C_TEXT, fontsize=9.5)
    ax.text(
        -0.02, 1.30, letter, transform=ax.transAxes,
        fontsize=12, fontweight="bold", va="top", ha="left", color="black",
    )


# --------------------------------------------------------------------------- #
# Panels
# --------------------------------------------------------------------------- #

def panel_a(ax_rand, ax_sobol):
    """Random uniform vs scrambled Sobol, same number of points."""
    rng = np.random.default_rng(SEED)
    rand = rng.random((N_A, 2))
    sob = sobol_batch(N_A)[:, :2]

    ax_rand.plot(rand[:, 0], rand[:, 1], "o", ms=MS_CLOUD, mfc=C_RANDOM,
                 mec="none", zorder=3)
    ax_sobol.plot(sob[:, 0], sob[:, 1], "o", ms=MS_CLOUD, mfc=C_SOBOL,
                  mec="none", zorder=3)

    for ax, sub in ((ax_rand, "random uniform"), (ax_sobol, "Sobol QMC")):
        square_axes(ax, label_y=r"$p_2$" if ax is ax_rand else "")
        ax.text(0.5, 1.02, sub, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=9, color=C_TEXT)

    panel_label(ax_rand, "A", "")
    ax_rand.set_title("space filling", pad=20, fontsize=9.5, color=C_TEXT,
                      loc="left", x=0.0)


def panel_b(ax):
    """Continuous Sobol point -> grid index -> allowed parameter value."""
    u = sobol_batch(N_SNAP, cursor_start=CURSOR_B)[:, :2]
    idx = u_to_index(u, GRID_B)
    snapped = index_to_value(idx, GRID_B)

    # detect collisions: two Sobol points -> same discrete combination
    keys = idx[:, 0] * GRID_B + idx[:, 1]
    _, first = np.unique(keys, return_index=True)
    dup = set(np.setdiff1d(np.arange(len(keys)), first).tolist())
    clash_cells = {tuple(idx[k]) for k in dup}

    # cells hit by at least one point are shaded
    step = 1.0 / GRID_B
    for cell in {tuple(i) for i in idx}:
        face = C_CLASH_BG if cell in clash_cells else C_CELL_BG
        ax.add_patch(
            Rectangle((cell[0] * step, cell[1] * step), step, step,
                      facecolor=face, edgecolor="none", zorder=0)
        )

    draw_grid(ax, GRID_B, color="#c6c6c6", lw=0.6)

    # every allowed combination of the discrete grid
    g = index_to_value(np.arange(GRID_B), GRID_B)
    gx, gy = np.meshgrid(g, g)
    ax.plot(gx.ravel(), gy.ravel(), "o", ms=MS_POINT - 0.5, mfc="white",
            mec="#b0b0b0", mew=0.7, zorder=2)

    for k in range(len(u)):
        col = C_CLASH if k in dup or tuple(idx[k]) in clash_cells else C_SOBOL
        ax.plot(u[k, 0], u[k, 1], "o", ms=MS_POINT - 0.5, mfc="white",
                mec=C_OPEN, mew=1.0, zorder=4)
        ax.add_patch(
            FancyArrowPatch(
                (u[k, 0], u[k, 1]), (snapped[k, 0], snapped[k, 1]),
                arrowstyle="-|>", mutation_scale=7, lw=0.9,
                color=col, shrinkA=2.5, shrinkB=3.0, zorder=3,
            )
        )
        ax.plot(snapped[k, 0], snapped[k, 1], "o", ms=MS_POINT + 0.7,
                mfc=col, mec="white", mew=0.6, zorder=5)

    square_axes(ax, label_x=r"$i_1$", label_y=r"$i_2$")
    ticks = index_to_value(np.arange(GRID_B), GRID_B)
    ax.set_xticks(ticks, [str(i) for i in range(GRID_B)])
    ax.set_yticks(ticks, [str(i) for i in range(GRID_B)])
    ax.tick_params(length=0, pad=1.5, labelsize=7, colors="#777777")

    panel_label(ax, "B", "")
    ax.set_title("discretization", pad=20, fontsize=9.5, color=C_TEXT,
                 loc="left", x=0.0)
    ax.text(0.5, 1.02,
            r"$u_j \rightarrow i_j = \lfloor u_j m_j \rfloor \rightarrow \theta_j = G_j[i_j]$",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.5, color=C_TEXT)


def panel_c(ax):
    """Same Sobol stream, consecutive cursors: S[0:N] + S[N:2N] = S[0:2N]."""
    draw_grid(ax, GRID_C)

    b1 = index_to_value(u_to_index(sobol_batch(N_BATCH, 0)[:, :2], GRID_C), GRID_C)
    b2 = index_to_value(u_to_index(sobol_batch(N_BATCH, N_BATCH)[:, :2], GRID_C), GRID_C)

    ax.plot(b1[:, 0], b1[:, 1], "o", ms=MS_POINT, mfc=C_BATCH1, mec="none",
            zorder=3, label=r"$S[0\!:\!N]$")
    ax.plot(b2[:, 0], b2[:, 1], "o", ms=MS_POINT, mfc=C_BATCH2, mec="none",
            zorder=4, label=r"$S[N\!:\!2N]$")

    square_axes(ax)
    panel_label(ax, "C", "")
    ax.set_title("extensibility", pad=20, fontsize=9.5, color=C_TEXT,
                 loc="left", x=0.0)
    ax.text(0.5, 1.02, r"$S[0\!:\!N] \;+\; S[N\!:\!2N] \;=\; S[0\!:\!2N]$",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=C_TEXT)

    leg = ax.legend(loc="lower right", frameon=True, handletextpad=0.3,
                    borderpad=0.3, fontsize=7.5, markerscale=0.9)
    leg.get_frame().set_linewidth(0.5)
    leg.get_frame().set_edgecolor("#cccccc")
    leg.get_frame().set_facecolor("white")
    leg.get_frame().set_alpha(0.9)


# --------------------------------------------------------------------------- #
# Figure
# --------------------------------------------------------------------------- #

def build_figure() -> plt.Figure:
    fig = plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))
    gs = GridSpec(1, 4, figure=fig, width_ratios=WIDTH_RATIOS, wspace=WSPACE, **MARGINS)

    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[0, 1])
    ax_b = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[0, 3])

    panel_a(ax_a1, ax_a2)
    panel_b(ax_b)
    panel_c(ax_c)
    return fig


def main() -> None:
    mpl.rcParams.update(MPL_CARLITO_FONT)
    fig = build_figure()
    for ext in ("pdf", "png"):
        fig.savefig(f"qmc_design_figure.{ext}", dpi=600, transparent=False)
    plt.close(fig)


if __name__ == "__main__":
    main()
