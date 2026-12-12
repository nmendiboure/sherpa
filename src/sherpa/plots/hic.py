"""The Hi-C map a kmerus is built on.
"""

import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec

from sherpa.plots.style import (
    CHR_COLORS_HEX,
    DEFAULT_COLOR_SCALE,
    ROMAN,
)


def plot_hic_map(
        mat: np.ndarray,
        bins: List[str],
        title: str = "",
        outpath: str = "",
        log_scale: bool = False,
        balanced: bool = False,
        vmin: float | None = None,
        vmax: float | None = None,
        width: int = 24,
        height: int = 18,
        dpi: int = 300,
        color_scale: str = DEFAULT_COLOR_SCALE,
        plot_format: str = "png"
) -> None:
    def _log10_1p(x: np.ndarray) -> np.ndarray:
        return np.log1p(x) / np.log(10)

    def _log10(x: np.ndarray) -> np.ndarray:
        return np.log10(x)

    # ---------- 1) matrice (log-scale éventuel) ----------
    z = np.asarray(mat, dtype=float)

    if log_scale:
        # Balanced matrices have values << 1: log1p(x) ≈ x gives no dynamic range.
        # Use log10 directly; raw count matrices use log1p to handle zeros gracefully.
        _transform = _log10 if balanced else _log10_1p
        with np.errstate(invalid="ignore", divide="ignore"):
            z = _transform(z)

        if vmin is not None and vmin > 0:
            vmin_plot = float(_transform(np.array([vmin], dtype=float))[0])
        else:
            finite = z[np.isfinite(z)]
            vmin_plot = float(np.nanpercentile(finite, 1)) if finite.size else 0.0

        if vmax is not None:
            vmax_plot = float(_transform(np.array([vmax], dtype=float))[0])
        else:
            finite = z[np.isfinite(z)]
            vmax_plot = float(np.nanpercentile(finite, 99.5)) if finite.size else 1.0
    else:
        finite = z[np.isfinite(z)]
        if vmin is None:
            vmin_plot = float(np.nanpercentile(finite, 1)) if finite.size else 0.0
        else:
            vmin_plot = vmin

        if vmax is None:
            vmax_plot = float(np.nanpercentile(finite, 99.5)) if finite.size else 1.0
        else:
            vmax_plot = vmax

    z = np.ma.masked_invalid(z)
    # ---------- 2) couleurs & ticks ----------
    n = len(bins)
    x_colors, ticks, pos = [], [], []
    prev, start = None, 0
    for i, b in enumerate(bins):
        c = int(b.split(":")[0])
        x_colors.append(CHR_COLORS_HEX[(c-1) % len(CHR_COLORS_HEX)])
        if prev is None or prev != c:
            if prev is not None:
                pos.append((i + start)/2)
            ticks.append(c)
            start, prev = i, c
    pos.append((n + start)/2)
    rgb = np.array([to_rgb(h) for h in x_colors])   # hex → RGB

    # ---------- 3) figure + GridSpec ----------
    fig = plt.figure(figsize=(width, height), dpi=dpi)
    gs = GridSpec(
        2, 3,
        width_ratios  =[0.03, 0.93, 0.02],  # colorbar + fine
        height_ratios =[0.93, 0.03],
        wspace=0.0, hspace=0.             #   <- espace minimal
    )
    ax_left = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_cbar = fig.add_subplot(gs[0, 2])
    ax_bot  = fig.add_subplot(gs[1, 1])

    # ---------- 4) barre verticale ----------
    ax_left.imshow(rgb[:, None, :], aspect='auto', interpolation='none')
    ax_left.set_xticks([]);  ax_left.set_yticks(pos)
    roman_y = [f"$\\mathit{{{ROMAN[i]}}}$" for i, _ in enumerate(ticks)]
    ax_left.set_yticklabels(roman_y, fontsize=18, va='center')
    ax_left.tick_params(axis='y', length=0, pad=4)
    for lbl, c in zip(ax_left.get_yticklabels(), ticks):
        lbl.set_color(CHR_COLORS_HEX[(c-1) % len(CHR_COLORS_HEX)])
    for s in ax_left.spines.values(): s.set_visible(False)
    ax_left.invert_xaxis()

    # ---------- 5) barre horizontale ----------
    ax_bot.imshow(rgb[None, :, :], aspect='auto', interpolation='none')
    ax_bot.set_yticks([]);  ax_bot.set_xticks(pos)
    roman_x = [f"$\\mathit{{{ROMAN[i]}}}$" for i, _ in enumerate(ticks)]
    ax_bot.set_xticklabels(roman_x, fontsize=18)
    ax_bot.tick_params(axis='x', length=0, pad=4)
    for lbl, c in zip(ax_bot.get_xticklabels(), ticks):
        lbl.set_color(CHR_COLORS_HEX[(c-1) % len(CHR_COLORS_HEX)])
    for s in ax_bot.spines.values(): s.set_visible(False)

    # ---------- 6) heatmap carrée ----------
    im = ax_heat.imshow(
        z, cmap=color_scale,
        vmin=vmin_plot,
        vmax=vmax_plot,
        origin='upper',
        aspect='equal',
        interpolation='none'
    )
    ax_heat.set_xticks([]); ax_heat.set_yticks([])
    ax_heat.set_title(title, pad=10)

    # ---------- 7) colorbar fine ----------
    fig.colorbar(im, cax=ax_cbar)
    ax_cbar.tick_params(labelsize=10)
    for s in ax_cbar.spines.values(): s.set_visible(False)

    # ---------- 8) alignements fins ----------
    fig.canvas.draw()  # positions finales
    heat_pos = ax_heat.get_position()  # bbox réelle de la matrice

    gap = 0.01  # ≈ 2 mm sur une figure 1×1
    left_w = ax_left.get_position().width
    ax_left.set_position([heat_pos.x0 - gap - left_w,
                          heat_pos.y0,
                          left_w,
                          heat_pos.height])

    # (b) barre horizontale même largeur que la matrice
    bot_h = ax_bot.get_position().height
    ax_bot.set_position([heat_pos.x0,
                         ax_bot.get_position().y0 - gap,
                         heat_pos.width,
                         bot_h])

    # (c) colorbar collée côté droit (même hauteur) :
    cbar_w = ax_cbar.get_position().width
    ax_cbar.set_position([heat_pos.x1 + gap,
                          heat_pos.y0,
                          cbar_w,
                          heat_pos.height])
    # ---------- 9) note log-scale ----------
    if log_scale:
        plt.figtext(0.99, 0.01, "Log Scale", ha='right')

    # ---------- 10) sauvegarde ----------
    if plot_format not in outpath:
        base, ext = os.path.splitext(outpath)
        outpath = f"{base}.{plot_format}"

    fig.savefig(outpath, format=plot_format, bbox_inches='tight')
    plt.close(fig)
