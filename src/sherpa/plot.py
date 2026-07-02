import math
import os
from collections import Counter
from os.path import join
from typing import List, Tuple, Dict

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from numpy import load as np_load
from numpy.lib.npyio import NpzFile

from sherpa.utils import MPL_CARLITO_FONT

mpl.rcParams.update(MPL_CARLITO_FONT)
mpl.use('agg')

DEFAULT_COLOR_SCALE = 'YlOrBr'


CHR_COLORS_HEX = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
    '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94'
]

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI"]

def _smooth_ratio(arr: np.ndarray, window: int) -> np.ndarray:
    """
    Centered rolling-median smooth. Edges use progressively smaller
    half-windows so no NaNs are introduced at the boundaries.
    window must be odd and >= 3; if even, it is incremented by 1.
    """
    if window < 3:
        return arr.copy()
    if window % 2 == 0:
        window += 1
    half = window // 2
    out = np.empty_like(arr)
    n = len(arr)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        chunk = arr[lo:hi]
        finite = chunk[np.isfinite(chunk)]
        out[i] = np.median(finite) if finite.size > 0 else np.nan
    return out


def plot_4c_profiles(
    profiles_arr    : np.ndarray,
    cis_ratio_arr   : np.ndarray,
    hours           : List[int],
    filament_name   : str,
    n_cells         : int,
    bins            : List[str],
    outdir          : str,
    ymin            : float | None = 1e-6,
    ymax            : float | None = 1e-2,
    plot_format     : str = "png",
    width           : int = 16,
    height          : int = 12,
    dpi             : int = 96,
    show_points     : bool = False
) -> None:
    """
    Plot stacked 4C-like profiles (one panel per time point) sharing the same X axis,
    plus a single chromosome color strip at the bottom.

    Right column: cis ratio distribution per time point.
      - Gray violin: distribution across contacting cells (finite values; keeps 0.0).
      - Red: median + IQR (offset left).
      - Green: mean ± SD (offset right).
      - n = number of contacting cells (finite cis ratios).
    """

    profiles = np.asarray(profiles_arr, dtype=float)
    if profiles.ndim != 2:
        raise ValueError(f"profiles must be 2D (n_panels, n_bins), got shape {profiles.shape}")

    cis_ratio = np.asarray(cis_ratio_arr, dtype=float)
    if cis_ratio.ndim == 1:
        raise ValueError(
            "cis_ratio_arr must be 2D (n_panels, n_points) to show a distribution per time point. "
            "You passed 1D."
        )
    if cis_ratio.ndim != 2:
        raise ValueError(f"cis_ratio_arr must be 2D, got shape {cis_ratio.shape}")

    n_panels = profiles.shape[0]
    if len(hours) != n_panels:
        raise ValueError(f"hours must match number of panels: {len(hours)} vs {n_panels}")
    if cis_ratio.shape[0] != n_panels:
        raise ValueError(
            f"profiles and cis_ratio must match on first dimension: {profiles.shape[0]} vs {cis_ratio.shape[0]}"
        )

    # Safety: ensure matching bin count
    n_bins = min(profiles.shape[1], len(bins))
    x = np.arange(n_bins)

    # Figure: 2 columns (profiles + cis ratio)
    fig = plt.figure(figsize=(width, height), dpi=dpi)
    gs = fig.add_gridspec(
        nrows=n_panels + 1, ncols=2,
        height_ratios=[1] * n_panels + [0.08],
        width_ratios=[16, 2.6],
        hspace=0.08,
        wspace=0.10
    )

    axes_profile = []
    axes_ratio   = []

    for i in range(n_panels):
        ax = fig.add_subplot(gs[i, 0], sharex=axes_profile[0] if axes_profile else None)
        ax.set_xticks([])
        ax.set_xlabel("")
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        axes_profile.append(ax)

        axr = fig.add_subplot(gs[i, 1])
        axes_ratio.append(axr)

    ax_chrbar = fig.add_subplot(gs[n_panels, 0], sharex=axes_profile[0])
    ax_empty  = fig.add_subplot(gs[n_panels, 1])
    ax_empty.set_axis_off()

    # ---- Prepare log-safe 4C profiles ----
    arrs_safe = []
    for i in range(n_panels):
        arr = profiles[i, :n_bins].astype(float)
        finite_mask = np.isfinite(arr) & (arr > 0)
        if np.any(finite_mask):
            min_pos = float(arr[finite_mask].min())
            eps = min_pos * 1e-3
        else:
            eps = 1e-12
        arr_safe = np.where(finite_mask, arr, eps)
        arrs_safe.append(arr_safe)

    # ---- Common y-limits for all 4C profiles (log scale) ----
    all_4c_vals = np.concatenate(arrs_safe)

    finite_pos = all_4c_vals[np.isfinite(all_4c_vals) & (all_4c_vals > 0)]
    if not ymin and not ymax:
        if finite_pos.size == 0:
            y4c_min, y4c_max = 1e-12, 1.0
        else:
            y4c_min = finite_pos.min()
            y4c_max = finite_pos.max()

        # Add log-friendly margins
        y4c_min *= 0.8
        y4c_max *= 1.2
    else:
        y4c_min = float(ymin) if ymin else 1e-12
        y4c_max = float(ymax) if ymax else 1.0

    # ---- Plot 4C panels ----
    for ax, arr_safe, h in zip(axes_profile, arrs_safe, hours):
        if show_points:
            ax.scatter(x, arr_safe, s=8, color="blue", alpha=0.7, linewidths=0)
        ax.plot(x, arr_safe, linewidth=1.2, color="blue")

        ax.set_yscale("log")
        ax.grid(True, axis="y", color="lightgray", alpha=0.7)
        ax.grid(False, axis="x")
        ax.tick_params(axis="y", labelsize=16)

        ax.text(
            0.985, 0.88, f"{h} h",
            transform=ax.transAxes,
            ha="right", va="center",
            fontsize=16, fontweight="bold", color="blue"
        )

        ax.set_ylim(y4c_min, y4c_max)

    fig.text(0.02, 0.5, "Contact frequency (log10)", rotation=90, va="center", fontsize=20)
    axes_profile[0].set_title(f"4C-like profiles  •  {filament_name}  •  {n_cells} Cells", fontsize=24, pad=10)

    # ---- Chromosome color strip ----
    x_colors = []
    chr_ticks = []
    chr_ticks_pos = []
    prev_chr = None
    chr_start = 0

    for i, b in enumerate(bins[:n_bins]):
        try:
            chr_num = int(b.split(":")[0]) - 1
        except ValueError:
            chr_num = 0

        x_colors.append(CHR_COLORS_HEX[chr_num % len(CHR_COLORS_HEX)])

        if prev_chr is None or prev_chr != chr_num:
            if prev_chr is not None:
                chr_ticks_pos.append((i + chr_start) / 2)
            chr_ticks.append(chr_num)
            chr_start = i
            prev_chr = chr_num

    chr_ticks_pos.append((n_bins + chr_start) / 2)

    def hex_to_rgb(h):
        h = h.lstrip("#")
        return [int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)]

    rgb_colors = np.array([hex_to_rgb(c) for c in x_colors]).reshape((1, n_bins, 3))
    ax_chrbar.imshow(rgb_colors, aspect="auto", extent=[0, n_bins, 0, 1])
    ax_chrbar.set_yticks([])
    ax_chrbar.set_xlim(0, n_bins)

    roman_labels = [ROMAN[c] for c in chr_ticks]
    ax_chrbar.set_xticks(chr_ticks_pos)
    ax_chrbar.set_xticklabels(roman_labels, fontsize=18)
    ax_chrbar.set_xlabel("Genomic bins", fontsize=20, labelpad=10)

    for lbl, c in zip(ax_chrbar.get_xticklabels(), chr_ticks):
        lbl.set_color(CHR_COLORS_HEX[c % len(CHR_COLORS_HEX)])
        lbl.set_fontweight("bold")

    ax_chrbar.tick_params(axis="x", length=0)
    axes_profile[0].set_xlim(0, n_bins)

    # ---- Right column: cis ratio (merged summaries on the same violin) ----
    # Keep 0.0 (100% trans), exclude only NaNs (no-contact cells).
    ymin, ymax = -0.05, 1.0

    # offsets for summaries
    x_med  = -0.22   # red: median + IQR (left)
    x_mean = +0.22   # green: mean ± SD (right)
    cap_w  = 0.12    # cap half-width

    for axr, vals in zip(axes_ratio, cis_ratio):
        v = vals[np.isfinite(vals)]
        if v.size == 0:
            axr.set_axis_off()
            continue

        v_sorted = np.sort(v)
        n_contact_cells = v_sorted.size

        # violin at x=0
        vp = axr.violinplot(
            [v_sorted],
            positions=[0.0],
            widths=0.8,
            showmeans=False,
            showmedians=False,
            showextrema=False,
        )
        for body in vp["bodies"]:
            body.set_facecolor("0.7")
            body.set_edgecolor("black")
            body.set_linewidth(0.8)
            body.set_alpha(0.9)

        # red: median + IQR (left)
        q25, q50, q75 = np.quantile(v_sorted, [0.25, 0.5, 0.75])
        axr.vlines(x_med, q25, q75, linewidth=2.0, color="red")
        axr.hlines([q25, q75], x_med - cap_w, x_med + cap_w, linewidth=2.0, color="red")
        axr.scatter([x_med], [q50], s=40, color="red", zorder=3)

        # green: mean ± SD (right)
        mean = float(np.mean(v_sorted))
        std  = float(np.std(v_sorted))
        axr.vlines(x_mean, max(0., mean - std), mean + std, linewidth=2.0, color="green")
        axr.hlines([max(0., mean - std), mean + std], x_mean - cap_w, x_mean + cap_w, linewidth=2.0, color="green")
        axr.scatter([x_mean], [mean], s=36, color="green", zorder=3)

        # cosmetics
        axr.set_ylim(ymin, ymax)
        axr.set_xlim(-0.7, 0.7)
        axr.set_xticks([])
        axr.tick_params(axis="x", bottom=False, labelbottom=False)
        axr.yaxis.set_major_locator(MultipleLocator(0.1))
        axr.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axr.grid(True, axis="y", color="lightgray", alpha=0.4)

        axr.text(
            0.98, 0.98,
            f"n = {n_contact_cells}",
            transform=axr.transAxes,
            ha="right", va="top",
            fontsize=11,
            color="black"
        )

    # compact titles + legend text
    axes_ratio[0].set_title("cis ratio", fontsize=14, pad=12)
    fig.text(
        0.84, 0.915,
        "median + IQR",
        ha="right", va="bottom",
        fontsize=12,
        color="red",
        fontweight="bold"
    )
    fig.text(
        0.85, 0.915,
        " mean ± SD",
        ha="left", va="bottom",
        fontsize=12,
        color="green",
        fontweight="bold"
    )


    # Save
    fname = f"{filament_name}_4c_profiles_stacked.{plot_format}"
    outpath = join(outdir, fname)
    fig.savefig(outpath, format=plot_format, bbox_inches="tight")
    plt.close(fig)


def plot_aggregated_dlc(
    arr             : np.array,
    donor           : str,
    filament_name   : str,
    n_cells         : int,
    outdir          : str,
    crosslinker     : int = 1,
    n_hours         : int | None = None,
    width           : int = 16,
    height          : int = 12,
    plot_format     : str = "png",
    dpi             : int = 96
) -> None:
    y = np.asarray(arr, dtype=float).ravel()
    n_tp = y.size
    if n_tp == 0 or (not np.isfinite(y).any()):
        return

    os.makedirs(outdir, exist_ok=True)


    # ---- X axis: steps or hours ----
    margin_frac = 0.02
    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        hours_per_step = float(n_hours) / float(n_tp)
        x = np.arange(n_tp, dtype=float) * hours_per_step

        x_label = "Time (hours)"
        x_limit = float(n_hours)

        # Force integer hour ticks 0..n_hours (inclusive)
        x_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

        # Small visual margin on both sides
        x_margin = x_limit * margin_frac
        x_lim_left, x_lim_right = -x_margin, x_limit + x_margin
    else:
        x = np.arange(n_tp, dtype=int)
        x_label = "Time (no. unit)"
        x_ticks = None
        x_lim_left, x_lim_right = 0.0, float(n_tp - 1)

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    ax.plot(x, y, color="darkgreen", linewidth=2.0, label=donor)

    title = (
        f"Aggregated D-loop capture (crosslink density: {crosslinker})\n"
        f"{filament_name} on {donor}\n"
        f"Normalized over {n_cells} cells"
    )

    ax.set_title(title, fontsize=22, pad=20)
    ax.set_xlabel(x_label, fontsize=20, labelpad=25)
    ax.set_ylabel("Proportion of D-loops", fontsize=20, labelpad=25)

    ax.set_xlim(x_lim_left, x_lim_right)

    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(t)) for t in x_ticks], fontsize=22)
    else:
        ax.tick_params(axis="x", labelsize=22)

    # ---- Y limits: small proportional margin below 0 ----
    y_max = float(np.nanmax(y))
    y_range = max(y_max, 1e-6)  # avoid zero-range case

    y_margin = y_range * margin_frac

    y_lim_down = -y_margin
    y_lim_up = y_max + y_margin
    ax.set_ylim(y_lim_down, y_lim_up)
    ax.tick_params(axis="y", labelsize=22)

    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    ax.grid(True, color="lightgray")

    filename = f"{filament_name}_on_{donor}_dlc_aggregated_x_{crosslinker}.{plot_format}"
    output_path = join(outdir, filename)

    plt.tight_layout()
    plt.savefig(output_path, format=plot_format, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_aggregated_dle(
    arr             : np.array,
    donor           : str,
    filament_name   : str,
    n_cells         : int,
    outdir          : str,
    n_hours         : int | None = None,
    width           : int = 16,
    height          : int = 12,
    plot_format     : str = "png",
    dpi             : int = 96,
) -> None:
    """Aggregated cumulative D-loop extension (DLE): mean number of extension
    events per cell vs time. Unlike DLC / recombination this is a COUNT, not a
    fraction -- it can (and should) exceed 1 when cells extend more than once.
    The dashed line at y=1 marks one extension per cell on average."""
    y = np.asarray(arr, dtype=float).ravel()
    n_tp = y.size
    if n_tp == 0 or (not np.isfinite(y).any()):
        return

    os.makedirs(outdir, exist_ok=True)

    margin_frac = 0.02
    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")
        hours_per_step = float(n_hours) / float(n_tp)
        x = np.arange(n_tp, dtype=float) * hours_per_step
        x_label = "Time (hours)"
        x_limit = float(n_hours)
        x_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)
        x_margin = x_limit * margin_frac
        x_lim_left, x_lim_right = -x_margin, x_limit + x_margin
    else:
        x = np.arange(n_tp, dtype=int)
        x_label = "Time (no. unit)"
        x_ticks = None
        x_lim_left, x_lim_right = 0.0, float(n_tp - 1)

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    ax.plot(x, y, color="firebrick", linewidth=2.0, label=donor)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.2)

    plateau = float(y[-1])
    ax.set_title(
        f"Aggregated cumulative D-loop extension (DLE)\n"
        f"{filament_name} on {donor}\n"
        f"Mean extensions / cell over {n_cells} cells (plateau {plateau:.2f})",
        fontsize=22, pad=20,
    )
    ax.set_xlabel(x_label, fontsize=20, labelpad=25)
    ax.set_ylabel("Cumulative extensions / cell", fontsize=20, labelpad=25)

    ax.set_xlim(x_lim_left, x_lim_right)
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(t)) for t in x_ticks], fontsize=22)
    else:
        ax.tick_params(axis="x", labelsize=22)

    y_max = max(float(np.nanmax(y)), 1.0)
    y_margin = y_max * margin_frac
    ax.set_ylim(-y_margin, y_max + y_margin)
    ax.tick_params(axis="y", labelsize=22)

    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    ax.grid(True, color="lightgray")

    filename = f"{filament_name}_on_{donor}_dle_cumulative_aggregated.{plot_format}"
    output_path = join(outdir, filename)
    plt.tight_layout()
    plt.savefig(output_path, format=plot_format, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_bins_heatmap(
        mat: np.ndarray,
        attr: str,
        bins: List[str],
        timepoints: int,
        filament_name: str,
        plots_dir: str,
        capture_every: int,
        n_hours: int | None = None,
        width: int = 16,
        height: int = 12,
        sieve: int | float = 0.,
        log_scale: bool = False,
        color_scale: str = 'viridis',
        plot_format: str = "png",
        dpi: int = 192
) -> None:

    # ---- Prepare matrix ----
    mat = mat.astype(np.float64, copy=False)

    # mask low values
    mat[mat <= sieve] = np.nan

    if log_scale:
        # optional: ensure strictly positive before log
        mat[mat <= 0] = np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.log10(mat)
        colorbar_label = "log10(counts) nts"
    else:
        z = mat
        colorbar_label = "counts (nts)"

    # ---- Dimensions ----
    n_y, n_bins = z.shape

    # ---- Figure layout ----
    fig = plt.figure(figsize=(width, height), dpi=dpi)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[0.95, 0.05],
        height_ratios=[19, 1],
        hspace=0.02,
        wspace=0.02,
    )

    ax_heat = fig.add_subplot(gs[0, 0])
    ax_cbar = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, 0])

    # ---- Heatmap ----
    # ---- Heatmap ----
    heat_extent = [0, n_bins, n_y, 0]

    finite_mask = np.isfinite(z)

    if finite_mask.any():
        vmin = np.nanmin(z)
        vmax = np.nanmax(z)

        # avoid degenerate color range
        if vmin == vmax:
            vmax = vmin + 1e-12

        im = ax_heat.imshow(
            z,
            extent=heat_extent,
            aspect="auto",
            interpolation="none",
            cmap=color_scale,
            vmin=vmin,
            vmax=vmax,
        )
    else:
        print(
            f"[plot_bins_heatmap] warning: no finite values left for "
            f"{filament_name=} {attr=} after sieve={sieve} and log_scale={log_scale}"
        )

        im = ax_heat.imshow(
            np.zeros_like(z),
            extent=heat_extent,
            aspect="auto",
            interpolation="none",
            cmap=color_scale,
            vmin=0.0,
            vmax=1.0,
        )
        ax_heat.text(
            0.5,
            0.5,
            "No data after filtering",
            transform=ax_heat.transAxes,
            ha="center",
            va="center",
            fontsize=24,
            color="white",
            fontweight="bold",
        )

    ax_heat.set_xticks([])
    ax_heat.tick_params(axis="y", labelsize=22)

    # ---- Y axis ticks: hours or no. unit ----
    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        ax_heat.set_ylabel("Time (hours)", fontsize=24)

        # Integer hour ticks (0..n_hours inclusive)
        hour_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

        # Map hour -> row coordinate in the imshow extent (0 at top, n_y at bottom)
        y_tickpos = (hour_ticks / float(n_hours)) * float(n_y)

        # Small margin before 0 and after max
        margin_frac = 0.02
        y_margin = float(n_y) * margin_frac
        ax_heat.set_ylim(n_y + y_margin, -y_margin)

        ax_heat.set_yticks(y_tickpos)
        ax_heat.set_yticklabels([str(int(h)) for h in hour_ticks], fontsize=22)

    else:
        ax_heat.set_ylabel("Time (no. unit)", fontsize=24)

        # Original behavior: ticks derived from timepoints and capture_every
        y_labels = (np.linspace(0, timepoints, 8, dtype=int) // capture_every) * capture_every
        y_tickpos = np.interp(y_labels, [0, timepoints], [0, n_y])

        ax_heat.set_yticks(y_tickpos)
        ax_heat.set_yticklabels(y_labels, fontsize=22)

    # ---- Colorbar ----
    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.ax.tick_params(labelsize=22)
    cbar.set_label(colorbar_label, fontsize=22)

    # ---- Chromosome color bar (unchanged logic) ----
    x_colors = []
    chr_ticks = []
    chr_ticks_pos = []
    prev_chr = None
    chr_start = 0

    for iib, b in enumerate(bins):
        try:
            chr_num = int(b.split(":")[0]) - 1
        except ValueError:
            chr_num = 0

        x_colors.append(CHR_COLORS_HEX[chr_num % len(CHR_COLORS_HEX)])

        if prev_chr is None or prev_chr != chr_num:
            if prev_chr is not None:
                chr_ticks_pos.append((iib + chr_start) / 2)
            chr_ticks.append(chr_num)
            chr_start = iib
            prev_chr = chr_num

    chr_ticks_pos.append((n_bins + chr_start) / 2)

    def hex_to_rgb(hex_color: str):
        hex_color = hex_color.lstrip("#")
        return [int(hex_color[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]

    rgb_colors = np.array([hex_to_rgb(c) for c in x_colors]).reshape((1, n_bins, 3))

    ax_bar.imshow(rgb_colors, aspect="auto", extent=[0, n_bins, 0, 1])
    ax_bar.set_yticks([])

    ax_bar.set_xticks(chr_ticks_pos)
    chr_roman = [f"{ROMAN[chr_num]}" for chr_num in chr_ticks]
    ax_bar.set_xticklabels(chr_roman, fontsize=22)

    for ii_l, label in enumerate(ax_bar.get_xticklabels()):
        label.set_color(CHR_COLORS_HEX[ii_l % len(CHR_COLORS_HEX)])
        label.set_fontweight("bold")

    ax_bar.tick_params(axis="x", length=0)

    # Shared x limits
    ax_heat.set_xlim(0, n_bins)
    ax_bar.set_xlim(0, n_bins)

    # ---- Title / layout / save ----
    plt.suptitle(
        f"{filament_name} {attr} contacts per chromosome bins over time",
        fontsize=28,
    )
    plt.subplots_adjust(left=0.10, right=0.9, top=0.92, bottom=0.06)

    output_path = join(plots_dir, f"{filament_name}_{attr}.{plot_format}")
    plt.savefig(output_path, format=plot_format, dpi=dpi)
    plt.close(fig)


def plot_ecdf_events(
    ecdf_dict: dict,
    filament_name: str,
    outdir: str,
    n_hours: int | None = None,
    donor: str | None = None,
    plot_format: str = "png",
    width: int = 14,
    height: int = 12,
    dpi: int = 96,
) -> None:
    """
    Plot ECDF curves for key event times.

    If donor is None:
        - use global keys: "t_1st_association", "t_1st_dloop", "t_recombination"
    If donor is not None:
        - use donor-specific keys:
          f"{donor}_t_1st_association", f"{donor}_t_1st_dloop", f"{donor}_t_recombination"

    Curves:
        - blue  : first association
        - red   : first D-loop
        - green : recombination
    """

    if donor is None:
        keys = ["t_1st_association", "t_1st_dloop", "t_recombination"]
        title = f"{filament_name} – ECDF of global events"
        suffix = "global"
    else:
        keys = [
            f"{donor}_t_1st_association",
            f"{donor}_t_1st_dloop",
            f"{donor}_t_recombination",
        ]
        title = f"{filament_name} – ECDF of events for donor {donor}"
        suffix = f"donor_{donor}"

    # Collect available curves (ignore missing keys gracefully)
    curves: List[Tuple[str, np.ndarray]] = []
    for k in keys:
        arr = ecdf_dict.get(k, None)
        if arr is None:
            continue
        arr = np.asarray(arr, dtype=float).ravel()
        if arr.size == 0:
            continue
        curves.append((k, arr))

    if not curves:
        return

    # X-axis length: assume all ECDF arrays share the same time base
    n_tp = curves[0][1].shape[0]
    if n_tp <= 1:
        return

    # ---- X axis: steps or hours ----
    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        hours_per_step = float(n_hours) / float(n_tp)
        x = np.arange(n_tp, dtype=float) * hours_per_step

        x_label = "Time (hours)"
        x_limit = float(n_hours)

        # Force integer hour ticks 0..n_hours (inclusive)
        x_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

        # Small visual margin
        margin_frac = 0.02
        x_margin = x_limit * margin_frac
        x_lim_left, x_lim_right = -x_margin, x_limit + x_margin
    else:
        x = np.arange(n_tp, dtype=int)
        x_label = "Time (no. unit)"
        x_ticks = None
        x_lim_left, x_lim_right = 0.0, float(n_tp - 1)

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    color_map = {"association": "blue", "dloop": "red", "recombination": "green"}
    label_map = {
        "association": "First association",
        "dloop": "First D-loop",
        "recombination": "Recombination",
    }

    for k, arr in curves:
        # Guard: if arrays differ in length, plot the overlapping prefix
        m = min(n_tp, arr.shape[0])
        if m <= 1:
            continue

        if "t_1st_association" in k:
            kind = "association"
        elif "t_1st_dloop" in k:
            kind = "dloop"
        elif "t_recombination" in k:
            kind = "recombination"
        else:
            continue

        ax.plot(
            x[:m],
            arr[:m],
            linewidth=2.0,
            color=color_map.get(kind, "black"),
            label=label_map.get(kind, k),
        )

    ax.set_title(title, fontsize=22, pad=20)
    ax.set_xlabel(x_label, fontsize=20, labelpad=20)
    ax.set_ylabel("Fraction of cells", fontsize=20, labelpad=20)

    ax.set_xlim(x_lim_left, x_lim_right)
    ax.set_ylim(0.0, 1.05)

    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(t)) for t in x_ticks], fontsize=18)
    else:
        ax.tick_params(axis="x", labelsize=18)

    ax.tick_params(axis="y", labelsize=18)
    ax.grid(True, color="lightgray", alpha=0.5)
    ax.legend(fontsize=18, loc="lower right")

    fig.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    fname = f"{filament_name}_ecdf_events_{suffix}.{plot_format}"
    outpath = join(outdir, fname)
    fig.savefig(outpath, format=plot_format, bbox_inches="tight")
    plt.close(fig)


def plot_period_histogram(
    mat: np.ndarray,
    unit: str,
    filament_name: str,
    n_cells: int,
    plots_dir: str,
    n_timepoints: int | None = None,
    n_hours: int | None = None,
    plot_format: str = "png",
    width: int = 14,
    height: int = 12,
    dpi: int = 96,
) -> None:

    if mat.size == 0 or not np.isfinite(mat).any():
        return

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    # Time conversion if needed
    if n_timepoints is not None and n_hours is not None:
        dt_s = round((float(n_hours) / float(n_timepoints)) * 3600.0, 4)
        dt_m = round(dt_s / 60.0, 4)
        mat = mat * dt_m

    # Histogram logic
    hist, bin_edges = np.histogram(mat, bins=100)
    bin_width = bin_edges[1] - bin_edges[0]
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    ax.bar(
        bin_centers,
        hist,
        width=bin_width,
        color="royalblue",
        alpha=0.8,
        edgecolor="black",
        linewidth=0.3,
        align="center"
    )

    # Mean and median lines
    mean_val = np.mean(mat)
    median_val = np.median(mat)
    ax.axvline(float(mean_val), color="red", linestyle="-", linewidth=2, label=f"Mean = {mean_val:.3g}")
    ax.axvline(float(median_val), color="green", linestyle="--", linewidth=2, label=f"Median = {median_val:.3g}")
    ax.legend(fontsize=10)

    # X-axis ticks
    n = 20
    data_min, data_max = np.nanmin(mat), np.nanmax(mat)
    xmin, xmax = math.floor(data_min / n) * n, math.ceil(data_max / n) * n
    data_range = xmax - xmin
    margin = data_range * 0.02
    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_xticks(np.arange(xmin, xmax + n, n))
    ax.tick_params(axis="x", labelrotation=90, labelsize=8)

    # Labels and save
    ax.set_xlabel(f"period ({unit})", fontsize=14)
    ax.set_ylabel("Frequency", fontsize=14)
    ax.set_title(f"{filament_name} period histogram ({n_cells} cells)", fontsize=16)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_yscale("log")

    plt.tight_layout()
    output_path = join(plots_dir, f"{filament_name}_dloops_period_histogram.{plot_format}")
    plt.savefig(output_path, format=plot_format)
    plt.close(fig)



def plot_bins_histogram(
    mat: np.ndarray,
    unit: str,
    filament_name: str,
    n_cells: int,
    plots_dir: str,
    plot_format: str = "png",
    width: int = 14,
    height: int = 12,
    dpi: int = 96,
) -> None:
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    # Categorical bins logic
    counts = Counter(mat)
    labels = sorted(counts.keys(), key=lambda x: (int(x.split(":")[0]), int(x.split(":")[1])))
    values = [counts[label] for label in labels]

    ax.bar(
        range(len(labels)),
        values,
        color="royalblue",
        alpha=0.8,
        edgecolor="black",
        linewidth=0.3
    )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)

    # Labels and save
    ax.set_xlabel(f"bins ({unit})", fontsize=10)
    ax.set_ylabel("Frequency", fontsize=14)
    ax.set_title(f"{filament_name} bins histogram ({n_cells} cells)", fontsize=16)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_yscale("log")

    plt.tight_layout()
    output_path = join(plots_dir, f"{filament_name}_dloops_bins_histogram.{plot_format}")
    plt.savefig(output_path, format=plot_format)
    plt.close(fig)


def plot_bins_grouped_histogram(
    mat: np.ndarray,
    unit: str,
    filament_name: str,
    donors_bins: Dict[str, List[str]],
    n_cells: int,
    plots_dir: str,
    plot_format: str = "png",
    width: int = 14,
    height: int = 12,
    dpi: int = 96,
) -> None:
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    # --- Count occurrences of each bin ---
    counts = Counter(mat)
    donors_bins_reversed = {b: d for d, bins in donors_bins.items() for b in bins}

    # --- Group counts by donor, everything else falls under genome-wide ---
    counts_grouped = {d: 0 for d in donors_bins.keys()}
    counts_grouped["Genome-wide"] = 0

    for b, c in counts.items():
        donor = donors_bins_reversed.get(b, "Genome-wide")
        counts_grouped[donor] += c

    labels = list(counts_grouped.keys())
    values = [counts_grouped[label] for label in labels]

    # --- One color per bar ---
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(labels))]

    bars = ax.bar(
        range(len(labels)),
        values,
        color=colors,
        alpha=0.9,
        edgecolor="black",
        linewidth=0.5,
    )

    # --- Annotate bars with exact D-loop counts ---
    for bar, value in zip(bars, values):
        x = bar.get_x() + bar.get_width() / 2
        y = bar.get_height()

        if value > 0:
            ax.text(
                x,
                y * 1.08,
                f"{value}",
                ha="center",
                va="bottom",
                fontsize=10,
                rotation=0,
            )

    # --- Axes and labels ---
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=10)

    ax.set_xlabel(f"Bin groups ({unit})", fontsize=14)
    ax.set_ylabel("Number of D-loops", fontsize=14)
    ax.set_title(
        f"{filament_name} grouped D-loop bin histogram ({n_cells} cells)",
        fontsize=16,
    )

    ax.tick_params(axis="y", labelsize=12)

    # --- Choose scale based on the spread of values ---
    # Log scale is only used when values span more than one order of magnitude;
    # otherwise linear is more readable. In both cases the y-axis is anchored
    # just below the smallest non-zero value so bars do not appear
    # artificially stretched from the bottom.
    non_zero = [v for v in values if v > 0]
    if non_zero:
        min_val = min(non_zero)
        max_val = max(non_zero)
        ratio = max_val / min_val if min_val > 0 else 1

        if ratio > 20:
            ax.set_yscale("log")
            ax.set_ylim(bottom=min_val * 0.5)
        else:
            ax.set_yscale("linear")
            ax.set_ylim(bottom=min_val * 0.7)

    plt.tight_layout()
    output_path = join(
        plots_dir,
        f"{filament_name}_dloops_bins_grouped_histogram.{plot_format}",
    )
    plt.savefig(output_path, format=plot_format, bbox_inches="tight")
    plt.close(fig)

def plot_size_histograms(
    sizes: np.ndarray,
    bins: np.ndarray,
    unit: str,
    filament_name: str,
    donor_names: List[str],
    donor_bins: Dict[str, List[str]],
    n_cells: int,
    plots_dir: str,
    n_bins: int = 100,
    plot_format: str = "png",
    width: int = 14,
    height: int = 12,
    dpi: int = 96,
    shared_xlim: bool = True,
) -> None:
    """
    Plot D-loop size distribution histograms for multiple groups:

    - "All": all D-loops
    - Per donor: D-loops whose bin belongs to a given donor
    - "Genome-wide": D-loops not assigned to any donor

    The function is robust to:
    - empty groups
    - NaN values
    - constant-valued distributions (avoids matplotlib xlim warnings)
    """

    tick_step = 40

    # --- Precompute donor bin sets ---
    donor_bin_sets: Dict[str, set[str]] = {
        donor: set(donor_bins.get(donor, [])) for donor in donor_names
    }

    all_donor_bins: set[str] = set().union(*donor_bin_sets.values())

    # --- Define groups ---
    groups: List[Tuple[str, str, np.ndarray]] = []

    # All data
    groups.append(("All", "all", np.ones(len(sizes), dtype=bool)))

    # Per donor
    for donor in donor_names:
        mask = np.isin(bins, list(donor_bin_sets[donor]))
        groups.append((donor, f"donor_{donor}", mask))

    # Genome-wide (not assigned to any donor)
    gw_mask = ~np.isin(bins, list(all_donor_bins))
    groups.append(("Genome-wide", "genome_wide", gw_mask))

    # --- Compute global x-limits if requested ---
    global_xlim: Tuple[float, float] | None = None
    if shared_xlim:
        valid_sizes = sizes[~np.isnan(sizes)]
        if valid_sizes.size > 0:
            gmin = math.floor(float(np.min(valid_sizes)) / tick_step) * tick_step
            gmax = math.ceil(float(np.max(valid_sizes)) / tick_step) * tick_step

            if gmin == gmax:
                gmin -= tick_step / 2
                gmax += tick_step / 2

            global_xlim = (gmin, gmax)

    # --- Plot each group ---
    for label, suffix, mask in groups:
        group_sizes = sizes[mask]

        # Remove NaNs
        group_sizes = group_sizes[~np.isnan(group_sizes)]

        if group_sizes.size == 0:
            print(f"[plot_size_histograms] No valid data for '{label}' — skipping.")
            continue

        fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

        # Histogram
        hist, bin_edges = np.histogram(group_sizes, bins=n_bins)
        bin_width = bin_edges[1] - bin_edges[0]
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        ax.bar(
            bin_centers,
            hist,
            width=bin_width,
            color="royalblue",
            alpha=0.8,
            edgecolor="black",
            linewidth=0.3,
            align="center",
        )

        # Statistics
        mean_val = float(np.mean(group_sizes))
        median_val = float(np.median(group_sizes))

        ax.axvline(mean_val, color="red", linestyle="-", linewidth=2,
                   label=f"Mean = {mean_val:.3g}")
        ax.axvline(median_val, color="green", linestyle="--", linewidth=2,
                   label=f"Median = {median_val:.3g}")
        ax.legend(fontsize=12)

        # X-axis limits
        if global_xlim is not None:
            xmin, xmax = global_xlim
        else:
            xmin = math.floor(float(np.min(group_sizes)) / tick_step) * tick_step
            xmax = math.ceil(float(np.max(group_sizes)) / tick_step) * tick_step

            if xmin == xmax:
                xmin -= tick_step / 2
                xmax += tick_step / 2

        margin = (xmax - xmin) * 0.02
        ax.set_xlim(xmin - margin, xmax + margin)

        ax.set_xticks(np.arange(xmin, xmax + tick_step, tick_step))
        ax.tick_params(axis="x", labelrotation=90, labelsize=8)

        # Labels and title
        ax.set_xlabel(f"Size ({unit})", fontsize=14)
        ax.set_ylabel("Frequency", fontsize=14)
        ax.set_title(
            f"{filament_name} – {label} D-loop size distribution ({n_cells} cells)",
            fontsize=16,
        )
        ax.tick_params(axis="both", labelsize=12)

        plt.tight_layout()

        output_path = join(
            plots_dir,
            f"{filament_name}_dloops_size_{suffix}.{plot_format}",
        )
        plt.savefig(output_path, format=plot_format, dpi=dpi)
        plt.close(fig)

def plot_inter_donors_ratio(
        arr1: np.ndarray,
        arr2: np.ndarray,
        donor1: str,
        donor2: str,
        filament_name: str,
        agg_type: str,
        outdir: str,
        n_cells: int,
        n_hours: int | None = None,
        start_at: float = 1.,
        auto_orient: bool = True,
        # --- smoothing controls ---
        min_denom_quantile: float = 0.02,   # mask denominator below this quantile of its positive values
        smooth_window: int = 11,            # rolling-median window (odd; 1 = off)
        plot_format: str = "png",
        width: int = 14,
        height: int = 12,
        dpi: int = 96,
):
    import math
    import matplotlib.ticker as mticker

    # ---- 0. Coerce & validate ----
    arr1 = np.asarray(arr1, dtype=np.float64).ravel()
    arr2 = np.asarray(arr2, dtype=np.float64).ravel()

    if arr1.shape != arr2.shape:
        raise ValueError(
            f"arr1 and arr2 must have the same length; "
            f"got {arr1.shape} vs {arr2.shape}."
        )

    n_tp = arr1.shape[0]
    if n_tp == 0:
        return

    # ---- 1. Numerator orientation ----
    #   By default the higher-mean donor is placed on the numerator so the ratio
    #   reads >= 1 ("preference"). When auto_orient is False the caller has fixed
    #   the orientation explicitly (donor1 = numerator, donor2 = denominator) --
    #   e.g. a `donor_ratios` entry from the YAML -- so we leave it untouched.
    if auto_orient:
        mean1 = np.nanmean(arr1) if np.isfinite(arr1).any() else 0.0
        mean2 = np.nanmean(arr2) if np.isfinite(arr2).any() else 0.0
        if mean2 > mean1:
            arr1, arr2 = arr2, arr1
            donor1, donor2 = donor2, donor1

    # ---- 2. Data-driven denominator threshold ----
    #
    #   Instead of  arr2 != 0.0  (lets near-zero values through),
    #   compute the min_denom_quantile-th quantile of *positive* denominator
    #   values.  Any step where arr2 is below that floor is masked to NaN.
    #   This suppresses spikes caused by transient near-zero activity in arr2.
    #
    pos_mask = arr2 > 0.0
    if pos_mask.any():
        min_denom = float(np.quantile(arr2[pos_mask], min_denom_quantile))
        # Clamp to a hard floor so a very tight distribution cannot set it to ~0
        min_denom = max(min_denom, np.nanmean(arr2[pos_mask]) * 1e-3)
    else:
        min_denom = np.inf   # nothing is valid; will hit the early-exit below

    with np.errstate(divide="ignore", invalid="ignore"):
        arr = np.where(arr2 >= min_denom, arr1 / arr2, np.nan)

    if not np.isfinite(arr).any():
        return

    # ---- 3. Rolling-median smoothing on the ratio ----
    #
    #   Applied *after* masking so isolated NaN islands do not contaminate
    #   neighbors.  A median is used instead of a mean because it is
    #   insensitive to the rare remaining outliers at the mask boundary.
    #
    if smooth_window > 1:
        arr = _smooth_ratio(arr, smooth_window)

    if not np.isfinite(arr).any():
        return

    # ---- 4. X axis ----
    margin_frac = 0.02
    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        hours_per_step = float(n_hours) / float(n_tp)
        x = np.arange(n_tp, dtype=float) * hours_per_step

        start_at = float(start_at)
        if start_at < 0 or start_at >= float(n_hours):
            raise ValueError(f"start_at ({start_at}) must be in [0, n_hours).")

        if start_at > 0.0:
            start_step = int(np.searchsorted(x, start_at, side="left"))
            arr = arr[start_step:]
            x   = x[start_step:]

        if arr.size == 0 or not np.isfinite(arr).any():
            return

        x_label = "Time (hours)"
        x_limit = float(n_hours)
        x_ticks = np.arange(
            int(np.ceil(start_at)),
            int(np.ceil(x_limit)) + 1,
            1, dtype=int,
        )
        x_lim_left  = x[0]  - x_limit * margin_frac
        x_lim_right = x_limit + x_limit * margin_frac

    else:
        x = np.arange(n_tp, dtype=int)
        start_at = int(start_at)
        if start_at > 0:
            arr = arr[start_at:]
            x   = x[start_at:]
        if arr.size == 0 or not np.isfinite(arr).any():
            return

        x_label = "Time (no. unit)"
        x_ticks = None
        x_lim_left  = float(x[0])
        x_lim_right = float(x[-1])

    # ---- 5. Y limits ----
    finite_vals = arr[np.isfinite(arr)]
    y_min  = float(np.min(finite_vals))
    y_max  = float(np.max(finite_vals))
    y_range  = max(y_max - y_min, 1e-6)
    y_margin = y_range * margin_frac
    y_lim_lo = max(0.0, y_min - y_margin)
    y_lim_hi = y_max + y_margin

    # ---- 6. Plot ----
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    ax.plot(x, arr, color="purple", linewidth=2.0)

    smooth_label = f"rolling median (w={smooth_window})" if smooth_window > 1 else "raw"
    title = (
        f"{filament_name} {agg_type} preference between donors {donor1} and {donor2}\n"
        f"Normalized over {n_cells} cells  —  {smooth_label}"
    )
    ax.set_title(title, fontsize=22, pad=20)
    ax.set_xlabel(x_label, fontsize=20, labelpad=25)
    ax.set_ylabel(
        f"Ratio of {agg_type} (donor {donor1} / donor {donor2})",
        fontsize=20, labelpad=25,
    )

    # ---- 7. X axis ticks ----
    ax.set_xlim(x_lim_left, x_lim_right)
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(t)) for t in x_ticks], fontsize=22)
    else:
        ax.tick_params(axis="x", labelsize=22)

    # ---- 8. Hybrid Y scale: linear [0–50] then log above ----
    LINEAR_THRESH = 50
    ax.set_yscale("symlog", linthresh=LINEAR_THRESH, linscale=1.0, base=10)
    ax.set_ylim(y_lim_lo, y_lim_hi)

    linear_ticks = list(range(0, LINEAR_THRESH + 1, 10))

    log_ticks = []
    first_decade_exp = math.ceil(math.log10(LINEAR_THRESH + 1))
    exp = first_decade_exp
    while True:
        base_val = 10 ** exp
        candidates = [base_val, base_val * 2, base_val * 5]
        added_any = False
        for v in candidates:
            if v > y_lim_hi:
                break
            log_ticks.append(v)
            added_any = True
        if not added_any:
            break
        exp += 1

    all_y_ticks = [t for t in linear_ticks + log_ticks
                   if y_lim_lo <= t <= y_lim_hi]

    ax.yaxis.set_major_locator(mticker.FixedLocator(all_y_ticks))
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", " "))
    )
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.tick_params(axis="y", labelsize=22)

    # ---- 9. Style & save ----
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    ax.grid(True, color="lightgray", which="major")

    filename = (
        f"{filament_name}_inter_donors_preference_"
        f"{agg_type}_{donor1}_vs_{donor2}.{plot_format}"
    )
    plt.tight_layout()
    plt.savefig(join(outdir, filename), format=plot_format, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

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


def plot_occupancy(
    occupancy_npz: NpzFile | str,
    *,
    outdir: str,
    n_hours: int | None = None,
    plot_format: str = "pdf",
    width: int = 16,
    height: int = 11,
    dpi: int = 192
) -> None:

    # ---- Load data ----
    if isinstance(occupancy_npz, str):
        occupancy_npz = np_load(occupancy_npz, allow_pickle=True)

    mat = np.asarray(occupancy_npz["occupancy"])
    if mat.size == 0:
        return

    mat_max = np.nanmax(mat)
    if not np.isfinite(mat_max) or mat_max == 0:
        return

    flt_name = str(occupancy_npz["filament_name"][0])
    capture_every = int(occupancy_npz["capture_every"][0])
    c_id = int(occupancy_npz["cell_id"][0])

    os.makedirs(outdir, exist_ok=True)
    output_path = join(outdir, f"{flt_name}_occupancy_states_cell_{c_id}.{plot_format}")

    colors_mat_all = {
        0: (1.0, 1.0, 1.0),                     # Free site
        1: (10 / 255, 130 / 255, 200 / 255),    # Genome-wide
        2: (50 / 255, 200 / 255, 100 / 255),    # Homologous
        3: (0.0, 0.0, 1.0),                     # Genome-wide D-loop
        4: (60 / 255, 120 / 255, 60 / 255),     # Homo D-loop
    }

    labels_dict = {
        0: "Free site",
        1: "Genome-wide MH",
        2: "Homo Donor MH",
        3: "Off target D-loop",
        4: "Homo Donor D-loop",
    }

    # ---- Colormap only for states present in the matrix ----
    unique_states_mat = np.unique(mat)
    states_mat_in_data = sorted(s for s in colors_mat_all.keys() if s in unique_states_mat)
    if not states_mat_in_data:
        return

    cmap_list = [colors_mat_all[s] for s in states_mat_in_data]
    boundaries = [states_mat_in_data[0] - 0.5] + [s + 0.5 for s in states_mat_in_data]
    cmap = ListedColormap(cmap_list)
    norm = BoundaryNorm(boundaries, len(cmap_list))

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    plt.gca().set_facecolor('white')

    im = ax.imshow(
        mat,
        cmap=cmap,
        norm=norm,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
    )

    ax.set_title(f"Occupancy matrix of {flt_name}, cell {c_id}", fontsize=20, pad=20)

    # X-axis
    ax.set_xlim(0, mat.shape[1])
    ax.set_xlabel("ssDNA filament length (nt)", fontsize=16)
    ax.tick_params(axis="x", labelsize=12)

    # Y-axis: hours if provided, else "no. unit"
    n_rows = mat.shape[0]

    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        ax.set_ylabel("Time (hours)", fontsize=16)

        # Nice integer hour ticks: 0..n_hours (inclusive)
        hour_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

        # Map hour -> row coordinate (0 at top, n_rows at bottom)
        y_ticks = (hour_ticks / float(n_hours)) * float(n_rows)

        # Small margin above 0 and below max for breathing space
        margin_frac = 0.02
        y_margin = float(n_rows) * margin_frac
        ax.set_ylim(n_rows + y_margin, -y_margin)

        ax.set_yticks(y_ticks)
        ax.set_yticklabels([str(int(h)) for h in hour_ticks], fontsize=12)

    else:
        ax.set_ylabel("Time (no. unit)", fontsize=16)

        # Keep row 0 at the top
        ax.set_ylim(n_rows, 0)

        # Tick every 100 rows (original behavior)
        y_tickvals = np.arange(0, n_rows, 100)[::-1]
        y_ticktext = [str(int(i) * capture_every) for i in y_tickvals]
        ax.set_yticks(y_tickvals)
        ax.set_yticklabels(y_ticktext, fontsize=12)

    # Legend: only states present
    legend_handles = []
    for state in states_mat_in_data:
        color = colors_mat_all.get(state)
        if color is None:
            continue
        legend_handles.append(mpatches.Patch(color=color, label=labels_dict[state]))

    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            fancybox=True,
            shadow=False,
            ncol=len(legend_handles),
            fontsize=20,
        )

    plt.tight_layout()
    fig.savefig(
        output_path,
        format=plot_format,
        dpi=dpi,
        bbox_inches="tight",
        transparent=False,
    )
    plt.close(fig)


def plot_trajectories(
    mat             : np.ndarray,
    attr            : str,
    filament_name   : str,
    cell_id         : int,
    outdir          : str,
    plot_format     : str = "png",
    y_max           : int | None = None,
    x_max           : int | None = None,
    n_hours         : int | None = None,
    width           : int = 14,
    height          : int = 12,
    dpi             : int = 96,
) -> None:
    """
    Plot a single trajectory.
    """
    os.makedirs(outdir, exist_ok=True)
    output_path = os.path.join(outdir, f"{filament_name}_{attr}_{cell_id}.{plot_format}")

    mat = np.asarray(mat).ravel()
    if mat.size == 0:
        return

    n_avail = mat.size

    # Reference duration in "steps" (timeline length)
    if x_max is None:
        x_ref = n_avail
    else:
        x_ref = int(max(1, x_max))

    # Number of points we can actually plot
    n_plot = int(min(n_avail, x_ref))
    if n_plot <= 0:
        return

    # Y max based on available data
    if y_max is None:
        finite = mat[np.isfinite(mat[:n_plot])]
        y_max = int(np.nanmax(finite)) if finite.size else 1
    y_max = max(1, int(y_max))

    # ---- Build x axis (steps or hours) ----
    if n_hours is not None:
        if x_ref <= 0:
            raise ValueError("x_max must be > 0 when n_hours is provided.")
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        # IMPORTANT: normalize time on x_ref, not on the available length
        hours_per_step = float(n_hours) / float(x_ref)

        x = np.arange(n_plot, dtype=float) * hours_per_step
        x_label = "Time (hours)"
        x_limit = float(n_hours)

        # Force integer hour ticks 0..n_hours (inclusive)
        x_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

    else:
        x = np.arange(n_plot, dtype=int)
        x_label = "Time (steps)"
        x_limit = float(x_ref)
        x_ticks = None

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    ax.plot(
        x,
        mat[:n_plot],
        lw=2,
        color="tab:blue",
        label=f"{filament_name} – cell {cell_id}",
    )

    ax.set_title(f"Trajectory: {filament_name} (cell {cell_id})", fontsize=22, pad=20)
    ax.set_xlabel(x_label, fontsize=20, labelpad=25)
    ax.set_ylabel(attr, fontsize=20, labelpad=25)

    # Small x margin for breathing space
    margin_frac = 0.02
    x_margin = x_limit * margin_frac
    ax.set_xlim(-x_margin, x_limit + x_margin)

    ax.set_ylim(0, y_max + 1)

    # Y ticks
    y_ticks = np.linspace(0, y_max, 10)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{int(t)}" for t in y_ticks], fontsize=16)

    # X ticks (hours)
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(t)) for t in x_ticks], fontsize=18)
    else:
        ax.tick_params(axis="x", labelsize=18)

    ax.grid(True, color="lightgray", linewidth=1, alpha=0.7)
    ax.legend(frameon=False, fontsize=16)

    plt.tight_layout()
    plt.savefig(output_path, format=plot_format)
    plt.close(fig)


def plot_aggregated_frac_bp(
        mat             : np.ndarray,
        attr            : str,
        filament_name   : str,
        filament_size   : int,
        outdir          : str,
        n_hours         : int | None = None,
        plot_format     : str = "png",
        width           : int = 14,
        height          : int = 12,
        dpi             : int = 96
) -> None:
    """
    Plot the fraction of filament base pairs that are in a given state
    (homologous to a given donor, total, genome-wide) as a function of time.
    """


    y = np.asarray(mat, dtype=float).ravel()
    n_tp = y.shape[0]
    if n_tp == 0:
        return

    # Output path
    os.makedirs(outdir, exist_ok=True)
    output_path = os.path.join(outdir, f"{filament_name}_{attr}.{plot_format}")

    # If everything is NaN or zero, avoid a useless blank plot
    if not np.isfinite(y).any() or np.nanmax(y) == 0:
        return

    # ---- X axis: steps or hours ----
    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        hours_per_step = float(n_hours) / float(n_tp)
        x = np.arange(n_tp, dtype=float) * hours_per_step

        x_label = "Time (hours)"
        x_limit = float(n_hours)

        # Force integer ticks 0..n_hours (inclusive)
        x_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

        # Add a small margin on both sides (visual breathing room)
        margin_frac = 0.02
        x_margin = x_limit * margin_frac
        x_lim_left, x_lim_right = -x_margin, x_limit + x_margin
    else:
        x = np.arange(n_tp, dtype=int)
        x_label = "Time (no. unit)"
        x_limit = float(n_tp)
        x_ticks = None
        x_lim_left, x_lim_right = 0.0, x_limit

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    ax.plot(x, y, color="blue", linewidth=2.0, label=attr)

    # Title
    pretty_attr = attr.replace("frac_bp_", "").replace("_", " ")
    ax.set_title(
        f"{filament_name} – fraction of bp {pretty_attr}\n"
        f"(filament length: {filament_size} nt)",
        fontsize=22,
        pad=20,
    )

    ax.set_xlabel(x_label, fontsize=20, labelpad=20)
    ax.set_ylabel("Fraction of filament occupied (%)", fontsize=20, labelpad=20)

    # X formatting
    ax.set_xlim(x_lim_left, x_lim_right)
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(t)) for t in x_ticks], fontsize=18)
    else:
        ax.tick_params(axis="x", labelsize=18)

    # Y formatting
    ymax = float(np.nanmax(y)) * 1.1
    if not np.isfinite(ymax) or ymax <= 0:
        ymax = 1.0
    ax.set_ylim(0.0, ymax)

    ax.tick_params(axis="y", labelsize=18)

    # "Nice" Y ticks
    yticks = np.linspace(0, ymax, 11)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t:.4f}" for t in yticks])

    ax.grid(True, color="lightgray", alpha=0.5)
    ax.legend(fontsize=18, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, format=plot_format, bbox_inches="tight")
    plt.close(fig)

def plot_aggr_log10_hom_het_frag_bp(
    hom_arr         : np.ndarray,
    het_arr         : np.ndarray,
    filament_name   : str,
    filament_size   : int,
    donor_name      : str,
    outdir          : str,
    n_hours         : int | None = None,
    plot_format     : str = "png",
    width           : int = 14,
    height          : int = 12,
    dpi             : int = 96,
) -> None:
    """
    Plot aggregated homologous on a donor vs genome-wide filament occupancy over time,
    after log10 transform to compress large dynamic ranges.

    Notes
    -----
    - Uses a log10-safe transform: y_log10 = log10(max(y, eps)),
      where eps is derived from the smallest strictly positive value found
      across both arrays (fallback to 1e-12).
    - homology is plotted in blue, heterology in red.
    - X axis can be in hours (with integer hour ticks) if n_hours is provided.
    """

    hom = np.asarray(hom_arr, dtype=float).ravel()
    het = np.asarray(het_arr, dtype=float).ravel()

    n_tp = int(min(hom.size, het.size))
    if n_tp <= 0:
        return

    hom = hom[:n_tp]
    het = het[:n_tp]

    # If everything is NaN or <= 0, avoid blank / meaningless plots
    finite_pos = np.concatenate([hom, het])
    finite_pos = finite_pos[np.isfinite(finite_pos) & (finite_pos > 0)]
    if finite_pos.size == 0:
        return

    # ---- log10-safe epsilon ----
    # Use a tiny fraction of the smallest positive value to keep ordering stable.
    min_pos = float(finite_pos.min())
    eps = max(min_pos * 1e-3, 1e-12)

    with np.errstate(divide="ignore", invalid="ignore"):
        hom_log = np.log10(np.where(np.isfinite(hom) & (hom > 0), hom, eps))
        het_log = np.log10(np.where(np.isfinite(het) & (het > 0), het, eps))

    # Output path
    os.makedirs(outdir, exist_ok=True)
    output_path = os.path.join(outdir, f"{filament_name}_log10_{donor_name}_vs_het_frac_bp.{plot_format}")

    # ---- X axis: steps or hours ----
    margin_frac = 0.02
    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        hours_per_step = float(n_hours) / float(n_tp)
        x = np.arange(n_tp, dtype=float) * hours_per_step

        x_label = "Time (hours)"
        x_limit = float(n_hours)

        # Integer hour ticks: 0..n_hours (inclusive)
        x_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

        # Small margin on both sides
        x_margin = x_limit * margin_frac
        x_lim_left, x_lim_right = -x_margin, x_limit + x_margin
    else:
        x = np.arange(n_tp, dtype=int)
        x_label = "Time (no. unit)"
        x_ticks = None
        x_lim_left, x_lim_right = 0.0, float(n_tp - 1)

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    ax.plot(x, hom_log, color="blue", linewidth=2.2, label=f"Homology on {donor_name}")
    ax.plot(x, het_log, color="red",  linewidth=2.2, label="Genome-wide")

    ax.set_title(
        f"{filament_name} – log10 fraction of filament occupancy\n"
        f"(filament length: {filament_size} nt)",
        fontsize=22,
        pad=20,
    )
    ax.set_xlabel(x_label, fontsize=20, labelpad=20)
    ax.set_ylabel("log10(fraction of filament occupied)", fontsize=20, labelpad=20)

    # X formatting
    ax.set_xlim(x_lim_left, x_lim_right)
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(t)) for t in x_ticks], fontsize=18)
    else:
        ax.tick_params(axis="x", labelsize=18)

    # Y formatting
    y_all = np.concatenate([hom_log, het_log])
    y_all = y_all[np.isfinite(y_all)]
    if y_all.size == 0:
        plt.close(fig)
        return

    y_min = float(np.min(y_all))
    y_max = float(np.max(y_all))
    if y_min == y_max:
        y_min -= 0.5
        y_max += 0.5
    else:
        y_pad = (y_max - y_min) * 0.05
        y_min -= y_pad
        y_max += y_pad

    ax.set_ylim(y_min, y_max)
    ax.tick_params(axis="y", labelsize=18)

    # "Nice" Y ticks
    yticks = np.linspace(y_min, y_max, 11)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t:.3f}" for t in yticks], fontsize=16)

    ax.grid(True, color="lightgray", alpha=0.5)
    ax.legend(fontsize=18, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, format=plot_format, bbox_inches="tight")
    plt.close(fig)