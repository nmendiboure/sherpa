"""Where the filament touches the genome: the 4C-like profiles along the chromosomes and the
bin x time heatmaps of contacts.
"""

from os.path import join
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from sherpa.plots.style import CHR_COLORS_HEX, ROMAN


def plot_4c_profiles(
    profiles_arr    : np.ndarray,
    intra_ratio_arr   : np.ndarray,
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

    Right column: intra ratio distribution per time point.
      - Gray violin: distribution across contacting cells (finite values; keeps 0.0).
      - Red: median + IQR (offset left).
      - Green: mean ± SD (offset right).
      - n = number of contacting cells (finite intra ratios).
    """

    profiles = np.asarray(profiles_arr, dtype=float)
    if profiles.ndim != 2:
        raise ValueError(f"profiles must be 2D (n_panels, n_bins), got shape {profiles.shape}")

    intra_ratio = np.asarray(intra_ratio_arr, dtype=float)
    if intra_ratio.ndim == 1:
        raise ValueError(
            "intra_ratio_arr must be 2D (n_panels, n_points) to show a distribution per time point. "
            "You passed 1D."
        )
    if intra_ratio.ndim != 2:
        raise ValueError(f"intra_ratio_arr must be 2D, got shape {intra_ratio.shape}")

    n_panels = profiles.shape[0]
    if len(hours) != n_panels:
        raise ValueError(f"hours must match number of panels: {len(hours)} vs {n_panels}")
    if intra_ratio.shape[0] != n_panels:
        raise ValueError(
            f"profiles and intra_ratio must match on first dimension: {profiles.shape[0]} vs {intra_ratio.shape[0]}"
        )

    # Safety: ensure matching bin count
    n_bins = min(profiles.shape[1], len(bins))
    x = np.arange(n_bins)

    # Figure: 2 columns (profiles + intra ratio)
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

    # ---- Right column: intra ratio (merged summaries on the same violin) ----
    # Keep 0.0 (100% inter), exclude only NaNs (no-contact cells).
    ymin, ymax = -0.05, 1.0

    # offsets for summaries
    x_med  = -0.22   # red: median + IQR (left)
    x_mean = +0.22   # green: mean ± SD (right)
    cap_w  = 0.12    # cap half-width

    for axr, vals in zip(axes_ratio, intra_ratio):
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
    axes_ratio[0].set_title("intra ratio", fontsize=14, pad=12)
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
