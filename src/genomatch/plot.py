import os
from collections import Counter
from os.path import join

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

from genomatch.utils import MPL_CARLITO_FONT

mpl.rcParams.update(MPL_CARLITO_FONT)



DEFAULT_COLOR_SCALE = 'YlOrBr'


CHR_COLORS_HEX = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
    '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94'
]

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI"]


def plot_4c_profiles(
    profiles_arr    : np.ndarray,
    cis_ratio_arr   : np.ndarray,
    hours           : list[int],
    filament_name   : str,
    n_cells         : int,
    bins            : list[str],
    outdir          : str,
    plot_format     : str = "png",
    width           : int = 18,
    height          : int = 14,
    dpi             : int = 192,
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
    if finite_pos.size == 0:
        y4c_min, y4c_max = 1e-12, 1.0
    else:
        y4c_min = finite_pos.min()
        y4c_max = finite_pos.max()

    # Add log-friendly margins
    y4c_min *= 0.8
    y4c_max *= 1.2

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
    width           : int = 22,
    height          : int = 16,
    plot_format     : str = "png",
    dpi             : int = 96
) -> None:

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    x = np.arange(len(arr))
    ax.plot(x, arr, color='darkgreen', label=donor)
    title = (f"Aggregated of Dloop Capture with Xlink density {crosslinker}\n"
             f"{filament_name} on {donor} \n"
             f"Normalized on {n_cells} cells")

    ax.set_title(title, fontsize=22, pad=20)
    ax.set_xlabel("Time (no. unit)", fontsize=20, labelpad=25)
    ax.set_ylabel("Proportion of D-loops", fontsize=20, labelpad=25)
    ax.tick_params(axis='both', labelsize=22)
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    ax.grid(True, color='lightgray')
    filename = f"{filament_name}_on_{donor}_dlc_aggregated_x_{crosslinker}.{plot_format}"

    output_path = join(outdir, filename)
    plt.savefig(output_path, format=plot_format, bbox_inches='tight')
    plt.close()


def plot_bins_heatmap(
        mat: np.ndarray,
        attr: str,
        bins: list[str],
        timepoints: int,
        filament_name: str,
        plots_dir: str,
        capture_every: int,
        width: int = 26,
        height: int = 16,
        sieve: int | float = 0.,
        log_scale: bool = False,
        color_scale: str = 'viridis',
        plot_format: str = "png",
        dpi: int = 192
) -> None:
    # Prepare the matrix for plotting.
    mat = mat.astype(np.float64)
    mat[mat <= sieve] = np.nan
    if log_scale:
        with np.errstate(invalid='ignore'):
            z = np.log10(mat)
        colorbar_label = "log10(counts) nts"
    else:
        z = mat
        colorbar_label = "counts (nts)"

    # Determine matrix dimensions.
    n_y, n_bins = z.shape

    # Create a figure with a GridSpec that reserves 95% height for the heatmap and 5% for the chromosome bar.
    fig = plt.figure(figsize=(width, height), dpi=dpi)
    gs = fig.add_gridspec(nrows=2, ncols=2,
                          width_ratios=[0.95, 0.05],
                          height_ratios=[19, 1],  # about 95% for row0 (heatmap) and 5% for row1 (chromosome bar)
                          hspace=0.02, wspace=0.02)

    # Define axes:
    # ax_heat: Main heatmap; ax_cbar: Colorbar for the heatmap; ax_bar: Chromosome color bar below the heatmap.
    ax_heat = fig.add_subplot(gs[0, 0])
    ax_cbar = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, 0])

    # Use an explicit extent so that the heatmap image spans 0 to n_bins in the x-axis.
    heat_extent = [0, n_bins, n_y, 0]  # x from 0 to n_bins, y reversed for proper orientation
    im = ax_heat.imshow(
        z,
        extent=heat_extent,
        aspect='auto',
        interpolation='none',
        cmap=color_scale,
        vmin=np.nanmin(z) if np.isfinite(z).all() else None,
        vmax=np.nanmax(z) if np.isfinite(z).all() else None
    )
    ax_heat.set_ylabel("Time (no. unit)", fontsize=24)
    ax_heat.tick_params(axis='y', labelsize=22)
    ax_heat.set_xticks([])

    # Set y-axis ticks using the timepoints and capture_every.
    y_labels = np.linspace(0, timepoints, 8, dtype=int) // capture_every * capture_every
    y_tickpos = np.interp(y_labels, [0, timepoints], [0, n_y])
    ax_heat.set_yticks(y_tickpos)
    ax_heat.set_yticklabels(y_labels, fontsize=22)

    # Add a colorbar for the heatmap on ax_cbar.
    cbar = fig.colorbar(im, cax=ax_cbar)
    cbar.ax.tick_params(labelsize=22)
    cbar.set_label(colorbar_label, fontsize=22)

    # Process chromosome colors based on bins.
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

    # Create the chromosome color bar as an image.
    def hex_to_rgb(hex_color: str):
        hex_color = hex_color.lstrip('#')
        return [int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]

    rgb_colors = np.array([hex_to_rgb(c) for c in x_colors]).reshape((1, n_bins, 3))

    # Display the chromosome color bar.
    ax_bar.imshow(rgb_colors, aspect='auto', extent=[0, n_bins, 0, 1])
    ax_bar.set_yticks([])

    # Set x-axis ticks for chromosome divisions on ax_bar.
    ax_bar.set_xticks(chr_ticks_pos)
    chr_roman = [f"{ROMAN[chr_num]}" for chr_num in chr_ticks]

    ax_bar.set_xticklabels(chr_roman, fontsize=22)
    for ii_l, label in enumerate(ax_bar.get_xticklabels()):
        try:
            chr_index =  ii_l
        except ValueError:
            chr_index = 0
        label.set_color(CHR_COLORS_HEX[chr_index % len(CHR_COLORS_HEX)])
        label.set_fontweight('bold')
    ax_bar.tick_params(axis='x', length=0)

    # Ensure that both axes share the same x-axis limits.
    ax_heat.set_xlim(0, n_bins)
    ax_bar.set_xlim(0, n_bins)

    # Set overall title and adjust layout.
    plt.suptitle(
        f"{filament_name} {attr} contacts per chromosome bins over time",
        fontsize=28
    )
    plt.subplots_adjust(left=0.10, right=0.9, top=0.92, bottom=0.06)

    # Save the final figure.
    output_path = join(plots_dir, f"{filament_name}_{attr}.{plot_format}")
    plt.savefig(output_path, format=plot_format, dpi=dpi)
    plt.close(fig)


def plot_ecdf_events(
    ecdf_dict: dict,
    filament_name: str,
    outdir: str,
    donor: str | None = None,
    plot_format: str = "png",
    width: int = 22,
    height: int = 16,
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
        keys = [
            "t_1st_association",
            "t_1st_dloop",
            "t_recombination",
        ]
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
    curves = []
    for k in keys:
        arr = ecdf_dict.get(k, None)
        if arr is None:
            continue
        arr = np.asarray(arr, dtype=float)
        if arr.size == 0:
            continue
        curves.append((k, arr))

    # If nothing to plot, just return
    if not curves:
        return

    # X-axis from 0 to n_timepoints-1
    n_tp = curves[0][1].shape[0]
    x = np.arange(n_tp, dtype=int)

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    # Color and label mapping
    color_map = {
        "association": "blue",
        "dloop": "red",
        "recombination": "green",
    }
    label_map = {
        "association": "First association",
        "dloop": "First D-loop",
        "recombination": "Recombination",
    }

    for k, arr in curves:
        if "t_1st_association" in k:
            kind = "association"
        elif "t_1st_dloop" in k:
            kind = "dloop"
        elif "t_recombination" in k:
            kind = "recombination"
        else:
            # Unknown pattern, skip
            continue

        ax.plot(
            x,
            arr,
            linewidth=2.0,
            color=color_map.get(kind, "black"),
            label=label_map.get(kind, k),
        )

    ax.set_title(title, fontsize=22, pad=20)
    ax.set_xlabel("Time (no. unit)", fontsize=20, labelpad=20)
    ax.set_ylabel("Fraction of cells", fontsize=20, labelpad=20)

    ax.set_xlim(0, n_tp - 1)
    ax.set_ylim(0.0, 1.05)

    ax.tick_params(axis="x", labelsize=18)
    ax.tick_params(axis="y", labelsize=18)

    ax.grid(True, color="lightgray", alpha=0.5)
    ax.legend(fontsize=18, loc="lower right")

    fig.tight_layout()

    fname = f"{filament_name}_ecdf_events_{suffix}.{plot_format}"
    outpath = join(outdir, fname)
    fig.savefig(outpath, format=plot_format, bbox_inches="tight")
    plt.close(fig)



def plot_dloops_specs_histogram(
    mat: np.ndarray,
    spec: str,
    unit: str,
    filament_name: str,
    n_cells: int,
    plots_dir: str,
    n_bins: int = 100,
    plot_format: str = "png",
    width: int = 10,
    height: int = 6,
    dpi: int = 300,
    log_y: bool = False,
) -> None:

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    if spec == "period":
        n_bins = 1000

    # ---- Special case: categorical bins (chr:pos) ----
    if spec == "bins":
        log_y = True
        counts = Counter(mat)
        labels = sorted(
            counts.keys(),
            key=lambda x: (int(x.split(":")[0]), int(x.split(":")[1]))
        )
        values = [counts[label] for label in labels]

        ax.bar(
            range(len(labels)),
            values,
            color="royalblue",
            alpha=0.8,
            edgecolor="black",       # fine black border
            linewidth=0.3
        )

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=8)

    # ---- Continuous histogram ----
    else:

        hist, bin_edges = np.histogram(mat, bins=n_bins)
        bin_width = bin_edges[1] - bin_edges[0]
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        ax.bar(
            bin_centers,
            hist,
            width=bin_width,
            color="royalblue",
            alpha=0.8,
            edgecolor="black",     # <-- fine separation
            linewidth=0.3,
            align="center"
        )

    if log_y:
        ax.set_yscale("log")

    ax.set_xlabel(f"{spec} ({unit})", fontsize=14)
    ax.set_ylabel("Frequency", fontsize=14)
    ax.set_title(
        f"{filament_name} {spec} histogram ({n_cells} cells)",
        fontsize=16
    )

    ax.tick_params(axis="both", labelsize=12)

    plt.tight_layout()

    output_path = join(
        plots_dir,
        f"{filament_name}_dloops_{spec}_histogram.{plot_format}"
    )

    plt.savefig(output_path, format=plot_format)
    plt.close(fig)



def plot_hic_map(
        mat: np.ndarray,
        bins: list[str],
        title: str = "",
        outpath: str = "",
        log_scale: bool = False,
        vmin: float = 0.,
        vmax: float = None,
        width: int = 22,
        height: int = 16,
        dpi: int = 192,
        color_scale: str = DEFAULT_COLOR_SCALE,
        plot_format: str = "png"
) -> None:
    def _log10_1p(x): return np.log1p(x) / np.log(10)

    # ---------- 1) matrice (log-scale éventuel) ----------
    z = mat.astype(float)
    if log_scale:
        z = _log10_1p(z)
        if vmin > 0:         z[z < _log10_1p(vmin)] = np.nan
        if vmax is not None: z[z > _log10_1p(vmax)] = _log10_1p(vmax)
    n = len(bins)

    # ---------- 2) couleurs & ticks ----------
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
        vmin=vmin, vmax=vmax,
        origin='upper',      # <-- même sens que le PNG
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
    fig.savefig(outpath, format=plot_format, bbox_inches='tight')
    plt.close(fig)

def plot_kmers_distribution(
        occurrences: np.array,
        outpath: str,
        ksize: int,
        width: int = 22,
        height: int = 16,
        dpi: int = 192,
        mean: bool = True,
        median: bool = True

) -> None:
    """
    Create a scatter plot of the distribution of kmers and save it to a file.
    """

    occ = occurrences
    uid = np.arange(len(occ))
    mean_val = np.mean(occ)
    median_val = np.median(occ)

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    ax.scatter(uid, occ, s=4, color='dodgerblue')
    ax.plot(uid, occ, color='dodgerblue', linewidth=1)

    if mean:
        ax.axhline(y=mean_val, color='red', linestyle='--', linewidth=1.5, label='mean')
        ax.text(-100, mean_val + 50, f'{round(mean_val, 1)}', color='red', fontsize=22)


    if median:
        ax.axhline(y=median_val, color='green', linestyle='--', linewidth=1.5, label='median')
        ax.text(-100, median_val - 120, f'{round(median_val, 1)}', color='green', fontsize=22)


    ax.set_title(f"kmers of size {ksize} occurrence's distribution in the whole genome", fontsize=30)
    ax.set_xlabel("kmer's position", fontsize=26)
    ax.set_ylabel("Number of occurrences in the genome", fontsize=26)

    ax.tick_params(axis='x', labelsize=24)
    ax.tick_params(axis='y', labelsize=24)

    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('black')
    ax.spines['bottom'].set_color('black')

    ax.legend(loc='upper right', fontsize=24, frameon=True, framealpha=0.7, borderpad=1, borderaxespad=1)

    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)


def plot_occupancy(
    occupancy_npz: NpzFile | str,
    outdir: str,
    plot_format: str = "png",
    width: int = 26,
    height: int = 16,
    dpi: int = 192
) -> None:


    # Load data from the NPZ file if a file path is provided
    if isinstance(occupancy_npz, str):
        occupancy_npz = np_load(occupancy_npz, allow_pickle=True)

    mat = occupancy_npz["occupancy"]
    # If the matrix is empty or invalid, exit early
    if np.max(mat) == 0 or np.isnan(np.max(mat)):
        return

    rad54_positions = occupancy_npz["rad54"]
    rdh54_positions = occupancy_npz["rdh54"]

    flt_name = occupancy_npz["filament_name"][0]
    capture_every = occupancy_npz["capture_every"][0]
    c_id = occupancy_npz["cell_id"][0]

    # Create a 1D array to mark RAD54 (5) and RDH54 (6) positions along the filament
    prot54_positions = np.zeros(mat.shape[1], dtype="int16")
    prot54_positions[rad54_positions.ravel()] = 5
    prot54_positions[rdh54_positions.ravel()] = 6

    output_path = join(outdir, f"{flt_name}_occupancy_states_cell_{c_id}.{plot_format}")

    # Define colors for the occupancy states (0..4)
    colors_mat_all = {
        0: (1.0, 1.0, 1.0),             # White: "Free site"
        1: (10/255, 130/255, 200/255),  # Light blue: "Heterologous"
        2: (50/255, 200/255, 100/255),  # Light green: "Homologous"
        3: (0.0, 0.0, 1.0),             # Blue: "Hetero D-loop"
        4: (60/255, 120/255, 60/255),   # Dark green: "Homo D-loop"
    }

    # Define colors for RAD54 (5) and RDH54 (6)
    colors_prot54 = {
        5: (1.0, 69/255, 0.0),    # Orange-red: "RAD54"
        6: (1.0, 165/255, 0.0),   # Orange: "RDH54"
    }

    # Text labels for all states
    labels_dict = {
        0: "Free site",
        1: "Heterologous",
        2: "Homologous",
        3: "Hetero D-loop",
        4: "Homo D-loop",
        5: "RAD54",
        6: "RDH54",
    }

    # Determine which occupancy states actually appear in 'mat'
    unique_states_mat = np.unique(mat)
    states_mat_in_data = sorted(s for s in colors_mat_all.keys() if s in unique_states_mat)

    # Determine which protein states (RAD54/RDH54) actually appear
    unique_prot54_states = np.unique(prot54_positions)
    states_prot54_in_data = sorted(s for s in colors_prot54.keys() if s in unique_prot54_states)

    # Build a discrete colormap only for the states that appear in the matrix
    # Example: if mat only has states [0,2,3], then states_mat_in_data = [0,2,3].
    if len(states_mat_in_data) == 0:
        # No valid occupancy states to display; exit to avoid errors
        return

    cmap_list = [colors_mat_all[s] for s in states_mat_in_data]
    # Create boundaries around each integer state: [state-0.5, state+0.5]
    boundaries = [states_mat_in_data[0] - 0.5] + \
                 [s + 0.5 for s in states_mat_in_data]
    # E.g., if states_mat_in_data=[0,1,2,3,4], boundaries=[-0.5,0.5,1.5,2.5,3.5,4.5]
    cmap = ListedColormap(cmap_list)
    norm = BoundaryNorm(boundaries, len(cmap_list))

    # Create the figure and axis
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    # Show the occupancy matrix with imshow
    ax.imshow(
        mat,
        cmap=cmap,
        norm=norm,
        origin='upper',  # so row 0 is at the top
        aspect='auto',
        interpolation='nearest'
    )

    # Scatter plot for RAD54 / RDH54 positions, shown on several rows (vertical stretch)
    non_zero_indices = np.nonzero(prot54_positions)[0]
    if len(non_zero_indices) > 0:
        height = 6  # number of vertical pixels to span

        for dy in range(height):
            y_data = np.full_like(non_zero_indices, dy)  # rows 0 to 4
            x_data = non_zero_indices
            colors_data = [colors_prot54[pos] for pos in prot54_positions[non_zero_indices]]
            ax.scatter(
                x_data,
                y_data,
                c=colors_data,
                s=20,  # size of the markers
                marker='s',
                edgecolors='none'
            )

    # Title
    ax.set_title(
        f"Occupancy matrix of {flt_name}, cell {c_id}",
        fontsize=20,
        pad=20
    )

    # X-axis settings
    ax.set_xlim([0, mat.shape[1]])
    ax.set_xlabel("ssDNA filament length (nt)", fontsize=16)
    ax.tick_params(axis='x', labelsize=12)

    # Invert Y-axis so that 0 is at the top
    ax.set_ylim([mat.shape[0], 0])
    ax.set_ylabel("Time (no. unit)", fontsize=16)

    # Customize Y ticks: a tick every 100 rows, reversed
    y_tickvals = np.arange(0, mat.shape[0], 100)[::-1]
    y_ticktext = [str(i * capture_every) for i in y_tickvals]
    ax.set_yticks(y_tickvals)
    ax.set_yticklabels(y_ticktext, fontsize=12)

    # Build a legend only for the states that appear in the data
    states_all_in_data = states_mat_in_data + states_prot54_in_data
    legend_handles = []
    for state in states_all_in_data:
        # Decide if it's from the occupancy map or from the protein states
        if state in colors_mat_all:
            color = colors_mat_all[state]
        else:
            color = colors_prot54[state]
        label = labels_dict[state]
        patch = mpatches.Patch(color=color, label=label)
        legend_handles.append(patch)

    if len(legend_handles) > 0:
        # Place the legend above the plot
        ax.legend(
            handles=legend_handles,
            loc='upper center',
            bbox_to_anchor=(0.5, 1.15),
            fancybox=True,
            shadow=False,
            ncol=len(legend_handles),  # Or a fixed number if you prefer
            fontsize=20
        )

    # Tight layout to avoid clipping
    plt.tight_layout()

    # Save the figure
    plt.savefig(output_path, format=plot_format, dpi=dpi)
    plt.close(fig)


def plot_trajectories(
        mat: np.ndarray,
        attr: str,
        filament_name: str,
        cell_id: int,
        outdir: str,
        plot_format: str = "png",
        y_max: int | None = None,
        width: int = 22,
        height: int = 16,
        dpi: int = 96
) -> None:

    output_path = os.path.join(outdir, f"{filament_name}_{attr}_{cell_id}.{plot_format}")
    if y_max is None:
        y_max = np.max(mat)

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    ax.plot(np.arange(len(mat)), mat, color='blue', label=f': {filament_name} cell {cell_id}')
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    ax.set_title(f"Trajectory of {filament_name}, cell {cell_id}", fontsize=22, pad=20)
    ax.set_xlabel("Time (no. unit)", fontsize=20, labelpad=25)
    ax.set_ylabel(f"{attr}", fontsize=20, labelpad=25)
    ticks = np.linspace(0, y_max, 10)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{int(tick)}" for tick in ticks], fontsize=16)
    ax.tick_params(axis='x', labelsize=18)
    ax.grid(True, color='lightgray')
    ax.set_ylim(0, y_max+1)
    plt.tight_layout()
    plt.savefig(output_path, format=plot_format)
    plt.close()


def plot_aggregated_frac_bp(
        mat: np.ndarray,
        attr: str,
        filament_name: str,
        filament_size: int,
        outdir: str,
        plot_format: str = "png",
        width: int = 22,
        height: int = 16,
        dpi: int = 192
) -> None:
    """
    Plot the fraction of filament base pairs that are in a given state
    (homologous to a given donor, associated, heterologous) as a function of time.
    """

    # Safety cast
    y = np.asarray(mat, dtype=float)
    n_tp = y.shape[0]
    x = np.arange(n_tp)

    # Output path
    output_path = os.path.join(outdir, f"{filament_name}_{attr}.{plot_format}")

    # If everything is NaN or zero, avoid a useless blank plot
    if not np.isfinite(y).any() or np.nanmax(y) == 0:
        return

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    ax.plot(x, y, color="blue", linewidth=2.0, label=attr)

    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    # Title: try to make something readable from attr
    pretty_attr = attr.replace("frac_bp_", "").replace("_", " ")
    ax.set_title(
        f"{filament_name} – fraction of bp {pretty_attr}\n"
        f"(filament length: {filament_size} nt)",
        fontsize=22,
        pad=20,
    )

    ax.set_xlabel("Time (no. unit)", fontsize=20, labelpad=20)
    ax.set_ylabel("Fraction of filament occupied (%)", fontsize=20, labelpad=20)

    # Y-axis: 0–100 %, but adapt if numerical values slightly exceed 100
    ymax = float(np.nanmax(y)) * 1.1
    ax.set_ylim(0.0, ymax)
    ax.tick_params(axis="x", labelsize=18)
    ax.tick_params(axis="y", labelsize=18)

    # Nice ticks every 10 %
    yticks = np.linspace(0, ymax, 11)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t:.4f}" for t in yticks])

    ax.grid(True, color="lightgray", alpha=0.5)
    ax.legend(fontsize=18, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, format=plot_format, bbox_inches="tight")
    plt.close(fig)