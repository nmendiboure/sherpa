"""Where the filament touches the genome: the 4C-like profiles along the chromosomes, and the contacts
of each bin over time."""

from os.path import join

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from sherpa.plots.style import CHR_COLORS_HEX, ROMAN, time_rows


def _chromosome_bar(ax, bins: list[str], label_size: int) -> None:
    """The chromosomes along the bins ("5:12000"), one colour each."""
    chroms = np.array([int(b.split(":")[0]) for b in bins])
    starts = np.flatnonzero(np.diff(chroms, prepend=0))
    middles = (starts + np.append(starts[1:], len(bins))) / 2
    ax.imshow([[to_rgb(CHR_COLORS_HEX[c - 1]) for c in chroms]], aspect="auto", extent=[0, len(bins), 0, 1])
    ax.set_yticks([])
    ax.set_xticks(middles, [ROMAN[c - 1] for c in chroms[starts]], fontsize=label_size)
    for label, c in zip(ax.get_xticklabels(), chroms[starts]):
        label.set_color(CHR_COLORS_HEX[c - 1])
        label.set_fontweight("bold")
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(0, len(bins))


def _intra_ratio(ax, ratios: np.ndarray) -> None:
    """The part of the contacts on the broken chromosome: its distribution over the cells that touch
    the genome, its median and quartiles in red, its mean and standard deviation in green."""
    ratios = np.sort(ratios[np.isfinite(ratios)])
    if ratios.size == 0:
        ax.set_axis_off()
        return
    for body in ax.violinplot([ratios], positions=[0.0], widths=0.8, showextrema=False)["bodies"]:
        body.set(facecolor="0.7", edgecolor="black", linewidth=0.8, alpha=0.9)

    q25, median, q75 = np.quantile(ratios, [0.25, 0.5, 0.75])
    mean, sd = ratios.mean(), ratios.std()
    for x, middle, low, high, colour, size in ((-0.22, median, q25, q75, "red", 40),
                                               (0.22, mean, max(0.0, mean - sd), mean + sd, "green", 36)):
        ax.vlines(x, low, high, linewidth=2.0, color=colour)
        ax.hlines([low, high], x - 0.12, x + 0.12, linewidth=2.0, color=colour)
        ax.scatter([x], [middle], s=size, color=colour, zorder=3)

    ax.set_ylim(-0.05, 1.0)
    ax.set_xlim(-0.7, 0.7)
    ax.set_xticks([])
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(True, axis="y", color="lightgray", alpha=0.4)
    ax.text(0.98, 0.98, f"n = {ratios.size}", transform=ax.transAxes, ha="right", va="top", fontsize=11)


def plot_4c_profiles(
    profiles        : np.ndarray,
    intra_ratios    : np.ndarray,
    hours           : list[int],
    bins            : list[str],
    filament_name   : str,
    n_cells         : int,
    outdir          : str,
    plot_format     : str,
) -> None:
    """One 4C-like profile per hour (rows of `profiles`), and beside it the ratio of each cell (rows of
    `intra_ratios`)."""
    n = len(hours)
    fig = plt.figure(figsize=(16, 12), dpi=96)
    grid = fig.add_gridspec(n + 1, 2, height_ratios=[1] * n + [0.08], width_ratios=[16, 2.6], hspace=0.08, wspace=0.10)
    first = None
    for i, (hour, profile, ratios) in enumerate(zip(hours, profiles, intra_ratios)):
        ax = fig.add_subplot(grid[i, 0], sharex=first)
        first = first or ax
        touched = profile > 0
        lowest = profile[touched].min() if touched.any() else 1.0
        ax.plot(np.arange(len(bins)), np.where(touched, profile, 1e-3 * lowest), linewidth=1.2, color="blue")
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1e-2)
        ax.grid(True, axis="y", color="lightgray", alpha=0.7)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.tick_params(axis="y", labelsize=16)
        ax.text(0.985, 0.88, f"{hour} h", transform=ax.transAxes, ha="right", va="center", fontsize=16,
                fontweight="bold", color="blue")
        ratio_ax = fig.add_subplot(grid[i, 1])
        _intra_ratio(ratio_ax, ratios)
        if i == 0:
            ratio_ax.set_title("intra ratio", fontsize=14, pad=12)

    bar = fig.add_subplot(grid[n, 0], sharex=first)
    _chromosome_bar(bar, bins, label_size=18)
    bar.set_xlabel("Genomic bins", fontsize=20, labelpad=10)
    first.set_title(f"4C-like profiles  •  {filament_name}  •  {n_cells} Cells", fontsize=24, pad=10)
    fig.text(0.02, 0.5, "Contact frequency (log10)", rotation=90, va="center", fontsize=20)
    fig.text(0.84, 0.915, "median + IQR", ha="right", va="bottom", fontsize=12, color="red", fontweight="bold")
    fig.text(0.85, 0.915, " mean ± SD", ha="left", va="bottom", fontsize=12, color="green", fontweight="bold")
    fig.savefig(join(outdir, f"{filament_name}_4c_profiles_stacked.{plot_format}"), bbox_inches="tight")
    plt.close(fig)


def plot_bins_heatmap(
    mat             : np.ndarray,
    attr            : str,
    bins            : list[str],
    filament_name   : str,
    outdir          : str,
    n_hours         : float,
    plot_format     : str,
    log_scale       : bool = False,
) -> None:
    """The nt in contact with each bin (columns) at each dump (rows). A bin never touched is white."""
    mat = np.where(mat > 0, mat, np.nan).astype(float)
    if np.isnan(mat).all():
        return
    if log_scale:
        mat = np.log10(mat)

    fig = plt.figure(figsize=(16, 12), dpi=192)
    grid = fig.add_gridspec(2, 2, width_ratios=[0.95, 0.05], height_ratios=[19, 1], hspace=0.02, wspace=0.02)
    ax, colorbar_ax, bar = (fig.add_subplot(grid[cell]) for cell in ((0, 0), (0, 1), (1, 0)))
    image = ax.imshow(mat, extent=[0, len(bins), len(mat), 0], aspect="auto", interpolation="none", cmap="viridis")
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=22)
    time_rows(ax, len(mat), n_hours, size=22, label_size=24, first=0.5)
    colorbar = fig.colorbar(image, cax=colorbar_ax)
    colorbar.ax.tick_params(labelsize=22)
    colorbar.set_label("log10(counts) nts" if log_scale else "counts (nts)", fontsize=22)
    _chromosome_bar(bar, bins, label_size=22)

    fig.suptitle(f"{filament_name} {attr} contacts per chromosome bins over time", fontsize=28)
    fig.subplots_adjust(left=0.10, right=0.9, top=0.92, bottom=0.06)
    fig.savefig(join(outdir, f"{filament_name}_{attr}.{plot_format}"))
    plt.close(fig)
