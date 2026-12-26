"""The Hi-C map a kmerus is built on."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from sherpa.plots.style import CHR_COLORS_HEX, DEFAULT_COLOR_SCALE, ROMAN


def plot_hic_map(mat: np.ndarray, bins: list[str], title: str, outpath: str, *, balanced: bool) -> None:
    """The map in log10, with the chromosomes on the left and below. A map of raw counts has zeros:
    log10(1 + n). A balanced one holds values far below 1: log10, its lowest 2 % in one colour."""
    seen = mat[np.isfinite(mat) & (mat > 0)]
    if balanced:
        shown = np.ma.masked_invalid(np.log10(mat, out=np.full(mat.shape, np.nan), where=mat > 0))
        low, high = np.percentile(np.log10(seen), [2, 99.5])
    else:
        shown = np.log10(1 + mat)
        low, high = np.percentile(shown, [1, 99.5])

    fig = plt.figure(figsize=(24, 18), dpi=300)
    grid = fig.add_gridspec(2, 3, width_ratios=[0.03, 0.93, 0.02], height_ratios=[0.93, 0.03], wspace=0.0, hspace=0.0)
    left, ax, colorbar_ax, below = (fig.add_subplot(grid[cell]) for cell in ((0, 0), (0, 1), (0, 2), (1, 1)))
    image = ax.imshow(shown, cmap=DEFAULT_COLOR_SCALE, vmin=low, vmax=high, interpolation="none")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, pad=10)
    fig.colorbar(image, cax=colorbar_ax)
    colorbar_ax.tick_params(labelsize=10)

    chroms = np.array([int(b.split(":")[0]) for b in bins])
    starts = np.flatnonzero(np.diff(chroms, prepend=0))
    middles = (starts + np.append(starts[1:], len(bins))) / 2
    names = [f"$\\mathit{{{ROMAN[c - 1]}}}$" for c in chroms[starts]]
    colours = np.array([to_rgb(CHR_COLORS_HEX[c - 1]) for c in chroms])
    left.imshow(colours[:, None], aspect="auto", interpolation="none")
    left.set_xticks([])
    left.set_yticks(middles, names, fontsize=18, va="center")
    left.invert_xaxis()
    below.imshow(colours[None], aspect="auto", interpolation="none")
    below.set_yticks([])
    below.set_xticks(middles, names, fontsize=18)
    for bar in (left, below):
        bar.tick_params(length=0, pad=4)
        for label, c in zip([*bar.get_xticklabels(), *bar.get_yticklabels()], chroms[starts]):
            label.set_color(CHR_COLORS_HEX[c - 1])
    for side in (left, below, colorbar_ax):
        side.spines[:].set_visible(False)

    # The map is square, so narrower than its cell of the grid: bring the bars against it
    fig.canvas.draw()
    square, gap = ax.get_position(), 0.01
    width, height = left.get_position().width, below.get_position().height
    left.set_position([square.x0 - gap - width, square.y0, width, square.height])
    below.set_position([square.x0, below.get_position().y0 - gap, square.width, height])
    colorbar_ax.set_position([square.x1 + gap, square.y0, colorbar_ax.get_position().width, square.height])
    fig.text(0.99, 0.01, "Log Scale", ha="right")
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
