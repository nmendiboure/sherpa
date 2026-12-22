"""The look shared by every figure of a run: font, colour scales, chromosome names,
axis of time.
"""

from __future__ import annotations

import matplotlib as mpl
import numpy as np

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


DEFAULT_COLOR_SCALE = 'YlOrBr'


CHR_COLORS_HEX = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
    '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94'
]


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI"]


# Every figure of a run: no display needed, Carlito everywhere. Set when any plots module is imported.
mpl.use('agg')
mpl.rcParams.update(MPL_CARLITO_FONT)


def dump_hours(n_dumps: int, n_hours: float) -> np.ndarray:
    """The time (h) of each point of a curve: the first at 0, the last at n_hours."""
    return np.linspace(0, n_hours, n_dumps)


def time_axis(ax, n_hours: float, *, size: int = 18, start: float = 0) -> None:
    """The x axis of a curve in time: one tick per hour from `start`, a margin of 2 %."""
    margin = 0.02 * n_hours
    ax.set_xlim(start - margin, n_hours + margin)
    ax.set_xticks(np.arange(np.ceil(start), np.floor(n_hours) + 1))
    ax.tick_params(axis="x", labelsize=size)
    ax.set_xlabel("Time (hours)", fontsize=20, labelpad=20)


def time_rows(ax, n_rows: int, n_hours: float, *, size: int, label_size: int,
              first: float = 0) -> None:
    """The y axis of an image with one row per dump, the first on top. `first`: where the axis puts
    the middle of the first row."""
    hours = np.arange(0, np.floor(n_hours) + 1)
    margin = 0.02 * n_rows
    ax.set_ylim(first - 0.5 + n_rows + margin, first - 0.5 - margin)
    ax.set_yticks(first + hours * (n_rows - 1) / n_hours, [f"{h:g}" for h in hours], fontsize=size)
    ax.set_ylabel("Time (hours)", fontsize=label_size)
