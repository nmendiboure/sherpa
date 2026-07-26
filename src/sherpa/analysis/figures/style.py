"""Every style choice, in one place. Nothing here draws.

PAGE. A4 with 2.5 cm side margins gives a 16 cm text block. TEXT_WIDTH is that block, and no
figure is ever wider, so a figure is included at 1:1 and an 8 pt label really is 8 pt on the page.
Change this one number for another template.

FONT FLOOR. Nothing below 8 pt. A figure that would need smaller labels to fit is too dense and
gets split instead.

COLOUR. Okabe-Ito: distinguishable under every common colour-vision deficiency and separable in
greyscale. Outside the two sensitivity matrices and the constraint map, colour is categorical
only; magnitude goes on position, length and log axes.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

TEXT_WIDTH = 6.30       # inches = 16 cm

C = {
    "exp":     "#1a1a1a",   # the experiment, always near-black
    "dlc":     "#0072B2",   # blue
    "dle":     "#D55E00",   # vermillion
    "4c2h":    "#009E73",   # green
    "4c4h":    "#CC79A7",   # pink
    "accept":  "#009E73",
    "pinned":  "#D55E00",
    "free":    "#B4B4B4",
    "muted":   "#C8C8C8",
    "grid":    "#E4E4E4",
    "neutral": "#7A7A7A",
}
CHANNEL_COLOUR = {"DLC": C["dlc"], "DLE": C["dle"], "4C2H": C["4c2h"], "4C4H": C["4c4h"],
                  "4c2h": C["4c2h"], "4c4h": C["4c4h"]}

# White-based sequentials. A dark-background map spends its most saturated cells on the winner and
# prints as a black block; starting from white keeps the small values pale-but-present.
CMAP_IMP = mcolors.LinearSegmentedColormap.from_list(
    "sherpa_imp", ["#FFFFFF", "#CFE3F2", "#8CBEDD", "#3E8FC1", "#0072B2", "#00456B"])
CMAP_PIN = mcolors.LinearSegmentedColormap.from_list(
    "sherpa_pin", ["#FFFFFF", "#FBE0CE", "#F3B183", "#E58042", "#D55E00", "#8A3D00"])

_RC = {
    "axes.titlesize": 10, "axes.labelsize": 9.5, "font.size": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.titlepad": 4.0, "axes.labelpad": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "lines.linewidth": 1.4, "patch.linewidth": 0.8,
    "legend.frameon": False, "legend.handlelength": 1.5, "legend.borderpad": 0.2,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    # TrueType, not Type-3: the text stays selectable and editable in a vector editor
    "pdf.fonttype": 42, "ps.fonttype": 42,
}

# Fill in to print the manuscript's own symbols instead of the YAML keys. Empty on purpose: a
# silent mismatch between a figure and the model description is worse than a verbose axis.
PARAM_LABELS: dict[str, str] = {}

# The order acceptance sets are shown in: the four observables, then combinations, then all.
SET_ORDER = ("dlc", "dle", "4c2h", "4c4h", "dlc+dle", "4c2h+4c4h", "all")


def apply_style() -> None:
    import sherpa.utils as utils
    matplotlib.rcParams.update(getattr(utils, "MPL_CARLITO_FONT", {}))
    matplotlib.rcParams.update(_RC)


def param_label(p: str) -> str:
    return PARAM_LABELS.get(str(p), str(p))


def set_label(tag: str) -> str:
    """Acceptance-set tag -> display label, e.g. '4c2h+4c4h' -> '4C 2h+4C 4h'."""
    if tag == "all":
        return "all"
    pretty = {"dlc": "DLC", "dle": "DLE", "4c2h": "4C 2h", "4c4h": "4C 4h"}
    return "+".join(pretty.get(t, t.upper()) for t in str(tag).split("+"))


def log_params() -> set:
    import sherpa.utils as utils
    return set(getattr(utils, "LOG_PARAMS", set()))


def slug(text: str) -> str:
    """Free text -> a file-name fragment, so a file says what it holds without an index to look it
    up in. Underscores survive: a parameter has to come back out of the file name spelled exactly
    as it is in the YAML."""
    out = "".join(ch.lower() if (ch.isalnum() or ch == "_") else "-" for ch in str(text))
    while "--" in out:
        out = out.replace("--", "-")
    return out.strip("-")


def new_figure(width: float, height: float, *, colorbar: bool = False):
    """One figure, one axes, at the size the caller asks for. Returns (fig, ax, cax); cax is None
    unless a colorbar was requested, in which case it is a narrow column INSIDE the grid so that
    the axes width does not depend on whether a colorbar happens to be attached."""
    apply_style()
    fig = plt.figure(figsize=(min(width, TEXT_WIDTH), height), layout="constrained")
    if colorbar:
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.032])
        return fig, fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    return fig, fig.add_subplot(111), None


def colorbar(fig, mappable, ax, cax, label) -> None:
    cb = fig.colorbar(mappable, cax=cax, ax=None if cax is not None else ax, fraction=0.024,
                      pad=0.013)
    cb.set_label(label, fontsize=8.5)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)


def tidy(ax, *, grid_axis: str | None = None) -> None:
    if grid_axis:
        ax.grid(axis=grid_axis, color=C["grid"], lw=0.7, zorder=0)
        ax.set_axisbelow(True)


def save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
