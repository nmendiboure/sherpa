"""The style every analysis figure shares: sizes, colours, names of the parameters.

A figure is never wider than the text of an A4 page (TEXT_WIDTH): in the manuscript, at scale 1, its
labels keep their size. The colours are those of Okabe and Ito, told apart by colour-blind readers.
"""

import colorsys
import re
from pathlib import Path

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from sherpa.analysis.observables import OBSERVABLES
from sherpa.parameters import CATEGORICAL_LEVELS, category_name
from sherpa.plots.style import FIGURE_STYLE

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
    "amber":   "#E69F00",
}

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
    # TrueType: the text can be edited in Illustrator or Inkscape
    "pdf.fonttype": 42, "ps.fonttype": 42,
}

# The symbols of the manuscript. A parameter without one is shown under its name.
PARAM_LABELS = {
    # search / filament
    "k_on":                 "$k_\\mathrm{on}$",
    "k_off1":               "$k_\\mathrm{off1}$",
    "koff1_adj":            "$\\alpha_\\mathrm{off1}$",
    "kmer_spacing":         "$s_\\mathrm{kmer}$",
    # mobility
    "k_jump1_max":          "$k_\\mathrm{jump1,max}$",
    "k_jump2":              "$k_\\mathrm{jump2}$",
    "tau_open":             "$\\tau_\\mathrm{open}$",
    "frags_on_move":        "$M_\\mathrm{frag}$",
    "dloops_on_move":       "$M_\\mathrm{dloop}$",
    # D-loop nucleation and reversal
    "k_dloop":              "$k_\\mathrm{dloop}$",
    "l_commit":             "$L_\\mathrm{commit}$",
    "rdh54_per_kb":         "$\\rho_\\mathrm{Rdh54}$",
    "rdh54_blocks_elongation": "$\\delta_\\mathrm{Rdh54}$",
    "mm_gap_rad51":         "$g_\\mathrm{mm}$",
    # D-loop extension and reversal
    "k_off2":               "$k_\\mathrm{off2}$",
    "k_dext":               "$k_\\mathrm{dext}$",
    "k_clip":               "$k_\\mathrm{clip}$",
    "l_flap":               "$L_\\mathrm{flap}$",
    "k_stop":               "$k_\\mathrm{stop}$",
    "l_ref":                "$L_\\mathrm{ref}$",
    "l_half":               "$\\lambda_\\mathrm{off2}$",
    "s_mm":                 "$S$",
    # resection / onset
    "tau_cut":              "$\\tau_\\mathrm{cut}$",
    "v_resec":              "$v_\\mathrm{resec}$",
    # Hi-C input
    "hic_epsilon":          "$\\varepsilon_\\mathrm{HiC}$",
}

# The parameters without a unit are not listed.
PARAM_UNITS = {
    "k_on": "min$^{-1}$", "k_off1": "min$^{-1}$", "k_dloop": "min$^{-1}$",
    "k_off2": "min$^{-1}$", "k_dext": "min$^{-1}$", "k_clip": "min$^{-1}$", "k_stop": "min$^{-1}$",
    "k_jump1_max": "min$^{-1}$", "k_jump2": "min$^{-1}$",
    "v_resec": "nt min$^{-1}$",
    "tau_open": "min", "tau_cut": "min",
    "l_commit": "nt", "l_flap": "nt", "l_ref": "nt", "l_half": "nt",
    "mm_gap_rad51": "nt", "kmer_spacing": "nt",
    "s_mm": "per mismatch", "rdh54_per_kb": "kb$^{-1}$",
}

AXIS_PRIOR_POS = "position in the tested range   (0 = low, 1 = high)"


def apply_style() -> None:
    matplotlib.rcParams.update(FIGURE_STYLE)
    matplotlib.rcParams.update(_RC)


def param_label(p: str) -> str:
    return PARAM_LABELS.get(p, p)


def param_value(p: str, value) -> str:
    """A number, or the word of the YAML for a category (a code in the tables)."""
    return category_name(p, value) if p in CATEGORICAL_LEVELS else f"{float(value):g}"


def label_len(label: str) -> int:
    """The number of characters drawn, without those of the LaTeX commands."""
    return len(re.sub(r"\\[a-zA-Z]+|[${}\\^_]", "", label))


def channel_colour(tag: str, default: str = C["neutral"]) -> str:
    """The colour of an observable ("dlc" or "DLC"), `default` for anything else."""
    return C[tag.lower()] if tag.lower() in OBSERVABLES else default


def shade(colour: str, weight: float) -> tuple:
    """A colour lightened towards white: weight 1 is the colour, 0 is white."""
    return tuple(1.0 - weight * (1.0 - c) for c in mcolors.to_rgb(colour))


# hue in degrees -> the ColorBrewer scale around it
SERIES_CMAPS = ((0, "YlOrRd"), (25, "YlOrBr"), (45, "YlOrBr"), (100, "YlGn"), (160, "YlGn"),
                (205, "YlGnBu"), (265, "BuPu"), (325, "RdPu"), (360, "YlOrRd"))


def series_colours(colour: str, n: int) -> list:
    """n colours for an ordered series, from light to dark, around the hue of `colour`."""
    hue, _, saturation = colorsys.rgb_to_hls(*mcolors.to_rgb(colour))
    name = "Greys" if saturation < 0.08 else min(SERIES_CMAPS, key=lambda m: abs(m[0] - 360 * hue))[1]
    positions = np.linspace(0.35, 1.0, n) if n > 1 else [1.0]        # below 0.35, too pale for a line
    return [tuple(plt.get_cmap(name)(p)[:3]) for p in positions]


def set_label(tag: str) -> str:
    """The name of a set of observables: "4c2h+4c4h" -> "4C 2h+4C 4h". In a combination, "L.dlc" ->
    "L DLC", and "all-L" (every observable but those of L) -> "all but L"."""
    if tag.startswith("all-"):
        return f"all but {tag[4:]}"
    names = {"dlc": "DLC", "dle": "DLE", "4c2h": "4C 2h", "4c4h": "4C 4h"}
    parts = [part.rpartition(".") for part in tag.split("+")]
    return "+".join(f"{construct} {names.get(o, o)}".strip() for construct, _, o in parts)


def colorbar(fig, mappable, ax, cax, label) -> None:
    cb = fig.colorbar(mappable, cax=cax, ax=None if cax is not None else ax, fraction=0.024, pad=0.013)
    cb.set_label(label, fontsize=8.5)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)


def new_figure(width: float, height: float, *, colorbar: bool = False):
    """(figure, axes, axes of the colorbar or None)."""
    apply_style()
    fig = plt.figure(figsize=(min(width, TEXT_WIDTH), height), layout="constrained")
    if colorbar:
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.032])
        return fig, fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    return fig, fig.add_subplot(111), None


def new_sheet(ncols: int, nrows: int):
    """(figure, list of axes) of a grid of small panels, to look at on a screen: it may be wider than
    a page."""
    apply_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.60 * ncols, 2.00 * nrows),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    return fig, list(axes.ravel())


def tidy(ax, *, grid_axis: str) -> None:
    """Grid lines behind the marks."""
    ax.grid(axis=grid_axis, color=C["grid"], lw=0.7, zorder=0)
    ax.set_axisbelow(True)


def save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
