# Every style choice, in one place. Nothing here draws.
#
# PAGE: A4, 2.5 cm side margins -> 16 cm text block = TEXT_WIDTH. No figure is ever wider, so it's
# included at 1:1 and an 8 pt label really is 8 pt on the page. Change this one number for another
# template.
#
# FONT FLOOR: nothing below 8 pt. A figure needing smaller labels to fit is too dense -- split it.
#
# COLOUR: Okabe-Ito, distinguishable under colour-vision deficiency and in greyscale. Outside the
# two sensitivity matrices and the constraint map, colour is categorical only; magnitude goes on
# position, length and log axes.
from __future__ import annotations

import re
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
    "abc":     "#E69F00",   # amber -- the ABC posterior-evolution figures (compare.pinned_evolution),
                            # a fifth Okabe-Ito hue distinct from the four observable colours above
}
CHANNEL_COLOUR = {"DLC": C["dlc"], "DLE": C["dle"], "4C2H": C["4c2h"], "4C4H": C["4c4h"]}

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

# The manuscript's symbol for each YAML key, so a figure and the model description name the same
# thing. YAML key and symbol agree by construction (k_on -> k_on, v_resec -> v_resec, ...); older
# batches are read under the current names (utils.rename_legacy_params).
# A key that is absent falls back to itself, so a batch varying something new still draws.
PARAM_LABELS: dict[str, str] = {
    # search / filament
    "k_on":                 "$k_\\mathrm{on}$",
    "k_off1":               "$k_\\mathrm{off1}$",
    "koff1_adj":            "$\\alpha_\\mathrm{off1}$",
    "kmer_spacing":         "$s_\\mathrm{kmer}$",
    # mobility
    "k_jump1_max":          "$k_\\mathrm{jump1,max}$",
    "k_jump2":              "$k_\\mathrm{jump2}$",
    "tau_open":             "$\\tau_\\mathrm{open}$",
    # what a relocation costs: switches (0/1), hence the indicator delta
    "shed_frags":           "$\\delta_\\mathrm{shed}$",
    "anchor_dloops":        "$\\delta_\\mathrm{anchor}$",
    # D-loop nucleation and reversal
    "k_dloop":              "$k_\\mathrm{dloop}$",
    "l_commit":             "$L_\\mathrm{commit}$",   # koff1 plateau and invasion threshold
    "rdh54_per_kb":         "$\\rho_\\mathrm{Rdh54}$",
    "rdh54_blocks_elongation": "$\\delta_\\mathrm{Rdh54}$",
    "mm_gap_rad51":         "$g_\\mathrm{mm}$",
    # extension and D-loop reversal: koff2 = kdext 2^(-(L - L_mid) / lambda_off2) S^mm
    "k_dext":               "$k_\\mathrm{dext}$",
    "k_clip":               "$k_\\mathrm{clip}$",
    "k_stop":               "$k_\\mathrm{stop}$",
    "l_mid":                "$L_\\mathrm{mid}$",          # joint length extended with probability 1/2
    "l_half":               "$\\lambda_\\mathrm{off2}$",  # koff2 halves every lambda_off2 nt
    "reject_stringency_S":  "$S$",

    # resection / onset
    "tau_cut":              "$\\tau_\\mathrm{cut}$",
    "v_resec":              "$v_\\mathrm{resec}$",

    # Hi-C input
    "hic_epsilon":          "$\\varepsilon_\\mathrm{HiC}$",

    # Batches run before l_mid (X0100, X1000) and the thesis grids: the simulation refuses these
    # keys, but their parameter spaces still carry them (renamed r_ -> k_ on reading). Their symbols are the thesis ones, so
    # none of them may be reused above (L_1/2 is joint_l_min, not l_half). Drop once no batch of
    # that generation is analysed.
    "k_off2":               "$k_\\mathrm{off2}$",
    "koff2_ref_nt":         "$L_\\mathrm{ref}$",
    "dloop_min_size":       "$L_\\mathrm{min}$",     # invasion threshold, now part of l_commit
    "l_min":                "$L_\\mathrm{min}$",     # same, X1000 name
    "koff1_clip_nt":        "$L_\\mathrm{clip}$",    # koff1 plateau, now part of l_commit
    "dloop_mean_spacing":   "$s_\\mathrm{dloop}$",   # ~ 1000 / rdh54_per_kb
    "joint_l_min":          "$L_{1/2}$",             # Hill gate on kdext
    "joint_hill_n":         "$n_\\mathrm{Hill}$",
    "n_dext":               "$n_\\mathrm{dext}$",  # steps of the extension (X1000), now 1
    "v_elong":              "$v_\\mathrm{elong}$",  # Rad51 elongation speed (X1000), now instantaneous
}

# Unit of each parameter, printed ONLY where a value is read off an axis (the sweep dose-responses,
# sweep/common.label and .value). On a tick label it would be noise: the symbol identifies, the
# axis quantifies. Switches (delta) and pure numbers (alpha, epsilon, n) have none.
PARAM_UNITS: dict[str, str] = {
    "k_on": "min$^{-1}$", "k_off1": "min$^{-1}$", "k_dloop": "min$^{-1}$",
    "k_dext": "min$^{-1}$", "k_clip": "min$^{-1}$", "k_stop": "min$^{-1}$",
    "k_jump1_max": "min$^{-1}$", "k_jump2": "min$^{-1}$",
    "v_resec": "nt min$^{-1}$",
    "tau_open": "min", "tau_cut": "min",
    "l_commit": "nt", "l_mid": "nt", "l_half": "nt",
    "mm_gap_rad51": "nt", "kmer_spacing": "nt",
    "reject_stringency_S": "per mismatch", "rdh54_per_kb": "kb$^{-1}$",
    # older batches
    "k_off2": "min$^{-1}$", "koff2_ref_nt": "nt", "dloop_min_size": "nt",
    "l_min": "nt", "koff1_clip_nt": "nt", "v_elong": "nt min$^{-1}$",
    "dloop_mean_spacing": "nt", "joint_l_min": "nt",
}

# Said the same way wherever a parameter is placed on its prior range, so the shrinkage figure
# and the preference slopegraph cannot phrase the same axis differently.
AXIS_PRIOR_POS = "position in the tested range   (0 = low, 1 = high)"

# The order acceptance sets are shown in: the four observables, then combinations, then all.
SET_ORDER = ("dlc", "dle", "4c2h", "4c4h", "dlc+dle", "4c2h+4c4h", "all")


def apply_style() -> None:
    import sherpa.utils as utils
    matplotlib.rcParams.update(getattr(utils, "MPL_CARLITO_FONT", {}))
    matplotlib.rcParams.update(_RC)


def param_label(p: str) -> str:
    return PARAM_LABELS.get(str(p), str(p))


def label_len(label: str) -> int:
    """Rendered length of a label. Mathtext markup ($, \\mathrm, braces) costs characters in the
    string but no width on the page, and the fits-in-the-bar test would drop every symbol."""
    return len(re.sub(r"\\[a-zA-Z]+|[${}\\^_]", "", str(label)))


def channel_colour(tag, default: str | None = None) -> str:
    """Colour of ONE observable, case-insensitively: 'dlc', 'DLC', '4c2h' all land on the same
    colour. A combination ('dlc+dle') has no single colour and gets the default."""
    return CHANNEL_COLOUR.get(str(tag).upper(), default if default is not None else C["neutral"])


def shade(colour: str, weight: float) -> tuple:
    """One colour, lightened toward white. The way an ORDERED series inside a category is drawn
    (the batches of a calibration chain, say) without spending a second hue on it: the category
    keeps its colour, the position in the series is how dark it is, and the reading "later =
    darker" needs no legend entry per member. weight = 1 is the colour itself, 0 is white.

    Lightening rather than alpha: overlapping alpha marks compound into a darker patch, which
    would make the shading say density instead of order."""
    rgb = mcolors.to_rgb(colour)
    w = float(min(max(weight, 0.0), 1.0))
    return tuple(1.0 - w * (1.0 - c) for c in rgb)


def series_shades(n: int, *, floor: float = 0.42) -> list:
    """The weights for `shade` along a series of n members, palest first. `floor` is set so the
    first member is still clearly its own colour rather than a grey ghost."""
    if int(n) <= 1:
        return [1.0]
    return [floor + (1.0 - floor) * i / (int(n) - 1) for i in range(int(n))]


# The ColorBrewer sequential family an ordered series takes, by the hue (degrees) of its base
# colour: the nearest anchor wins. Each runs light -> dark with EVEN steps in perceived lightness
# and drifts in hue on the way (teal -> blue -> navy, yellow -> orange -> brown), which keeps the
# neighbours of a 7-level series apart where a one-hue ladder blurs them.
SERIES_CMAPS = ((0.0, "YlOrRd"), (25.0, "YlOrBr"), (45.0, "YlOrBr"), (100.0, "YlGn"),
                (160.0, "YlGn"), (205.0, "YlGnBu"), (265.0, "BuPu"), (325.0, "RdPu"),
                (360.0, "YlOrRd"))
SERIES_SPAN = (0.35, 1.0)     # the pale end of every map is cut: too faint for a line on white


def series_cmap(colour: str) -> str:
    """The SERIES_CMAPS family of `colour`; a grey (no hue) takes Greys."""
    import colorsys
    h, _l, sat = colorsys.rgb_to_hls(*mcolors.to_rgb(colour))
    if sat < 0.08:
        return "Greys"
    deg = h * 360.0
    return min(SERIES_CMAPS, key=lambda a: abs(a[0] - deg))[1]


def series_colours(colour: str, n: int, *, span: tuple = SERIES_SPAN) -> list:
    """n colours for an ORDERED series in the colour family of `colour`, light first, dark last.

    Not one hue lightened and darkened -- that only varies lightness, and the middle members of a
    long series blur on thin lines -- but the ColorBrewer sequential of that family (series_cmap):
    DLC blue runs YlGnBu, DLE vermillion YlOrBr, a red YlOrRd, a green YlGn, a pink RdPu. Lightness
    falls in even perceptual steps, so the order survives greyscale printing and every colour-vision
    deficiency; the hue drift is what keeps neighbours apart in colour.
    """
    cmap = plt.get_cmap(series_cmap(colour))
    lo, hi = (float(x) for x in span)
    if int(n) <= 1:
        return [tuple(cmap(hi)[:3])]
    return [tuple(cmap(lo + (hi - lo) * i / (int(n) - 1))[:3]) for i in range(int(n))]


def set_label(tag: str) -> str:
    """Acceptance-set tag -> display label, e.g. '4c2h+4c4h' -> '4C 2h+4C 4h'.

    combine's tags carry their construct: 'L.dlc' -> 'L DLC', and 'all-L' (every observable but
    construct L's) -> 'all but L'. A construct label is kept as written."""
    if tag == "all":
        return "all"
    if str(tag).startswith("all-"):
        return f"all but {str(tag)[4:]}"
    pretty = {"dlc": "DLC", "dle": "DLE", "4c2h": "4C 2h", "4c4h": "4C 4h"}

    def one(t):
        head, _, obs = t.rpartition(".")
        if head:
            return f"{head} {pretty.get(obs, obs.upper())}"
        return pretty.get(t, t.upper() if t.islower() else t)    # a construct label stays as written
    return "+".join(one(t) for t in str(tag).split("+"))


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


def new_sheet(ncols: int, nrows: int, *, panel: tuple[float, float] = (2.60, 2.00)):
    """A grid of small multiples for SCREENING, not for the manuscript: this is the one place
    allowed past TEXT_WIDTH, because a 20-panel sheet squeezed into 16 cm shows nothing. Returns
    (fig, flat list of axes) with shared axes; the caller switches off the panels it does not use."""
    apply_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel[0] * ncols, panel[1] * nrows),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    return fig, [a for row in axes for a in row]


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
