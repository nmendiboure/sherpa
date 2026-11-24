"""Drawing conventions shared by every sweep, as the manuscript figures use them.

- A panel title names the observable ("Encountering LYS2"), bold; no figure carries a slogan.
- A parameter a panel holds fixed is written inside the panel (`stamp`), not in a suptitle.
- Elapsed time is in hours, the allelic donor is LYS2, a rate keeps its YAML unit.
- A sweep's summary is summary_<factor>__<factor>.tsv, one row per number a figure or the text
  uses (`write_summary`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

from sherpa.analysis.figures import style as S

# A4, 25 mm margins: a 160 mm text block. Nothing is drawn wider, so a figure goes in at 1:1.
PAGE_W = S.TEXT_WIDTH
PANEL = 1.75                                # side of one square panel, inches
CBAR_W, LAB_W, TTL_H = 0.62, 0.45, 1.05     # room a colourbar / a y label / title + x label need
CMAP = "viridis"
FS = dict(title=9, label=8, cbar=8, tick=7, text=7, legend=7)

# the wording of the axes, said once, as the manuscript says it. The model's terminal event is
# D-loop EXTENSION (the code keys still say "recombination"/"commit"); a pairing is a synaptic
# complex, a D-loop is nascent until extended; LYS2 is the intended donor, anything else is
# off-target. No "yield": the share of cells extending a D-loop is the extension FRACTION, and a
# time read among the cells that got there is a median time, not a t1/2.
TIME = "time (h)"
CELLS = "fraction of cells"
FRACTION = "Fraction"
YIELD = "D-loop extension fraction with LYS2"
T_HALF = "$t_{1/2}$ (h, among successes)"
T_EXT = "Median extension time among successful cells (h)"
T_EXT_SHORT = "Median extension time on LYS2 (h)"
REACH, DLOOP, EXTEND = "Encountering LYS2", "D-loop with LYS2", "D-loop extension with LYS2"
FIDELITY = "D-loop fidelity"
CONV = "cells with a D-loop / cells reaching LYS2"
CONV_TITLE = "Fraction of cells forming a D-loop\namong cells reaching LYS2"
HOM_FRAC = "Hom D-loops fraction"
FID_LEG, DLOOP_LEG, EXT_LEG = "fidelity", "fraction on LYS2", "extension on LYS2"
DLC_Y, DLE_Y = "Proportion of D-loop", "Extended D-loops"
OBS = {"dlc": "DLC", "dle": "DLE", "4c2h": "4C 2h", "4c4h": "4C 4h"}

# fidelity green, yield blue: the pair every dose-response draws
C_FID, C_YLD = S.C["4c2h"], S.C["dlc"]
# intended donor green, off-target sites crimson: the substrate colours of Fig. 6 and 7
C_ALLELIC, C_ECTOPIC = "#1a7d3f", "#d81e5b"

_RC = {
    "axes.titlesize": FS["title"], "axes.titleweight": "bold", "axes.titlepad": 5.0,
    "axes.labelsize": FS["label"], "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
    "legend.fontsize": FS["legend"], "legend.title_fontsize": FS["legend"],
}


def apply():
    S.apply_style()
    matplotlib.rcParams.update(_RC)


# ---------------------------------------------------------------------------------------
# parameter wording
# ---------------------------------------------------------------------------------------
def symbol(p):
    return S.param_label(p)


def label(p):
    u = S.PARAM_UNITS.get(p)
    return f"{symbol(p)} ({u})" if u else symbol(p)


def value(p, v):
    u = S.PARAM_UNITS.get(p, "")
    return f"{symbol(p)} = {float(v):g} {u}".rstrip()


def held(fixed, order=None):
    """One line per held parameter, "kjump2 = 0.05 min-1", in `order` when given."""
    fixed = fixed or {}
    keys = [p for p in (order or fixed) if p in fixed and fixed[p] is not None]
    return "\n".join(value(p, fixed[p]) for p in keys)


def obs_text(observables):
    return " + ".join(OBS.get(o, o) for o in observables)


def levels(values, n=None):
    """The simulated levels of a parameter, thinned to n spread evenly across them."""
    lv = np.asarray(sorted(set(np.asarray(values, float))), float)
    if n is None or lv.size <= n:
        return list(lv)
    return list(lv[np.unique(np.round(np.linspace(0, lv.size - 1, n)).astype(int))])


def nearest(values, v):
    lv = np.asarray(sorted(set(np.asarray(values, float))), float)
    return float(lv[int(np.argmin(np.abs(lv - float(v))))])


# ---------------------------------------------------------------------------------------
# sheets
# ---------------------------------------------------------------------------------------
def grid(ncols, nrows=1, *, cbars=None, side=PANEL, **kw):
    """nrows x ncols square panels, never wider than the text block. `cbars` = colourbars the
    row carries (one per panel by default)."""
    apply()
    cbars = ncols if cbars is None else cbars
    w = min(PAGE_W, ncols * (side + 0.22) + LAB_W + cbars * CBAR_W)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, nrows * side + TTL_H),
                             layout="constrained", squeeze=False, **kw)
    for ax in axes.ravel():
        ax.set_box_aspect(1)
    return fig, axes


def sheet(n, **kw):
    fig, axes = grid(n, 1, **kw)
    return fig, list(axes[0])


def _fit(fig):
    # squared panels leave a band of empty page under a suptitle; measure it and take it out
    squared = [ax for ax in fig.axes
               if ax.get_label() != "<colorbar>" and ax.get_box_aspect() is not None]
    if not squared or fig._suptitle is None:
        return
    inv = fig.dpi_scale_trans.inverted()
    for _ in range(4):
        fig.canvas.draw()
        top = max(ax.get_tightbbox().transformed(inv).y1 for ax in squared)
        gap = fig._suptitle.get_tightbbox().transformed(inv).y0 - top
        if gap <= 0.02:
            return
        w, h = fig.get_size_inches()
        fig.set_size_inches(w, h - gap)


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _fit(fig)
    fig.savefig(path)
    plt.close(fig)
    return path


def suptitle(fig, text):
    fig.suptitle(text, fontsize=FS["title"], fontweight="bold")


def header(fig, axes, text):
    """A ruled column header over a group of panels (the "tau_open = 180 min" of Fig. 3F)."""
    axes = list(np.atleast_1d(axes).ravel())
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    boxes = [inv.transform(ax.get_tightbbox()) for ax in axes]
    x0, x1 = min(b[0, 0] for b in boxes), max(b[1, 0] for b in boxes)
    y = max(b[1, 1] for b in boxes) + 0.01
    fig.text(0.5 * (x0 + x1), y + 0.012, text, ha="center", va="bottom", fontsize=FS["title"])
    fig.add_artist(plt.Line2D([x0, x1], [y, y], transform=fig.transFigure, color="0.15", lw=0.8))


_LOC = {"lower left": (0.04, 0.04, "left", "bottom"), "lower right": (0.96, 0.04, "right", "bottom"),
        "upper left": (0.04, 0.96, "left", "top"), "upper right": (0.96, 0.96, "right", "top"),
        "center right": (0.96, 0.5, "right", "center"), "center left": (0.04, 0.5, "left", "center")}


def stamp(ax, text, loc="lower left", *, on_dark=False, size=None):
    """The parameter(s) a panel holds fixed, written inside it."""
    if not text:
        return
    x, y, ha, va = _LOC[loc]
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=size or FS["text"],
            color="white" if on_dark else "0.15", linespacing=1.3, zorder=7)


def subtitle(ax, text):
    """A regular-weight line under a panel title: the parameters the panel is drawn at."""
    if not text:
        return
    n = text.count("\n") + 1
    ax.set_title(ax.get_title(), pad=4.0 + 9.5 * n + 2.0)
    ax.text(0.5, 1.0, text, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=FS["text"], color="0.15", linespacing=1.3)


def legend(ax, *, loc="best", **kw):
    kw.setdefault("fontsize", FS["legend"])
    kw.setdefault("frameon", False)
    kw.setdefault("handlelength", 1.4)
    return ax.legend(loc=loc, **kw)


def row_major(handles, labels, ncol):
    """Matplotlib fills a legend column by column; reorder so it READS row by row (left to right,
    then down). Column j holds items j, j + ncol, ...: exactly the column sizes matplotlib gives."""
    order = [r * ncol + j for j in range(ncol) for r in range(-(-len(handles) // ncol))
             if r * ncol + j < len(handles)]
    return [handles[k] for k in order], [labels[k] for k in order]


def log_ticks(axis, subs=(1, 2, 3, 5)):
    # a gate or a size spans about a decade, where the default locator labels a single tick
    axis.set_major_locator(mticker.LogLocator(subs=subs))
    axis.set_minor_locator(mticker.NullLocator())
    axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))


def hour_ticks(ax, n_hours=8, step=2):
    ax.set_xlim(0, n_hours)
    ax.set_xticks(np.arange(0, n_hours + 1, step))


# ---------------------------------------------------------------------------------------
# maps
# ---------------------------------------------------------------------------------------
def edges(centers, log=True):
    c = np.asarray(centers, float)
    if c.size == 1:
        w = c[0] * 0.5 if log else 0.5
        return np.array([c[0] - w, c[0] + w])
    t = np.log10(c) if log else c
    m = 0.5 * (t[:-1] + t[1:])
    e = np.concatenate([[t[0] - (m[0] - t[0])], m, [t[-1] + (t[-1] - m[-1])]])
    return 10 ** e if log else e


def pivot(df, x, y, metric):
    g = df[[x, y, metric]].apply(pd.to_numeric, errors="coerce").dropna(subset=[x, y])
    piv = g.pivot_table(index=y, columns=x, values=metric, aggfunc="median")
    piv = piv.sort_index().sort_index(axis=1)
    return piv.columns.values.astype(float), piv.index.values.astype(float), piv.values


def heat(ax, df, x, y, metric, *, log_x=True, log_y=True, vmin=None, vmax=None, cmap=CMAP,
         log_c=False, title=""):
    xs, ys, Z = pivot(df, x, y, metric)
    if log_c:
        pos = Z[np.isfinite(Z) & (Z > 0)]
        norm = LogNorm(vmin or float(pos.min()), vmax or float(pos.max()))
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("0.92")                          # too few events to estimate, not zero
    pc = ax.pcolormesh(edges(xs, log_x), edges(ys, log_y), np.ma.masked_invalid(Z),
                       cmap=cm, norm=norm, shading="flat")
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel(label(x))
    ax.set_ylabel(label(y))
    ax.set_title(title)
    return pc


def cbar(fig, mappable, ax, text="", *, fraction=0.05, pad=0.03, log_ticks=False):
    cb = fig.colorbar(mappable, ax=ax, fraction=fraction, pad=pad)
    cb.set_label(text, fontsize=FS["cbar"])
    cb.ax.tick_params(labelsize=FS["tick"])
    cb.outline.set_visible(False)
    if log_ticks:
        cb.ax.yaxis.set_major_locator(mticker.LogLocator(subs=(1.0, 2.0, 5.0)))
        cb.ax.yaxis.set_minor_locator(mticker.NullLocator())
        cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    return cb


def shared_cbar(fig, mappable, axes, text=""):
    return cbar(fig, mappable, list(np.atleast_1d(axes).ravel()), text, fraction=0.03, pad=0.02)


# ---------------------------------------------------------------------------------------
# ordered series
# ---------------------------------------------------------------------------------------
def ladder(levels, colour=S.C["dlc"]):
    """Light-to-dark colours along an ordered series, so the order survives greyscale."""
    return [tuple(float(np.clip(v, 0.0, 1.0)) for v in rgb)
            for rgb in S.series_colours(colour, len(levels))]


def ladder_mappable(levels, colour=S.C["dlc"], *, log=True):
    lv = np.asarray(levels, float)
    norm = LogNorm(lv.min(), lv.max()) if log else Normalize(lv.min(), lv.max())
    sm = plt.cm.ScalarMappable(norm=norm, cmap=LinearSegmentedColormap.from_list("l", ladder(lv, colour)))
    sm.set_array([])
    return sm


def cmap_mappable(levels, *, log=True, cmap=CMAP):
    lv = np.asarray(levels, float)
    norm = LogNorm(lv.min(), lv.max()) if log else Normalize(lv.min(), lv.max())
    sm = plt.cm.ScalarMappable(norm=norm, cmap=plt.get_cmap(cmap))
    sm.set_array([])
    return sm


def trend(ax, x, y, n=12, band=True, colour="0.15"):
    """Median of y in log bins of x, with the p10-p90 envelope; returns the median band width."""
    d = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    d = d[d["x"] > 0]
    if not len(d):
        return np.nan
    g = d.groupby(pd.qcut(np.log10(d["x"]), n, duplicates="drop"), observed=True)
    med = g.median()
    width = np.nan
    if band:
        lo, hi = g["y"].quantile(0.1), g["y"].quantile(0.9)
        ax.fill_between(med["x"].to_numpy(), lo.to_numpy(), hi.to_numpy(),
                        color=colour, alpha=0.18, lw=0, zorder=3)
        width = float((hi - lo).median())
    ax.plot(med["x"], med["y"], "-", lw=1.4, color=colour, zorder=5)
    return width


def spread(df, by, metric, n=12):
    """Median p90-p10 of `metric` within log bins of `by`: what that one variable leaves
    unexplained. Small means the cloud collapses onto a curve."""
    d = df[[by, metric]].replace([np.inf, -np.inf], np.nan).dropna()
    d = d[d[by] > 0]
    if d[by].nunique() < 2:
        return np.nan
    g = d.groupby(pd.qcut(np.log10(d[by]), n, duplicates="drop"), observed=True)[metric]
    return float((g.quantile(0.9) - g.quantile(0.1)).median())


def ratio(num, den):
    """num/den with the den == 0 rows as nan rather than inf, so log bins stay finite."""
    return (num / den).replace([np.inf, -np.inf], np.nan)


def positive(df, *cols):
    """Split off the rows a log axis cannot hold: returns (rows where every col > 0, the rest).
    Everything here bins and plots in log space, so a 0 level (e.g. an r_off2 = 0 'no reversal'
    baseline) belongs beside the maps, not on them."""
    keep = np.ones(len(df), bool)
    for c in cols:
        keep &= pd.to_numeric(df[c], errors="coerce").to_numpy(float) > 0
    return df[keep], df[~keep]


def crossing(x, y, thr):
    """Smallest x at which y first reaches thr, interpolated; nan if it never does."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    for i in range(1, len(y)):
        if y[i - 1] < thr <= y[i]:
            return float(x[i - 1] + (x[i] - x[i - 1]) * (thr - y[i - 1]) / (y[i] - y[i - 1]))
    return np.nan


# ---------------------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------------------
class Summary:
    """quantity / value / how rows, written as summary_<factors>.tsv."""

    def __init__(self, *factors):
        self.factors = [str(f) for f in factors]
        self.rows = []

    def add(self, quantity, value, how=""):
        if isinstance(value, (float, np.floating)):
            value = round(float(value), 4)
        self.rows.append({"quantity": quantity, "value": value, "how": how})

    @property
    def name(self):
        return "summary_" + "__".join(self.factors) + ".tsv"

    def frame(self):
        return pd.DataFrame(self.rows, columns=["quantity", "value", "how"])

    def write(self, outdir):
        p = Path(outdir) / self.name
        p.parent.mkdir(parents=True, exist_ok=True)
        t = self.frame()
        t.to_csv(p, sep="\t", index=False)
        return p, t
