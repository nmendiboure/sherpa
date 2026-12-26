"""Drawing conventions shared by every sweep, as the manuscript figures use them.

- A panel title names the observable ("Encountering LYS2"), bold; no figure carries a slogan.
- A parameter a panel holds fixed is written inside the panel (`stamp`), not in a suptitle.
- Elapsed time is in hours, the target donor is LYS2, a rate keeps its YAML unit.
- A sweep's summary is summary_<factor>__<factor>.tsv, one row per number a figure or the text
  uses (`Summary`).
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

from sherpa.analysis.figures import style as S
from sherpa.smoothing import smooth

# A4, 25 mm margins: a 160 mm text block. Nothing is drawn wider, so a figure goes in at 1:1.
PAGE_W = S.TEXT_WIDTH
PANEL = 1.75                                # side of one square panel, inches
CBAR_W, LAB_W, TTL_H = 0.62, 0.45, 1.05     # room a colourbar / a y label / title + x label need
CMAP = "viridis"
FS = dict(title=8, label=8, cbar=8, tick=7, text=7, legend=7)

# The wording of the axes. A time is a median among the cells that got there.
TIME = "time (h)"
CELLS = "fraction of cells"
YIELD = "D-loop extension fraction with LYS2"
T_HALF = "$t_{1/2}$ (h, among successes)"
T_EXT = "Median extension time among successful cells (h)"
REACH, DLOOP, EXTEND = "Encountering LYS2", "D-loop with LYS2", "D-loop extension with LYS2"
FIDELITY = "D-loop fidelity"
CONV = "cells with a D-loop / cells reaching LYS2"
CONV_TITLE = "Fraction of cells forming a D-loop\namong cells reaching LYS2"
ONTARGET_FRAC = "On-target D-loop fraction"
DLC_Y = "Proportion of D-loop"

_RC = {
    "axes.titlesize": FS["title"], "axes.titleweight": "bold", "axes.titlepad": 5.0,
    "axes.labelsize": FS["label"], "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
    "legend.fontsize": FS["legend"], "legend.title_fontsize": FS["legend"],
}


def apply():
    S.apply_style()
    matplotlib.rcParams.update(_RC)


# ---------------------------------------------------------------------
# parameter wording
# ---------------------------------------------------------------------
def symbol(p):
    return S.param_label(p)


def label(p):
    u = S.PARAM_UNITS.get(p)
    return f"{symbol(p)} ({u})" if u else symbol(p)


def value(p, v):
    u = S.PARAM_UNITS.get(p, "")
    return f"{symbol(p)} = {S.param_value(p, v)} {u}".rstrip()


def held(fixed, order=None):
    """One line per held parameter, "kjump2 = 0.05 min-1", in `order` when given."""
    fixed = fixed or {}
    keys = [p for p in (order or fixed) if p in fixed and fixed[p] is not None]
    return "\n".join(value(p, fixed[p]) for p in keys)


def obs_text(observables):
    return " + ".join(S.set_label(o) for o in observables)


def levels(values, n=None):
    """The simulated levels of a parameter, thinned to n spread evenly across them."""
    lv = np.asarray(sorted(set(np.asarray(values, float))), float)
    if n is None or lv.size <= n:
        return list(lv)
    return list(lv[np.unique(np.round(np.linspace(0, lv.size - 1, n)).astype(int))])


def smooth_levels(series):
    """Moving median along the levels of a parameter, one level on each side: a grid has a single
    simulation per point."""
    return pd.Series(smooth(series, 1, np.nanmedian), series.index)


def nearest(values, v):
    lv = np.unique(np.asarray(values, float))
    return float(lv[np.argmin(np.abs(lv - v))])


def reference(values, param, wanted):
    """The simulated value of a parameter closest to the reference `wanted`."""
    found = nearest(values, wanted)
    if not np.isclose(found, wanted):
        print(f"{param}: {wanted:g} is not in the grid, {found:g} is used as the reference")
    return found


def conversion(df, min_reaching=0.02):
    """Among the cells that reach LYS2, those that form a D-loop there; nan where too few reach it."""
    reach = df["P__t_1st_association"]
    return (df["P__t_1st_dloop"] / reach).where(reach > min_reaching)


def speed_curves(df, x, y, event, *, n_levels, min_p, smoothed=False):
    """{level of y: median time of the event along x}. Without the points where a fraction of the cells
    below min_p gets there: a median over a handful of cells is noise."""
    d = df[df[f"P__{event}"] >= min_p]
    curves = {}
    for level in levels(df[y].dropna(), n_levels):
        s = d[np.isclose(d[y], level)].groupby(x)[f"th__{event}"].median().reindex(np.unique(df[x]))
        curves[level] = smooth_levels(s) if smoothed else s
    return curves


def add_speed_range(summary, prefix, curves, event):
    """The slowest and the fastest points of speed_curves."""
    t = pd.concat(curves.values())
    summary.add(f"{prefix}_slowest_h", t.max(), f"max of the th__{event} ladder fig_speed draws")
    summary.add(f"{prefix}_fastest_h", t.min(), "min of the same ladder")


# ---------------------------------------------------------------------
# sheets
# ---------------------------------------------------------------------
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
    for ax in fig.axes:
        _short_log_axes(ax)
    _fit(fig)
    fig.savefig(path)
    plt.close(fig)
    return path


def suptitle(fig, text):
    fig.suptitle(text, fontsize=FS["title"], fontweight="bold")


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


def log_ticks(axis, subs=(1, 2, 3, 5)):
    # a gate or a size spans about a decade, where the default locator labels a single tick
    axis.set_major_locator(mticker.LogLocator(subs=subs))
    axis.set_minor_locator(mticker.NullLocator())
    axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))


def _short_log_axes(ax):
    """0.2, 0.5, 1 on a log axis or colourbar of less than two decades: matplotlib would write every
    minor tick (2x10^-1, 3x10^-1...), one over the other on a panel this small. An axis whose ticks were
    already chosen is left alone."""
    for axis, scale, (low, high) in ((ax.xaxis, ax.get_xscale(), sorted(ax.get_xlim())),
                                     (ax.yaxis, ax.get_yscale(), sorted(ax.get_ylim()))):
        chosen = (isinstance(axis.get_minor_locator(), mticker.NullLocator)
                  or isinstance(axis.get_minor_formatter(), mticker.NullFormatter))
        if scale == "log" and not chosen and high < 100 * low:
            log_ticks(axis, (1, 2, 5))


def hour_ticks(ax, n_hours=8, step=2):
    ax.set_xlim(0, n_hours)
    ax.set_xticks(np.arange(0, n_hours + 1, step))


# ---------------------------------------------------------------------
# maps
# ---------------------------------------------------------------------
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


def cbar(fig, mappable, ax, text="", *, fraction=0.05, pad=0.03):
    cb = fig.colorbar(mappable, ax=ax, fraction=fraction, pad=pad)
    cb.set_label(text, fontsize=FS["cbar"])
    cb.ax.tick_params(labelsize=FS["tick"])
    cb.outline.set_visible(False)
    return cb


def shared_cbar(fig, mappable, axes, text=""):
    return cbar(fig, mappable, list(np.atleast_1d(axes).ravel()), text, fraction=0.03, pad=0.02)


# ---------------------------------------------------------------------
# ordered series
# ---------------------------------------------------------------------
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


# ---------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------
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
