from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm

from sherpa.analysis.figures import style as S

import loader as LD

LABELS = {
    "r_on": "$k_\\mathrm{on}$  (min$^{-1}$)",
    "r_off1": "$k_\\mathrm{off1}$  (min$^{-1}$)",
    "affinity": "$k_\\mathrm{on}/k_\\mathrm{off1}$",
    # One sample = one kon event: ksize nt of the NPF annealed to a k-mer-identical site.
    # The column keys still say "probes" (renaming them would invalidate every cached table);
    # only what the reader sees is "sample", which is what the manuscript calls it.
    "probes_per_h": "samples per hour",
    "probes_long": "samples per hour  (nascent contacts)",
    "dloops_per_cell": "D-loops per cell",
    "fidelity": "D-loop fidelity",
    # NOT a per-encounter probability: it is one set of cells over another set of cells, and a
    # cell counts once whether it took one visit to LYS2 or two thousand. Named for what it
    # divides, so it cannot be read as the conversion of a single sample.
    "conv": "cells with a D-loop on LYS2 / cells reaching LYS2",
}
OBS_LABELS = {"dlc": "DLC", "dle": "DLE", "4c2h": "4C 2h", "4c4h": "4C 4h"}
TIME_AXIS = "time  (h)"
Y_CELLS = "fraction of cells"
Y_RECOMB = "recombined with LYS2"
T_HALF = "$t_{1/2}$  (h, among successes)"
CMAP = "viridis"

# A4 with 25 mm margins = a 160 x 247 mm text block. Nothing is drawn wider, so a figure
# goes in at 1:1 and its 8 pt labels are 8 pt on the page. PANEL is the side of one square
# panel; three such figures stack inside the 247 mm.
PAGE_W = S.TEXT_WIDTH
PANEL = 1.75
_CBAR, _LAB, _TTL = 0.62, 0.45, 1.15


def _lab(k):
    return LABELS.get(k, k)


def _val(p, v):
    """"symbol = value unit", how a pinned rate is written everywhere in this module."""
    sym, _, unit = _lab(p).partition("  ")
    return f"{sym} = {float(v):g} {unit.strip().strip('()')}".rstrip()


def _fit(fig):
    """Take out the band of empty page constrained_layout leaves under the suptitle when the
    panels are squared and the text block caps the width."""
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


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _fit(fig)
    fig.savefig(path)
    plt.close(fig)
    return path


def _sheet(n, *, cbars=None, side=PANEL, nrows=1, **kw):
    S.apply_style()
    cbars = n if cbars is None else cbars
    w = min(PAGE_W, n * (side + 0.22) + _LAB + cbars * _CBAR)
    fig, axes = plt.subplots(nrows, n, figsize=(w, nrows * side + _TTL), layout="constrained",
                             squeeze=False, **kw)
    for ax in axes.ravel():
        ax.set_box_aspect(1)
    return fig, axes


def _ladder(levels, colour="#0072B2"):
    return [tuple(float(np.clip(v, 0.0, 1.0)) for v in rgb)
            for rgb in S.series_colours(colour, len(levels))]


def _cbar(fig, mappable, ax, label, fraction=0.05):
    cb = fig.colorbar(mappable, ax=ax, fraction=fraction, pad=0.03)
    cb.set_label(label, fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    return cb


def _log_ticks(cb):
    """A LogNorm spanning about a decade gets one labelled tick from the default locator, or
    none. Label the 1-2-5 ladder instead, so the reader can put a number on a colour."""
    cb.ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
    cb.ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    return cb


# ---------------------------------------------------------------------------------------
# grid drawing
# ---------------------------------------------------------------------------------------
def _edges(centers, log=True):
    c = np.asarray(centers, float)
    if c.size == 1:
        return np.array([c[0] * 0.5, c[0] * 1.5]) if log else np.array([c[0] - .5, c[0] + .5])
    t = np.log10(c) if log else c
    mids = 0.5 * (t[:-1] + t[1:])
    e = np.concatenate([[t[0] - (mids[0] - t[0])], mids, [t[-1] + (t[-1] - mids[-1])]])
    return 10 ** e if log else e


def _pivot(df, x, y, metric):
    g = df[[x, y, metric]].apply(pd.to_numeric, errors="coerce").dropna(subset=[x, y])
    piv = g.pivot_table(index=y, columns=x, values=metric).sort_index().sort_index(axis=1)
    return piv.columns.values.astype(float), piv.index.values.astype(float), piv.values


def _heat(ax, df, spec, metric, *, vmin=None, vmax=None, cmap=CMAP, title="", log_c=False):
    x, y = spec["x"], spec["y"]
    xs, ys, Z = _pivot(df, x, y, metric)
    if log_c:
        pos = Z[np.isfinite(Z) & (Z > 0)]
        norm = LogNorm(vmin or float(pos.min()), vmax or float(pos.max()))
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("0.92")                      # too few events to estimate, not zero
    pc = ax.pcolormesh(_edges(xs), _edges(ys), np.ma.masked_invalid(Z), cmap=cm, norm=norm,
                       shading="flat")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(_lab(x))
    ax.set_ylabel(_lab(y))
    ax.set_title(title, fontsize=9)
    return pc


def _trend(ax, x, y, n=12, band=False):
    """Median of y in log bins of x: the shape of a cloud, without a model. With `band`, the
    p10-p90 envelope too, and the median envelope width is returned -- on two scatters of the
    same 900 points the eye cannot compare spreads, because it reads the outline of the cloud
    and not its density. The ribbon is the comparison the panels are making."""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    d = d[d["x"] > 0]
    g = d.groupby(pd.qcut(np.log10(d["x"]), n, duplicates="drop"), observed=True)
    med = g.median()
    width = np.nan
    if band:
        lo, hi = g["y"].quantile(0.1), g["y"].quantile(0.9)
        ax.fill_between(med["x"].to_numpy(), lo.to_numpy(), hi.to_numpy(),
                        color="0.15", alpha=0.22, lw=0, zorder=4)
        width = float((hi - lo).median())
    ax.plot(med["x"], med["y"], "-", lw=1.6, color="0.15", zorder=5)
    return width


# =======================================================================================
# sampling -- what the two rates deliver: sampling throughput, and the ceiling koff1 puts on it
# =======================================================================================
def fig_sampling(df, spec, outdir, fmt):
    fig, axes = _sheet(2, cbars=2)
    ax0, ax1 = axes[0]
    pc = _heat(ax0, df, spec, "probes_per_h", log_c=True, title="Sampling rate")
    _cbar(fig, pc, ax0, _lab("probes_long"))

    x, y = spec["x"], spec["y"]
    keep = LD.levels(df[y], 8)
    norm = LogNorm(float(min(keep)), float(max(keep)))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("l", _ladder(keep))
    for lv, c in zip(keep, _ladder(keep)):
        s = df[np.isclose(df[y], lv)].groupby(x)["probes_per_h"].median().sort_index()
        ax1.plot(s.index, s.values, "-", lw=1.2, color=c)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(_lab(x))
    ax1.set_ylabel(_lab("probes_per_h"))
    ax1.set_title("Sampling rate saturation", fontsize=9)
    ax1.grid(alpha=0.15)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    _cbar(fig, sm, ax1, _lab(y))
    fig.suptitle("Sampling", fontsize=10)
    return _save(fig, Path(outdir) / f"sampling.{fmt}")


# =======================================================================================
# outcome_maps -- the three steps of the pathway on one [0, 1] scale
# =======================================================================================
def fig_outcomes(df, spec, outdir, fmt):
    fig, axes = _sheet(3, cbars=1)
    panels = [("P__t_1st_association", "reached LYS2"),
              ("P__t_1st_dloop", "D-loop on LYS2"),
              ("P__t_recombination", Y_RECOMB)]
    pc = None
    for ax, (m, ttl) in zip(axes[0], panels):
        pc = _heat(ax, df, spec, m, vmin=0.0, vmax=1.0, title=ttl)
    for ax in axes[0][1:]:
        ax.set_ylabel("")
    cb = fig.colorbar(pc, ax=list(axes[0]), fraction=0.03, pad=0.02)
    cb.set_label(Y_CELLS, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("Yield", fontsize=10)
    return _save(fig, Path(outdir) / f"outcome_maps.{fmt}")


# =======================================================================================
# efficiency -- what a visit is worth, and what the sampling costs in specificity
# =======================================================================================
def fig_efficiency(df, spec, outdir, fmt):
    fig, axes = _sheet(2)
    ax0, ax1 = axes[0]
    pc = _heat(ax0, df, spec, "conv", vmin=0.0, vmax=1.0, cmap="magma",
               title="D-loop among cells that reached LYS2")
    _cbar(fig, pc, ax0, _lab("conv"))
    pc = _heat(ax1, df, spec, "fidelity", vmin=0.5, vmax=0.9, cmap="magma",
               title="D-loop fidelity")
    _cbar(fig, pc, ax1, "homologous / all D-loops")
    ax1.set_ylabel("")
    fig.suptitle("Efficiency and fidelity", fontsize=10)
    return _save(fig, Path(outdir) / f"efficiency.{fmt}")


# =======================================================================================
# load -- what the sampling produces in absolute numbers, on the donor and on the decoys
# =======================================================================================
def fig_load(df, spec, outdir, fmt):
    fig, axes = _sheet(2, cbars=1, sharey=True)
    lo = float(np.nanmin(df[["hom_per_cell", "het_per_cell"]].to_numpy()))
    hi = float(np.nanmax(df[["hom_per_cell", "het_per_cell"]].to_numpy()))
    pc = None
    for ax, m, ttl in ((axes[0][0], "hom_per_cell", "on LYS2"),
                       (axes[0][1], "het_per_cell", "elsewhere in the genome")):
        pc = _heat(ax, df, spec, m, vmin=lo, vmax=hi, log_c=True, title=ttl)
    axes[0][1].set_ylabel("")
    cb = fig.colorbar(pc, ax=list(axes[0]), fraction=0.03, pad=0.02)
    cb.set_label(_lab("dloops_per_cell"), fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("D-loop load", fontsize=10)
    return _save(fig, Path(outdir) / f"load.{fmt}")


# =======================================================================================
# first_passage -- the ECDFs themselves: plateau = yield, slope = speed
# =======================================================================================
def fig_first_passage(rows, spec, outdir, fmt, *, dt_s=1.0):
    """`rows` = [(swept param, held param, held value, {level: {event: curve}})], one per row."""
    fig, axes = _sheet(2, cbars=1, nrows=len(rows), sharey=True, sharex=True, side=1.55)
    events = (("t_1st_association", "reaching LYS2"), ("t_recombination", "recombining with LYS2"))
    for r, (swept, held, held_val, curves) in enumerate(rows):
        levels = sorted(curves)
        cols = _ladder(levels)
        for ax, (ev, ttl) in zip(axes[r], events):
            for lv, c in zip(levels, cols):
                y = curves[lv].get(ev)
                if y is None:
                    continue
                ax.plot(np.arange(y.size) * (dt_s / 3600.0), y, lw=1.1, color=c)
            ax.set_ylim(0, 1.02)
            ax.set_xticks(np.arange(0, 9, 2))
            ax.grid(alpha=0.15)
            if r == 0:
                ax.set_title(ttl, fontsize=9)
            if r == len(rows) - 1:
                ax.set_xlabel(TIME_AXIS)
        axes[r][0].set_ylabel(Y_CELLS)
        lv = np.array(levels, float)
        sm = plt.cm.ScalarMappable(
            norm=LogNorm(lv.min(), lv.max()),
            cmap=matplotlib.colors.LinearSegmentedColormap.from_list("l", cols))
        sm.set_array([])
        cb = fig.colorbar(sm, ax=list(axes[r]), fraction=0.03, pad=0.02)
        cb.set_label(f"{_lab(swept)}\nat {_val(held, held_val)}", fontsize=7)
        cb.ax.tick_params(labelsize=7)
    fig.suptitle("First passage", fontsize=10)
    return _save(fig, Path(outdir) / f"first_passage.{fmt}")


# =======================================================================================
# speed -- t1/2 among the cells that get there, so it reads as a speed and not as a yield
# =======================================================================================
def fig_speed(df, spec, outdir, fmt):
    fig, axes = _sheet(2, cbars=1, sharey=True)
    x, y = spec["x"], spec["y"]
    cols = ["th__t_1st_association", "th__t_recombination"]
    d = df[[x, y] + cols + ["P__t_1st_association", "P__t_recombination"]].apply(
        pd.to_numeric, errors="coerce")
    for tcol, pcol in zip(cols, ("P__t_1st_association", "P__t_recombination")):
        d.loc[d[pcol] < 0.10, tcol] = np.nan       # a median over a handful of cells is noise
        d[tcol] = d[tcol] / 60.0

    all_levels = np.sort(d[y].dropna().unique())
    keep = LD.levels(all_levels, 7)
    norm = LogNorm(all_levels.min(), all_levels.max())
    cmap = plt.get_cmap(CMAP)
    for ax, m, ttl in ((axes[0][0], cols[0], "reaching LYS2"),
                       (axes[0][1], cols[1], "recombining with LYS2")):
        for lv in keep:
            s = d[np.isclose(d[y], lv)].groupby(x)[m].median().sort_index()
            # one sim per grid point: a 3-point rolling median takes the sampling jitter of
            # the curve out without touching its shape
            s = s.rolling(3, center=True, min_periods=1).median()
            ax.plot(s.index, s.values, "-", lw=1.1, color=cmap(norm(lv)))
        ax.set_xscale("log")
        ax.set_xlabel(_lab(x))
        ax.set_title(ttl, fontsize=9)
        ax.grid(alpha=0.15)
    axes[0][0].set_ylabel(T_HALF)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=list(axes[0]), fraction=0.03, pad=0.02)
    cb.set_label(_lab(y), fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("Speed", fontsize=10)
    return _save(fig, Path(outdir) / f"speed.{fmt}")


# =======================================================================================
# control -- the outcome follows the throughput, not the affinity
# =======================================================================================
def fig_control(df, spec, outdir, fmt):
    d = df.assign(affinity=df["r_on"] / df["r_off1"])
    fig, axes = _sheet(2, cbars=2, sharey=True)
    norm = LogNorm(d["r_off1"].min(), d["r_off1"].max())
    for ax, key, ttl in ((axes[0][0], "probes_per_h", "throughput"),
                         (axes[0][1], "affinity", "affinity")):
        sc = ax.scatter(d[key], d["P__t_recombination"], c=d["r_off1"], norm=norm, cmap=CMAP,
                        s=9, linewidths=0, alpha=0.85, rasterized=True)
        w = _trend(ax, d[key], d["P__t_recombination"], band=True)
        # the claim of the figure, written down: how much yield one variable leaves unexplained
        ax.text(0.04, 0.96, f"p10-p90 = {w:.2f}", transform=ax.transAxes, fontsize=7.5,
                va="top", color="0.15")
        ax.set_xscale("log")
        ax.set_xlabel(_lab(key))
        ax.set_ylim(0, 1.0)
        ax.set_title(ttl, fontsize=9)
        ax.grid(alpha=0.15)
        _cbar(fig, sc, ax, _lab("r_off1"))
    axes[0][0].set_ylabel(Y_RECOMB)
    fig.suptitle("What sets the outcome", fontsize=10)
    return _save(fig, Path(outdir) / f"control.{fmt}")


# =======================================================================================
# tradeoff -- what the throughput costs, and what it does not
# =======================================================================================
def fig_tradeoff(df, spec, outdir, fmt):
    d = df.dropna(subset=["fidelity", "P__t_recombination", "th__t_recombination"]).copy()
    d = d[d["P__t_recombination"] > 0.05]
    d["t_h"] = d["th__t_recombination"] / 60.0
    fig, axes = _sheet(2, cbars=2)
    norm = LogNorm(d["probes_per_h"].min(), d["probes_per_h"].max())
    for ax, key, ylab, ttl in ((axes[0][0], "fidelity", _lab("fidelity"), "Fidelity"),
                               (axes[0][1], "t_h", "$t_{1/2}$ to recombine  (h)", "Speed")):
        sc = ax.scatter(d["P__t_recombination"], d[key], c=d["probes_per_h"], norm=norm,
                        cmap=CMAP, s=9, linewidths=0, alpha=0.85)
        ax.set_xlabel(Y_RECOMB)
        ax.set_ylabel(ylab)
        ax.set_title(ttl, fontsize=9)
        ax.grid(alpha=0.15)
        _cbar(fig, sc, ax, _lab("probes_per_h"))
    fig.suptitle("Cost of a fast search", fontsize=10)
    return _save(fig, Path(outdir) / f"tradeoff.{fmt}")


# =======================================================================================
# turnover -- where a sample goes, and what koff1 is actually buying
# =======================================================================================
def _sci_axis(ax):
    """Log y ticks on the 1-2-5 ladder, labelled. The default log formatter labels whole
    decades only, which over a 15x range leaves a single number on the axis."""
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())

    def fmt(v, _):
        if not np.isfinite(v) or v <= 0:
            return ""
        e = int(np.floor(np.log10(v)))
        m = v / 10.0 ** e
        ms = f"{m:.0f}" if abs(m - round(m)) < 0.05 else f"{m:.1f}"
        return f"$10^{{{e}}}$" if ms == "1" else f"${ms}\\times10^{{{e}}}$"

    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fmt))


def _accepted_span(ax, best, y, label=None):
    """The koff1 interval spanned by the k best-fitting theta. The wash reads on a white
    panel, the dashed edges read on top of a filled one -- both are drawn so the band shows
    the same way whatever the panel is made of."""
    if best is None or not len(best):
        return
    lo, hi = float(best[y].min()), float(best[y].max())
    ax.axvspan(lo, hi, color=S.C["accept"], alpha=0.12, lw=0, zorder=0)
    for i, v in enumerate((lo, hi)):
        ax.axvline(v, ls=(0, (4, 2)), lw=1.0, color=S.C["accept"], zorder=6,
                   label=label if i == 0 else None)


def fig_turnover(df, spec, outdir, fmt, *, best=None):
    """What koff1 buys, decomposed: throughput x efficiency = what actually gets built.

    LEFT, samples per cell, split by what ended them, in ABSOLUTE numbers. The relocation
    band is a residual (n_kon - n_koff1 - n_kdloop), but a checkable one: divided by n_moves
    it gives 0.7-105 samples per relocation, i.e. the standing pool of bound fragments the
    filament drops when it changes bin, which is exactly what Filament.reset does. Stacking fractions
    here would be a symmetric non-result -- the two channels sum to 1 by construction, so the
    second band would carry nothing the first does not. In counts they do not sum to a constant:
    the total nearly triples with koff1, which is the whole point. Below koff1 ~ 0.07 the
    filament's captures are wiped wholesale when it relocates, above it koff1 recycles them
    itself, and turnover simply changes hands.

    MIDDLE, what one sample is worth. Flat over three decades because sampling and nucleation
    rise in LOCKSTEP there (x1.36 and x1.37 up to koff1 = 0.07): every extra sample buys a
    D-loop at the same rate. It then falls, and mostly by DILUTION -- across the full range
    samples per cell go x2.8 while D-loops per cell go x0.75.

    RIGHT, the product, which is what the cell gets. It is NOT monotonic -- each kon has a koff1
    that maximises it -- and that is exactly what a ratio against a growing denominator hides,
    so the middle panel alone would mislead. Drawn as a ladder in kon rather than a median over
    it, because the optimum MOVES: it sits near koff1 0.007 at kon 0.006 and near 1.2 at kon
    0.9. Collapsing that onto one curve invents a single optimum that no slice actually has.
    """
    x, y = spec["x"], spec["y"]
    # Aggregated on EVERY sim, not on the subset that survives the min-events guard on
    # `matured`: that guard is a criterion on the D-loop count and has nothing to say about how
    # much a run sampled. Filtering by it here silently dropped the low-kon rows and nearly
    # doubled the top of the stack (5205 -> 9352 samples per cell at the high-koff1 end).
    d = df.dropna(subset=["probes_per_cell", "released"])
    g = d.groupby(y)
    lv = np.array(sorted(g.groups), float)

    # The split on the left is a genuine function of koff1 alone -- at fixed koff1 it moves by
    # 0.006 over the whole kon range -- so there one median curve is the honest drawing.
    tot = g["probes_per_cell"].median().reindex(lv).to_numpy()
    by_koff1 = tot * g["released"].median().reindex(lv).to_numpy()

    fig, axes = _sheet(3, cbars=1)
    ax0, ax1, ax2 = axes[0]

    ax0.fill_between(lv, 0, by_koff1, color=S.C["dlc"], alpha=0.85, lw=0)
    ax0.fill_between(lv, by_koff1, tot, color=S.C["abc"], alpha=0.85, lw=0)
    # the two bands ARE the total -- there is no third channel, and the white above the stack
    # is empty axis. Drawing the envelope says so without a legend entry for "nothing".
    ax0.plot(lv, tot, "-", lw=1.1, color="0.15", zorder=4)
    # labelled in place: a legend box on a two-colour stack costs more than it explains
    ax0.text(0.05, 0.94, "cleared on\nrelocation", transform=ax0.transAxes, fontsize=7,
             va="top", color="0.15")
    ax0.text(0.95, 0.10, "released by\n$k_\\mathrm{off1}$", transform=ax0.transAxes,
             fontsize=7, va="bottom", ha="right", color="white")
    ax0.set_ylim(0, None)
    ax0.set_ylabel("samples per cell")
    ax0.set_title("Sampling throughput", fontsize=9)

    all_kon = np.sort(d[x].dropna().unique())
    norm = LogNorm(float(all_kon.min()), float(all_kon.max()))
    cmap = plt.get_cmap(CMAP)
    for lvx in LD.levels(all_kon, 6):
        s = d[np.isclose(d[x], lvx)].sort_values(y)
        for ax, col in ((ax1, "matured"), (ax2, "lys2_dloops_per_cell")):
            # one sim per grid point: a 3-point rolling median takes the sampling jitter out
            # without touching the shape, the same treatment fig_speed gives its ladders
            v = s.set_index(y)[col].rolling(3, center=True, min_periods=1).median()
            ax.plot(v.index, v.values, "-", lw=1.1, color=cmap(norm(lvx)))

    ax1.set_yscale("log")
    _sci_axis(ax1)
    ax1.set_ylabel("D-loops per sample")
    ax1.set_title("Yield per sample", fontsize=9)
    ax2.set_ylim(0, None)
    ax2.set_ylabel("D-loops on LYS2 per cell")
    ax2.set_title("D-loop output", fontsize=9)

    for ax in (ax0, ax1, ax2):
        # the band is named on the middle panel, whose lower-left corner is the only empty
        # one in the row -- on ax0 a legend lands on the in-place area labels
        _accepted_span(ax, best, y, label="fits DLC + DLE" if ax is ax1 else None)
        ax.set_xscale("log")
        ax.set_xlim(lv.min(), lv.max())
        ax.set_xlabel(_lab(y))
        ax.grid(alpha=0.15)
    if best is not None and len(best):
        ax1.legend(loc="lower left", fontsize=6.5, framealpha=0.9, frameon=True,
                   edgecolor="none", facecolor="white", handlelength=1.4, borderpad=0.3)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=[ax1, ax2], fraction=0.03, pad=0.02)
    cb.set_label(_lab(x), fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("Turnover", fontsize=10)
    return _save(fig, Path(outdir) / f"turnover.{fmt}")


# =======================================================================================
# jointfit -- where on the grid the best fits to the experiments actually sit
# =======================================================================================
def obs_text(observables):
    return " + ".join(OBS_LABELS.get(o, o) for o in observables)


def _mark_best(ax, best, spec, *, legend=False):
    """The k best-fitting theta on whatever map the axis already holds, all drawn alike: the
    spread of chi^2 across the top k is inside the noise floor, so the 1st is not distinguishable
    from the kth and nothing here should suggest an order. Stroked white to read on either end
    of the colour scale."""
    x, y = spec["x"], spec["y"]
    ax.scatter(best[x], best[y], s=30, marker="o", facecolors="none", edgecolors="#1a1a1a",
               lw=1.0, zorder=5, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
               label=f"{len(best)} best" if legend else None)
    if legend:
        ax.legend(loc="lower left", fontsize=7, framealpha=0.85, frameon=True, edgecolor="none",
                  facecolor="white", handletextpad=0.2, borderpad=0.25, labelspacing=0.25)


def fig_jointfit(df, spec, pareto, best, observables, outdir, fmt):
    """`pareto` = every scored theta on the sweep's axes, `best` = its k smallest d_joint."""
    name = obs_text(observables)
    fig, axes = _sheet(2)
    ax0, ax1 = axes[0]

    # low is good, so the map is reversed: the bright corner is the one that fits. Log, because
    # a chi^2 that is 10x too large and one that is 30x too large are both simply "rejected".
    pc = _heat(ax0, pareto, spec, "d_joint", cmap="viridis_r", log_c=True,
               title=f"Fit to {name}")
    _log_ticks(_cbar(fig, pc, ax0, f"summed $\\chi^2$  ({name})"))
    _mark_best(ax0, best, spec, legend=True)

    pc = _heat(ax1, df, spec, "P__t_recombination", vmin=0.0, vmax=1.0,
               title="Yield at those rates")
    _cbar(fig, pc, ax1, Y_RECOMB)
    _mark_best(ax1, best, spec)
    ax1.set_ylabel("")

    fig.suptitle(f"Best {len(best)} fits to {name}", fontsize=10)
    return _save(fig, Path(outdir) / f"jointfit_best.{fmt}")
