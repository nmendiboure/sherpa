from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm

from sherpa.analysis.figures import style as S

import loader as LD

LABELS = {
    "r_on": "$k_\\mathrm{on}$  (min$^{-1}$)",
    "r_off1": "$k_\\mathrm{off1}$  (min$^{-1}$)",
    "affinity": "$k_\\mathrm{on}/k_\\mathrm{off1}$",
    "probes_per_h": "probes per hour",
    "probes_long": "probes per hour  (nascent contacts)",
    "dloops_per_cell": "D-loops per cell",
    "fidelity": "D-loop fidelity",
    "conv": "P(D-loop | reached LYS2)",
}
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


def _trend(ax, x, y, n=18):
    """Median of y in log bins of x: the shape of a cloud, without a model."""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    d = d[d["x"] > 0]
    b = pd.qcut(np.log10(d["x"]), n, duplicates="drop")
    g = d.groupby(b, observed=True).median()
    ax.plot(g["x"], g["y"], "-", lw=1.4, color="0.25", zorder=5)


# =======================================================================================
# sampling -- what the two rates deliver: probe throughput, and the ceiling koff1 puts on it
# =======================================================================================
def fig_sampling(df, spec, outdir, fmt):
    fig, axes = _sheet(2, cbars=2)
    ax0, ax1 = axes[0]
    pc = _heat(ax0, df, spec, "probes_per_h", log_c=True, title="Probe rate")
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
    ax1.set_title("Probe rate saturates", fontsize=9)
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
               title="D-loop per encounter")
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
                        s=9, linewidths=0, alpha=0.85)
        _trend(ax, d[key], d["P__t_recombination"])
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
