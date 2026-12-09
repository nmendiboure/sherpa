from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from sherpa.analysis.figures import style as S
from sherpa.analysis.sweep import common as C


# One sample = one kon event: ksize nt of the filament annealed to a k-mer-identical site, i.e. one
# synaptic complex. The table keys still say "probes"; the axes say "8-mer contacted", as Fig. 4
# does, and a per-sample ratio keeps the word "sample".
SAMPLES_H = "8-mer contacted per hour"
SAMPLES_CELL = "8-mer contacted per cell"


# =======================================================================================
# sampling -- what the two rates deliver, and the ceiling koff1 puts on it (Fig. 4A)
# =======================================================================================
def fig_sampling(df, x, y, outdir, fmt):
    fig, (ax0, ax1) = C.sheet(2, cbars=2)
    pc = C.heat(ax0, df, x, y, "probes_per_h", log_c=True, title="Sampling rate")
    C.cbar(fig, pc, ax0, SAMPLES_H)

    keep = C.levels(df[y], 8)
    for lv, c in zip(keep, C.ladder(keep)):
        s = df[np.isclose(df[y], lv)].groupby(x)["probes_per_h"].median().sort_index()
        ax1.plot(s.index, s.values, "-", lw=1.2, color=c)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    _log_axis(ax1, SAMPLES_H)
    ax1.set_xlabel(C.label(x))
    ax1.set_title("Sampling rate\nsaturation")
    ax1.grid(alpha=0.15)
    C.cbar(fig, C.ladder_mappable(keep), ax1, C.label(y))
    return C.save(fig, Path(outdir) / f"sampling.{fmt}")


# =======================================================================================
# outcome_maps -- the three steps of the search on one [0, 1] scale (Fig. S4C)
# =======================================================================================
def fig_outcomes(df, x, y, outdir, fmt):
    fig, axes = C.sheet(3, cbars=1)
    panels = [("P__t_1st_association", C.REACH),
              ("P__t_1st_dloop", "Cell forming at least 1 D-loop\nwith LYS2"),
              ("P__t_recombination", C.EXTEND)]
    for ax, (m, ttl) in zip(axes, panels):
        pc = C.heat(ax, df, x, y, m, vmin=0.0, vmax=1.0, title=ttl)
    for ax in axes[1:]:
        ax.set_ylabel("")
    C.shared_cbar(fig, pc, axes, C.CELLS)
    return C.save(fig, Path(outdir) / f"outcome_maps.{fmt}")


# =======================================================================================
# efficiency -- what a visit is worth, and what the sampling costs in specificity (Fig. S4D)
# =======================================================================================
def fig_efficiency(df, x, y, outdir, fmt):
    fig, (ax0, ax1) = C.sheet(2)
    pc = C.heat(ax0, df, x, y, "conv", vmin=0.0, vmax=1.0, cmap="magma", title=C.CONV_TITLE)
    C.cbar(fig, pc, ax0, "")
    pc = C.heat(ax1, df, x, y, "fidelity", vmin=0.5, vmax=0.9, cmap="magma",
                title=f"{C.FIDELITY}\n(formed with LYS2)")
    C.cbar(fig, pc, ax1, "fraction")
    ax1.set_ylabel("")
    return C.save(fig, Path(outdir) / f"efficiency.{fmt}")


# =======================================================================================
# load -- the D-loops the sampling produces, on the donor and elsewhere
# =======================================================================================
def fig_load(df, x, y, outdir, fmt):
    fig, axes = C.sheet(2, cbars=1, sharey=True)
    lo = float(np.nanmin(df[["ontarget_per_cell", "offtarget_per_cell"]].to_numpy()))
    hi = float(np.nanmax(df[["ontarget_per_cell", "offtarget_per_cell"]].to_numpy()))
    for ax, m, ttl in ((axes[0], "ontarget_per_cell", "D-loops on LYS2"),
                       (axes[1], "offtarget_per_cell", "Off-target D-loops")):
        pc = C.heat(ax, df, x, y, m, vmin=lo, vmax=hi, log_c=True, title=ttl)
    axes[1].set_ylabel("")
    C.shared_cbar(fig, pc, axes, "D-loops per cell")
    return C.save(fig, Path(outdir) / f"load.{fmt}")


# =======================================================================================
# first_passage -- the ECDFs: plateau = fraction of cells, slope = speed (Fig. S4A)
# =======================================================================================
def fig_first_passage(rows, outdir, fmt, *, dt_s=1.0):
    """`rows` = [(swept param, held param, held value, {level: {event: curve}})], one per row."""
    fig, axes = C.grid(2, len(rows), cbars=1, sharey=True, sharex=True, side=1.55)
    events = (("t_1st_association", C.REACH), ("t_recombination", C.EXTEND))
    for r, (swept, held, held_val, curves) in enumerate(rows):
        levels = sorted(curves)
        for ax, (ev, ttl) in zip(axes[r], events):
            for lv, c in zip(levels, C.ladder(levels)):
                y = curves[lv].get(ev)
                if y is not None:
                    ax.plot(np.arange(y.size) * (dt_s / 3600.0), y, lw=1.1, color=c)
            ax.set_ylim(0, 1.02)
            C.hour_ticks(ax)
            ax.grid(alpha=0.15)
            if r == 0:
                ax.set_title(ttl)
            if r == len(rows) - 1:
                ax.set_xlabel(C.TIME)
        axes[r][0].set_ylabel(f"{C.CELLS}\nat {C.value(held, held_val)}")
        C.shared_cbar(fig, C.ladder_mappable(levels), axes[r], C.label(swept))
    return C.save(fig, Path(outdir) / f"first_passage.{fmt}")


# =======================================================================================
# speed -- t1/2 among the cells that get there, so it reads as a speed (Fig. S4B)
# =======================================================================================
def fig_speed(df, x, y, outdir, fmt, *, min_p=0.10):
    fig, axes = C.sheet(2, cbars=1, sharey=True)
    cols = ["th__t_1st_association", "th__t_recombination"]
    d = df[[x, y] + cols + ["P__t_1st_association", "P__t_recombination"]].apply(
        pd.to_numeric, errors="coerce")
    for tcol, pcol in zip(cols, ("P__t_1st_association", "P__t_recombination")):
        d.loc[d[pcol] < min_p, tcol] = np.nan       # a median over a handful of cells is noise
        d[tcol] = d[tcol] / 60.0

    all_levels = np.sort(d[y].dropna().unique())
    sm = C.cmap_mappable(all_levels)
    for ax, m, ttl in ((axes[0], cols[0], C.REACH), (axes[1], cols[1], "Extension time on LYS2")):
        for lv in C.levels(all_levels, 7):
            s = d[np.isclose(d[y], lv)].groupby(x)[m].median().sort_index()
            s = s.rolling(3, center=True, min_periods=1).median()     # one sim per grid point
            ax.plot(s.index, s.values, "-", lw=1.1, color=sm.to_rgba(lv))
        ax.set_xscale("log")
        ax.set_xlabel(C.label(x))
        ax.set_title(ttl)
        ax.grid(alpha=0.15)
    axes[0].set_ylabel(C.T_HALF)
    C.shared_cbar(fig, sm, axes, C.label(y))
    return C.save(fig, Path(outdir) / f"speed.{fmt}")


# =======================================================================================
# control -- the outcome follows the throughput, not the affinity (Fig. 4B)
# =======================================================================================
def fig_control(df, x, y, outdir, fmt, *, trend=False):
    d = df.assign(affinity=df[x] / df[y])
    fig, axes = C.sheet(2, cbars=2, sharey=True)
    norm = LogNorm(d[y].min(), d[y].max())
    panels = ((axes[0], "probes_per_h", SAMPLES_H, "Throughput"),
              (axes[1], "affinity", f"{C.symbol(x)}/{C.symbol(y)}",
               f"{C.symbol(x)}/{C.symbol(y)} ratio"))
    for ax, key, xlab, ttl in panels:
        sc = ax.scatter(d[key], d["P__t_recombination"], c=d[y], norm=norm, cmap=C.CMAP,
                        s=9, linewidths=0, alpha=0.85, rasterized=True)
        if trend:
            C.trend(ax, d[key], d["P__t_recombination"])
        ax.set_xscale("log")
        ax.set_xlabel(xlab)
        ax.set_ylim(0, 1.0)
        ax.set_title(ttl)
        ax.grid(alpha=0.15)
        C.cbar(fig, sc, ax, C.label(y))
    axes[0].set_ylabel(C.YIELD)
    return C.save(fig, Path(outdir) / f"control.{fmt}")


# =======================================================================================
# tradeoff -- what the throughput costs, and what it does not (Fig. 4F)
# =======================================================================================
def fig_tradeoff(df, x, y, outdir, fmt):
    d = df.dropna(subset=["fidelity", "P__t_recombination", "th__t_recombination"]).copy()
    d = d[d["P__t_recombination"] > 0.05]
    d["t_h"] = d["th__t_recombination"] / 60.0
    fig, axes = C.sheet(2, cbars=2)
    norm = LogNorm(d["probes_per_h"].min(), d["probes_per_h"].max())
    for ax, key, ylab, ttl in ((axes[0], "fidelity", C.FIDELITY, "Fidelity"),
                               (axes[1], "t_h", C.T_EXT.replace(" among", "\namong"), "Speed")):
        sc = ax.scatter(d["P__t_recombination"], d[key], c=d["probes_per_h"], norm=norm,
                        cmap=C.CMAP, s=9, linewidths=0, alpha=0.85)
        ax.set_xlabel(C.EXTEND)
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        ax.grid(alpha=0.15)
        C.cbar(fig, sc, ax, SAMPLES_H)
    return C.save(fig, Path(outdir) / f"tradeoff.{fmt}")


# =======================================================================================
# turnover -- where a sample goes, and what koff1 buys (Fig. 4C, D)
# =======================================================================================
def _log_axis(ax, label):
    """A log y axis that reads within the decade. Labelled ticks as dense as the span allows
    (1-2-3-4-5-6-8 within about a decade, 1-2-5 over two, decades only beyond), unlabelled minors
    at every integer, and the common power of ten pulled into the axis label so the ticks are plain
    numbers ("2", "0.5") instead of one 10^e per decade."""
    tk = plt.matplotlib.ticker
    lo, hi = ax.get_ylim()
    span = np.log10(hi / lo)
    ax.yaxis.set_minor_locator(tk.LogLocator(subs=np.arange(1.0, 10.0), numticks=40))
    ax.yaxis.set_minor_formatter(tk.NullFormatter())
    ax.grid(alpha=0.15, which="major", axis="y")
    if span > 2.5:                                         # several decades: label the decades
        ax.yaxis.set_major_locator(tk.LogLocator(numticks=40))
        ax.yaxis.set_major_formatter(tk.LogFormatterSciNotation())
        ax.set_ylabel(label)
        return
    subs = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0) if span <= 1.3 else (1.0, 2.0, 5.0)
    e = int(np.floor(np.log10(np.sqrt(lo * hi))))         # the decade the data sits in
    ax.yaxis.set_major_locator(tk.LogLocator(subs=subs, numticks=40))
    ax.yaxis.set_major_formatter(tk.FuncFormatter(lambda v, _: f"{v / 10.0 ** e:.3g}"))
    ax.set_ylabel(label if e == 0 else f"{label} ($\\times10^{{{e}}}$)")


def _accepted_span(ax, best, y, label=None):
    # the koff1 interval spanned by the k best-fitting theta: a wash, and dashed edges that
    # still read on top of a filled panel
    if best is None or not len(best):
        return
    lo, hi = float(best[y].min()), float(best[y].max())
    ax.axvspan(lo, hi, color=S.C["accept"], alpha=0.12, lw=0, zorder=0)
    for i, v in enumerate((lo, hi)):
        ax.axvline(v, ls=(0, (4, 2)), lw=1.0, color=S.C["accept"], zorder=6,
                   label=label if i == 0 else None)


def fig_turnover(df, x, y, outdir, fmt, *, best=None, fit_label="fits DLC + DLE"):
    """LEFT, 8-mers contacted per cell split by what ended them, in absolute numbers: released by koff1 or
    cleared when the filament relocates. MIDDLE, what one sample is worth. RIGHT, the product,
    D-loops on LYS2 per cell, which peaks at a koff1 that moves with kon."""
    d = df.dropna(subset=["probes_per_cell", "released"])
    g = d.groupby(y)
    lv = np.array(sorted(g.groups), float)
    tot = g["probes_per_cell"].median().reindex(lv).to_numpy()
    by_koff1 = tot * g["released"].median().reindex(lv).to_numpy()

    fig, (ax0, ax1, ax2) = C.sheet(3, cbars=1)
    ax0.fill_between(lv, 0, by_koff1, color=S.C["dlc"], alpha=0.85, lw=0)
    ax0.fill_between(lv, by_koff1, tot, color=S.C["abc"], alpha=0.85, lw=0)
    ax0.plot(lv, tot, "-", lw=1.1, color="0.15", zorder=4)
    ax0.text(0.05, 0.94, "cleared on\nrelocation $k_\\mathrm{jump1,2}$", transform=ax0.transAxes,
             fontsize=C.FS["text"], va="top", color=S.C["abc"], fontweight="bold")
    ax0.text(0.05, 0.74, f"cleared by {C.symbol(y)}", transform=ax0.transAxes,
             fontsize=C.FS["text"], va="top", color=S.C["dlc"], fontweight="bold")
    ax0.set_ylim(0, None)
    ax0.set_ylabel(SAMPLES_CELL)
    ax0.set_title("Sampling throughput")

    all_kon = np.sort(d[x].dropna().unique())
    sm = C.cmap_mappable(all_kon)
    for lvx in C.levels(all_kon, 6):
        s = d[np.isclose(d[x], lvx)].sort_values(y)
        for ax, col in ((ax1, "matured"), (ax2, "lys2_dloops_per_cell")):
            v = s.set_index(y)[col].rolling(3, center=True, min_periods=1).median()
            ax.plot(v.index, v.values, "-", lw=1.1, color=sm.to_rgba(lvx))

    ax1.set_yscale("log")
    _log_axis(ax1, "Nascent D-loops per sample")
    ax1.set_title("Nascent D-loop per sample")
    ax2.set_ylim(0, None)
    ax2.set_ylabel("Nascent D-loops on LYS2 per cell")
    ax2.set_title("D-loop formation per cell")

    for ax in (ax0, ax1, ax2):
        _accepted_span(ax, best, y, label=fit_label)
        ax.set_xscale("log")
        ax.set_xlim(lv.min(), lv.max())
        ax.set_xlabel(C.label(y))
        ax.grid(alpha=0.15)
    if best is not None and len(best):
        C.legend(ax0, loc="upper left", bbox_to_anchor=(0.02, 0.62))
        C.legend(ax1, loc="lower left")
        C.legend(ax2, loc="upper left")
    C.shared_cbar(fig, sm, [ax1, ax2], C.label(x))
    return C.save(fig, Path(outdir) / f"turnover.{fmt}")


# =======================================================================================
# jointfit -- where on the grid the best fits to the experiments sit (Fig. 4E)
# =======================================================================================
def _mark_best(ax, best, x, y, *, legend=False):
    # the k best-fitting theta, all drawn alike: the spread of chi^2 across them is inside the
    # noise floor, so nothing here should suggest an order
    ax.scatter(best[x], best[y], s=30, marker="o", facecolors="none", edgecolors="#1a1a1a",
               lw=1.0, zorder=5, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
               label=f"{len(best)} best" if legend else None)
    if legend:
        C.legend(ax, loc="lower left", frameon=True, framealpha=0.85, edgecolor="none",
                 facecolor="white", handletextpad=0.2, borderpad=0.25)


def fig_jointfit(df, x, y, pareto, best, observables, outdir, fmt):
    """`pareto` = every scored theta on the sweep's axes, `best` = its k smallest d_joint."""
    name = C.obs_text(observables)
    fig, (ax0, ax1) = C.sheet(2)
    # low is good, so the map is reversed and log: a chi^2 10x and one 30x too large are both
    # simply rejected
    pc = C.heat(ax0, pareto, x, y, "d_joint", cmap="viridis_r", log_c=True, title=f"Fit to {name}")
    C.cbar(fig, pc, ax0, f"Summed $\\chi^2$ ({name})", log_ticks=True)
    _mark_best(ax0, best, x, y, legend=True)

    pc = C.heat(ax1, df, x, y, "P__t_recombination", vmin=0.0, vmax=1.0, title=C.YIELD)
    C.cbar(fig, pc, ax1, C.CELLS)
    _mark_best(ax1, best, x, y)
    ax1.set_ylabel("")
    return C.save(fig, Path(outdir) / f"jointfit_best.{fmt}")
