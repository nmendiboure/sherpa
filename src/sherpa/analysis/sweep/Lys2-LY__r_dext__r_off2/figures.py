from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from sherpa.analysis.figures import style as S
from sherpa.analysis.sweep import common as C

import loader as LD

# kdext extends a nascent D-loop (D-loop extension, terminal), koff2 reverses it.
RATIO = "$k_\\mathrm{dext}/k_\\mathrm{off2}$"
Y_EXT = "Extension fraction on LYS2"
TURNOVER = "D-loops formed before extension"


def _ladder_curves(ax, df, x, hue, metric, *, n_hue=7, smooth=3):
    """One median curve of `metric` against x per level of `hue`; returns the mappable."""
    all_h = np.sort(df[hue].dropna().unique())
    sm = C.cmap_mappable(all_h)
    for lv in LD.levels(all_h, n_hue):
        v = df[np.isclose(df[hue], lv)].sort_values(x).set_index(x)[metric]
        if smooth:
            v = v.rolling(smooth, center=True, min_periods=1).median()
        ax.plot(v.index, v.values, "-", lw=1.2, color=sm.to_rgba(lv))
    ax.set_xscale("log")
    ax.set_xlabel(C.label(x))
    ax.grid(alpha=0.15)
    return sm


def _binned(ax, d, metric, colour, label, how="mean", n=16):
    s = d.dropna(subset=[metric, "ratio"]).sort_values("ratio")
    g = s.groupby(pd.qcut(np.log10(s["ratio"]), n, duplicates="drop"), observed=True)
    m = g.agg(x=("ratio", "median"), y=(metric, how))
    ax.plot(m["x"], m["y"], "-", lw=1.6, color=colour, label=label)


def _mark_best(ax, best, x, y, *, legend=False):
    # the k best-fitting theta, all drawn alike: their chi^2 spread is inside the noise floor
    if best is None or not len(best):
        return
    ax.scatter(best[x], best[y], s=26, marker="o", facecolors="none", edgecolors="#1a1a1a",
               lw=1.0, zorder=6, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
               label=f"{len(best)} best fits" if legend else None)
    if legend:
        C.legend(ax, loc="lower left", frameon=True, framealpha=0.85, edgecolor="none",
                 facecolor="white", handletextpad=0.2, borderpad=0.25)


# =======================================================================================
# overview -- extension fraction, speed and turnover over the plane, best fits on each (Fig. S5A)
# =======================================================================================
def fig_overview(df, x, y, outdir, fmt, *, best=None):
    d = df.copy()
    d["speed_h"] = pd.to_numeric(d["th__t_recombination"], errors="coerce") / 60.0
    d.loc[d["p_rec"] < 0.05, "speed_h"] = np.nan          # a t1/2 over a handful of cells is noise

    fig, axes = C.sheet(3, cbars=3)
    pc = C.heat(axes[0], df, x, y, "p_rec", vmin=0.0, vmax=1.0, title="D-loop extension fraction")
    C.cbar(fig, pc, axes[0], Y_EXT)
    pc = C.heat(axes[1], d, x, y, "speed_h", cmap="magma", title="D-loop extension speed")
    C.cbar(fig, pc, axes[1], C.T_EXT_SHORT)
    pc = C.heat(axes[2], df, x, y, "turnover_mean", log_c=True, title="Nascent D-loop turnover")
    C.cbar(fig, pc, axes[2], "mean D-loops before extension", log_ticks=True)
    for i, ax in enumerate(axes):
        _mark_best(ax, best, x, y, legend=(i == 0))
    for ax in axes[1:]:
        ax.set_ylabel("")
    return C.save(fig, Path(outdir) / f"overview.{fmt}")


# =======================================================================================
# control -- extension fraction and turnover collapse onto the ratio kdext/koff2 (Fig. S5B)
# =======================================================================================
def fig_control(df, x, y, outdir, fmt, *, trend=False):
    d = df.assign(ratio=C.ratio(df[x], df[y]))
    fig, axes = C.sheet(2, cbars=2)
    norm = LogNorm(d[y].min(), d[y].max())
    for ax, key, ylab, ttl, logy in ((axes[0], "p_rec", "D-loop extension fraction",
                                      "D-loop extension fraction", False),
                                     (axes[1], "turnover_mean", TURNOVER, "Nascent D-loop turnover", True)):
        sc = ax.scatter(d["ratio"], d[key], c=d[y], norm=norm, cmap=C.CMAP, s=8,
                        linewidths=0, alpha=0.8, rasterized=True)
        if trend:
            C.trend(ax, d["ratio"], d[key])
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 1.0)
        ax.set_xlabel(RATIO)
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        ax.grid(alpha=0.15)
        C.cbar(fig, sc, ax, C.label(y))
    return C.save(fig, Path(outdir) / f"control.{fmt}")


# =======================================================================================
# turnover -- D-loops formed and reversed before one is extended
# =======================================================================================
def fig_turnover(df, x, y, outdir, fmt, *, best=None):
    d = df.assign(ratio=C.ratio(df[x], df[y]))
    fig, axes = C.sheet(3, cbars=3)
    pc = C.heat(axes[0], df, x, y, "turnover_mean", log_c=True, title="D-loops formed")
    C.cbar(fig, pc, axes[0], "mean before extension", log_ticks=True)
    pc = C.heat(axes[1], df, x, y, "dissoc_mean", log_c=True, title="D-loops reversed")
    C.cbar(fig, pc, axes[1], f"mean {C.symbol(y)} before extension", log_ticks=True)
    _mark_best(axes[0], best, x, y, legend=True)
    _mark_best(axes[1], best, x, y)
    axes[1].set_ylabel("")

    ax2 = axes[2]
    _binned(ax2, d, "turnover_mean", S.C["dlc"], "formed")
    _binned(ax2, d, "dissoc_mean", S.C["dle"], "reversed")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(RATIO)
    ax2.set_ylabel("mean count before extension")
    ax2.set_title("Turnover vs ratio")
    ax2.grid(alpha=0.15)
    C.legend(ax2, loc="upper right")
    return C.save(fig, Path(outdir) / f"turnover.{fmt}")


# =======================================================================================
# speed -- how long the D-loop extension step takes
# =======================================================================================
def fig_speed(df, x, y, outdir, fmt, *, best=None):
    d = df.copy()
    for c in ("th__t_recombination", "th__t_1st_dloop", "lag_commit"):
        d[c] = pd.to_numeric(d[c], errors="coerce") / 60.0
    d.loc[d["P__t_recombination"] < 0.05, ["th__t_recombination", "lag_commit"]] = np.nan

    fig, axes = C.sheet(3, cbars=3)
    pc = C.heat(axes[0], d, x, y, "th__t_recombination", cmap="magma",
                title="Time to D-loop extension")
    C.cbar(fig, pc, axes[0], "$t_{1/2}$ (h)")
    pc = C.heat(axes[1], d, x, y, "lag_commit", cmap="magma", title="Extra wait to extension")
    C.cbar(fig, pc, axes[1], "$t_{1/2}$ extension $-$ first D-loop (h)")
    _mark_best(axes[0], best, x, y, legend=True)
    _mark_best(axes[1], best, x, y)
    axes[1].set_ylabel("")

    sm = _ladder_curves(axes[2], d, x, y, "th__t_recombination")
    axes[2].set_ylabel(C.T_EXT_SHORT)
    axes[2].set_title(f"Speed vs {C.symbol(x)}")
    C.cbar(fig, sm, axes[2], C.label(y))
    return C.save(fig, Path(outdir) / f"speed.{fmt}")


# =======================================================================================
# ontarget_offtarget -- off-target D-loops form, churn, and are never extended
# =======================================================================================
def fig_ontarget_offtarget(df, x, y, outdir, fmt, *, best=None):
    d = df.assign(ratio=C.ratio(df[x], df[y]))
    fig, axes = C.sheet(3, cbars=2)
    pc = C.heat(axes[0], df, x, y, "ontarget_before_mean", log_c=True, title="D-loops on LYS2")
    C.cbar(fig, pc, axes[0], "mean before extension", log_ticks=True)
    # the off-target load barely moves over the grid: a linear scale says "flat", which is the point
    pc = C.heat(axes[1], df, x, y, "offtarget_churn_mean", cmap="magma", title="Off-target D-loops churned")
    C.cbar(fig, pc, axes[1], "mean, reversed only")
    _mark_best(axes[0], best, x, y, legend=True)
    _mark_best(axes[1], best, x, y)
    axes[1].set_ylabel("")

    ax2 = axes[2]
    _binned(ax2, d, "ontarget_before_med", C.C_ONTARGET, "LYS2", how="median")
    _binned(ax2, d, "offtarget_churn_med", C.C_OFFTARGET, "off-target", how="median")
    ax2.set_xscale("log")
    ax2.set_xlabel(RATIO)
    ax2.set_ylabel("median D-loops before extension")
    ax2.set_title("On-target vs off-target load")
    ax2.grid(alpha=0.15)
    C.legend(ax2, loc="upper right")
    return C.save(fig, Path(outdir) / f"ontarget_offtarget.{fmt}")


# =======================================================================================
# jointfit -- where on the plane the best fits to the experiments sit
# =======================================================================================
def fig_jointfit(df, x, y, pareto, best, observables, outdir, fmt):
    name = C.obs_text(observables)
    fig, (ax0, ax1) = C.sheet(2)
    pc = C.heat(ax0, pareto, x, y, "d_joint", cmap="viridis_r", log_c=True, title=f"Fit to {name}")
    C.cbar(fig, pc, ax0, f"Summed $\\chi^2$ ({name})", log_ticks=True)
    _mark_best(ax0, best, x, y, legend=True)
    pc = C.heat(ax1, df, x, y, "p_rec", vmin=0.0, vmax=1.0, title=C.YIELD)
    C.cbar(fig, pc, ax1, C.CELLS)
    _mark_best(ax1, best, x, y)
    ax1.set_ylabel("")
    return C.save(fig, Path(outdir) / f"jointfit_best.{fmt}")
