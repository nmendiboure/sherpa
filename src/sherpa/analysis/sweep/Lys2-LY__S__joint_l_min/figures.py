from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sherpa.analysis.figures import style as S
from sherpa.analysis.sweep import common as C

X, Y = "reject_stringency_S", "joint_l_min"
KNOB_TITLE = {X: "Divergence rejection", Y: "Size gate"}
KNOB_LOG = {X: False, Y: True}


def _xlab(p):
    return "$S$" if p == X else C.label(p)


def marginal(df, p, m):
    g = df.dropna(subset=[m]).groupby(p)[m].mean()
    return g.index.values.astype(float), g.values


# =======================================================================================
# discrimination_map -- fidelity, fraction and leak at D-loop extension over the grid (Fig. 5E)
# =======================================================================================
def fig_map(df, outdir, fmt):
    fig, axes = C.sheet(3, cbars=1, sharey=True)
    panels = [("fidelity_recomb", "D-loop extension\nfidelity (on LYS2)"),
              ("yield_recomb", "D-loop extension\nfraction on LYS2"),
              ("leak_recomb", "D-loop extension\nat off-target sites")]
    for ax, (m, ttl) in zip(axes, panels):
        pc = C.heat(ax, df, X, Y, m, log_x=False, log_y=True, vmin=0.0, vmax=1.0, title=ttl)
        C.log_ticks(ax.yaxis)
        ax.set_xlabel(_xlab(X))
    for ax in axes[1:]:
        ax.set_ylabel("")
    C.shared_cbar(fig, pc, axes, C.CELLS)
    return C.save(fig, Path(outdir) / f"discrimination_map.{fmt}")


# =======================================================================================
# two_knobs -- divergence rejection is free, the size gate is costly (Fig. 5G)
# =======================================================================================
def fig_two_knobs(df, outdir, fmt):
    fig, axes = C.sheet(2, sharey=True)
    for ax, p in zip(axes, (X, Y)):
        x, fid = marginal(df, p, "fidelity_recomb")
        _, yld = marginal(df, p, "yield_recomb")
        ax.plot(x, fid, "-o", ms=3.2, color=C.C_FID, label=C.FID_LEG)
        ax.plot(x, yld, "-s", ms=3.2, color=C.C_YLD, label=C.EXT_LEG)
        if KNOB_LOG[p]:
            ax.set_xscale("log")
            C.log_ticks(ax.xaxis)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel(_xlab(p))
        ax.set_title(KNOB_TITLE[p])
        ax.grid(alpha=0.15)
    axes[0].set_ylabel(C.CELLS)
    C.legend(axes[0], loc="lower right")
    return C.save(fig, Path(outdir) / f"two_knobs.{fmt}")


# =======================================================================================
# nascent_dlc -- the DLC curve on LYS2 per level of the size gate, WT overlaid (Fig. 5F)
# =======================================================================================
SMOOTH_HALF_MIN = 5.0     # the per-second curve of 4000 cells is read through a +/-5 min mean


def smooth(y, dt):
    k = int(SMOOTH_HALF_MIN * 60.0 / float(dt))
    ker = np.ones(2 * k + 1)
    return np.convolve(y, ker, "same") / np.convolve(np.ones_like(y), ker, "same")


def fig_nascent_dlc(curves, dt, outdir, fmt, exp=None):
    """`curves` = {joint_l_min: DLC curve averaged over S}; `exp` = WT DLC (time_hour/mean/sd)."""
    C.apply()
    fig, ax = plt.subplots(figsize=(C.PANEL + 0.95, C.PANEL + 0.9), layout="constrained")
    ax.set_box_aspect(1)
    lv = sorted(curves)
    for c, v in zip(C.ladder(lv), lv):
        y = np.asarray(curves[v], float)
        ax.plot(np.arange(y.size) * float(dt) / 3600.0, smooth(y, dt), color=c, lw=1.2, label=f"{v:g}")
    if exp is not None and len(exp):
        ax.errorbar(exp["time_hour"], exp["mean"], yerr=exp["sd"], fmt="o", ms=3, lw=0.9,
                    capsize=1.8, color=S.C["exp"], zorder=5, label="WT")
    # WT joins the level legend (a key inside the panel reads as a data point), read row by row
    h, l = C.row_major(*ax.get_legend_handles_labels(), 3)
    C.legend(ax, handles=h, labels=l, title=C.label(Y), loc="upper left", ncol=3,
             columnspacing=0.8, bbox_to_anchor=(0.0, 1.0))
    ax.set_xlabel(C.TIME)
    ax.set_ylabel(C.DLC_Y)
    ax.set_title("DLC on LYS2")
    ax.grid(alpha=0.15)
    return C.save(fig, Path(outdir) / f"nascent_dlc.{fmt}")


def dlc_peaks(curves, dt):
    """{level: (peak value, peak time in h)} of the smoothed curves the figure draws."""
    out = {}
    for v, y in curves.items():
        s = smooth(np.asarray(y, float), dt)
        i = int(np.nanargmax(s))
        out[float(v)] = (float(s[i]), float(i * float(dt) / 3600.0))
    return out
