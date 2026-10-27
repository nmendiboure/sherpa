from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sherpa.classic.analysis.sweep import common as C

X, Y = "mm_gap_rad51", "dloop_min_size"
C_REF = "#e41a1c"      # the baseline used for the analysis, marked on the maps


def _heat(ax, df, metric, title):
    return C.heat(ax, df, X, Y, metric, log_x=False, log_y=True, vmin=0.0, vmax=1.0, title=title)


# =======================================================================================
# discrimination_map -- fidelity and fraction of cells at D-loop formation over the grid (Fig. 5B)
# =======================================================================================
def fig_map(df, outdir, fmt, ref=None):
    fig, axes = C.sheet(2, cbars=1, sharey=True)
    pc = _heat(axes[0], df, "fidelity_dloop", "D-loop formation fidelity (on LYS2)")
    _heat(axes[1], df, "yield_dloop", "Cell doing at least\none D-loop on LYS2")
    for ax in axes:
        C.log_ticks(ax.yaxis)
        if ref:
            ax.plot(ref[X], ref[Y], marker="D", ms=3.5, color=C_REF, ls="", zorder=6)
    axes[1].set_ylabel("")
    C.shared_cbar(fig, pc, axes, C.CELLS)
    return C.save(fig, Path(outdir) / f"discrimination_map.{fmt}")


# =======================================================================================
# discrimination_tradeoff -- stringency buys fidelity but taxes the donor (Fig. 5C)
# =======================================================================================
def sweet_spot(L, fid, yld, min_fid=0.85, frac=0.9):
    good = L[(fid >= min_fid) & (yld >= frac * np.nanmax(yld))]
    return (float(good.min()), float(good.max())) if good.size else None


def slice_at(df, ref_gap):
    d = df[np.isclose(df[X], ref_gap)].sort_values(Y)
    return (d[Y].to_numpy(float), d["fidelity_dloop"].to_numpy(float),
            d["yield_dloop"].to_numpy(float), d["th_dloop"].to_numpy(float) / 60.0)


def fig_tradeoff(df, outdir, fmt, ref_gap=4.0):
    L, fid, yld, th = slice_at(df, ref_gap)
    C.apply()
    fig, (a, b) = plt.subplots(2, 1, figsize=(C.PANEL + 1.15, C.PANEL + 1.35), sharex=True,
                               gridspec_kw={"height_ratios": [1.55, 1]}, layout="constrained")
    a.plot(L, fid, "-o", ms=3.5, color=C.C_FID, label=C.FID_LEG)
    a.plot(L, yld, "-s", ms=3.5, color=C.C_YLD, label=C.DLOOP_LEG)
    a.set_ylim(0, 1.03)
    a.set_ylabel(C.FRACTION)
    a.set_title(f"Cost of {C.symbol(Y)} stringency")
    C.legend(a, loc="center left")

    band = sweet_spot(L, fid, yld)
    if band:
        for ax in (a, b):
            ax.axvspan(*band, color="0.9", zorder=0)
        a.text(np.sqrt(band[0] * band[1]), 0.05, "sweet spot", ha="center", fontsize=C.FS["text"],
               color="0.4")

    b.plot(L, th, "-^", ms=3.5, color="0.45")
    b.set_ylabel("$t_{1/2}$ (h)")
    b.set_xlabel(C.label(Y))
    b.set_xscale("log")
    C.log_ticks(b.xaxis)
    for ax in (a, b):
        ax.grid(alpha=0.15)
    C.stamp(b, C.value(X, ref_gap), "lower right")
    return C.save(fig, Path(outdir) / f"discrimination_tradeoff.{fmt}")
