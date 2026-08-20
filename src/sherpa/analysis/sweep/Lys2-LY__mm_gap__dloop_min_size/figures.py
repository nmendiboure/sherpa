from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import Normalize

from sherpa.analysis.figures import style as S

# fidelity green, yield blue, leak vermillion, time grey -- Okabe-Ito, all colourblind-safe
FID, YLD, LEAK, TH = S.C["4c2h"], S.C["dlc"], S.C["dle"], "#6f6f6f"
PAGE_W = S.TEXT_WIDTH
PANEL = 1.9


def _xlab(p):
    return "$S$" if p == "reject_stringency_S" else S.param_axis_label(p)


def _logticks(axis):
    # a size gate spans ~one decade, where the default log locator labels a single tick
    axis.set_major_locator(mticker.LogLocator(subs=(1, 2, 3, 5)))
    axis.set_minor_locator(mticker.NullLocator())
    axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))


def _fit(fig):
    # constrained_layout centres squared panels and leaves a band under the suptitle; take it out
    sq = [ax for ax in fig.axes if ax.get_box_aspect() is not None]
    if not sq or fig._suptitle is None:
        return
    inv = fig.dpi_scale_trans.inverted()
    for _ in range(4):
        fig.canvas.draw()
        top = max(ax.get_tightbbox().transformed(inv).y1 for ax in sq)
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


def _sheet(n, *, cbars=0, side=PANEL, sharey=False):
    S.apply_style()
    w = min(PAGE_W, n * (side + 0.28) + 0.5 + cbars * 0.62)
    fig, axes = plt.subplots(1, n, figsize=(w, side + 1.05), layout="constrained",
                             squeeze=False, sharey=sharey)
    for ax in axes[0]:
        ax.set_box_aspect(1)
    return fig, list(axes[0])


def _edges(c, log):
    c = np.asarray(c, float)
    if c.size == 1:
        w = c[0] * 0.5 if log else 0.5
        return np.array([c[0] - w, c[0] + w])
    t = np.log10(c) if log else c
    m = 0.5 * (t[:-1] + t[1:])
    e = np.concatenate([[t[0] - (m[0] - t[0])], m, [t[-1] + (t[-1] - m[-1])]])
    return 10 ** e if log else e


def _heat(ax, df, x, y, metric, *, log_x, log_y, vmin=0.0, vmax=1.0, title=""):
    g = df[[x, y, metric]].apply(pd.to_numeric, errors="coerce").dropna(subset=[x, y])
    piv = g.pivot_table(index=y, columns=x, values=metric, aggfunc="median")
    piv = piv.sort_index().sort_index(axis=1)
    xs, ys, Z = piv.columns.values.astype(float), piv.index.values.astype(float), piv.values
    cm = plt.get_cmap("viridis").copy()
    cm.set_bad("0.92")
    pc = ax.pcolormesh(_edges(xs, log_x), _edges(ys, log_y), np.ma.masked_invalid(Z),
                       cmap=cm, norm=Normalize(vmin, vmax), shading="flat")
    if log_x:
        ax.set_xscale("log")
        _logticks(ax.xaxis)
    if log_y:
        ax.set_yscale("log")
        _logticks(ax.yaxis)
    ax.set_xlabel(_xlab(x))
    ax.set_ylabel(_xlab(y))
    ax.set_title(title, fontsize=9)
    return pc


# =======================================================================================
# the map -- the two knobs over the whole grid
# =======================================================================================
def fig_map(df, outdir, fmt):
    fig, axes = _sheet(2, cbars=1, sharey=True)
    pc = _heat(axes[0], df, "mm_gap_rad51", "dloop_min_size", "fidelity_dloop",
               log_x=False, log_y=True, title="fidelity")
    _heat(axes[1], df, "mm_gap_rad51", "dloop_min_size", "yield_dloop",
          log_x=False, log_y=True, title="yield on LYS2")
    axes[1].set_ylabel("")
    cb = fig.colorbar(pc, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label("fraction of cells", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("Discrimination at the synaptic complex", fontsize=10)
    return _save(fig, Path(outdir) / f"discrimination_map.{fmt}")


# =======================================================================================
# the master-knob tradeoff -- stringency buys fidelity but taxes the true donor
# =======================================================================================
def _sweet(L, fid, yld):
    good = L[(fid >= 0.85) & (yld >= 0.9 * np.nanmax(yld))]
    return (float(good.min()), float(good.max())) if good.size else None


def fig_tradeoff(df, outdir, fmt, ref_gap=4.0):
    d = df[np.isclose(df["mm_gap_rad51"], ref_gap)].sort_values("dloop_min_size")
    L = d["dloop_min_size"].to_numpy(float)
    fid, yld = d["fidelity_dloop"].to_numpy(float), d["yield_dloop"].to_numpy(float)
    th = d["th_dloop"].to_numpy(float) / 60.0

    S.apply_style()
    fig, (a, b) = plt.subplots(2, 1, figsize=(PANEL + 1.15, PANEL + 1.35), sharex=True,
                               gridspec_kw={"height_ratios": [1.55, 1]}, layout="constrained")
    a.plot(L, fid, "-o", ms=3.5, color=FID, label="fidelity")
    a.plot(L, yld, "-s", ms=3.5, color=YLD, label="yield on LYS2")
    a.set_ylim(0, 1.03)
    a.set_ylabel("fraction of cells")
    a.legend(fontsize=7.5, loc="center left")

    band = _sweet(L, fid, yld)
    if band:
        for ax in (a, b):
            ax.axvspan(*band, color="0.9", zorder=0)
        a.text(np.sqrt(band[0] * band[1]), 0.05, "sweet spot", ha="center", fontsize=7,
               color="0.4")

    b.plot(L, th, "-^", ms=3.5, color=TH)
    b.set_ylabel("$t_{1/2}$  (h)")
    b.set_xlabel(_xlab("dloop_min_size"))
    b.set_xscale("log")
    _logticks(b.xaxis)
    for ax in (a, b):
        ax.grid(alpha=0.15)
    fig.suptitle("Cost of stringency", fontsize=10)
    return _save(fig, Path(outdir) / f"discrimination_tradeoff.{fmt}")
