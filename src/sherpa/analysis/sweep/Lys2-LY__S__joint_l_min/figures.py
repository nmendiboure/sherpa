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

FID, YLD, LEAK, TH = S.C["4c2h"], S.C["dlc"], S.C["dle"], "#6f6f6f"
PAGE_W = S.TEXT_WIDTH
PANEL = 1.9


def _xlab(p):
    return "$S$" if p == "reject_stringency_S" else S.param_axis_label(p)


def _logticks(axis):
    axis.set_major_locator(mticker.LogLocator(subs=(1, 2, 3, 5)))
    axis.set_minor_locator(mticker.NullLocator())
    axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))


def _fit(fig):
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


def _marg(df, p, m):
    g = df.dropna(subset=[m]).groupby(p)[m].mean()
    return g.index.values.astype(float), g.values


# =======================================================================================
# the map -- fidelity, yield and leak over the two post-D-loop knobs
# =======================================================================================
def fig_map(df, outdir, fmt):
    fig, axes = _sheet(3, cbars=1, sharey=True)
    panels = [("fidelity_recomb", "fidelity"),
              ("yield_recomb", "yield on LYS2"),
              ("leak_recomb", "leak")]
    pc = None
    for ax, (m, t) in zip(axes, panels):
        pc = _heat(ax, df, "reject_stringency_S", "joint_l_min", m,
                   log_x=False, log_y=True, title=t)
    for ax in axes[1:]:
        ax.set_ylabel("")
    cb = fig.colorbar(pc, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label("fraction of cells", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("Discrimination after D-loop formation", fontsize=10)
    return _save(fig, Path(outdir) / f"discrimination_map.{fmt}")


# =======================================================================================
# the two knobs side by side -- divergence rejection is free, the size gate is costly
# =======================================================================================
def fig_two_knobs(df, outdir, fmt):
    fig, axes = _sheet(2, sharey=True)
    for ax, p, log, ttl in ((axes[0], "reject_stringency_S", False, "divergence rejection"),
                            (axes[1], "joint_l_min", True, "size gate")):
        x, fid = _marg(df, p, "fidelity_recomb")
        _, yld = _marg(df, p, "yield_recomb")
        ax.plot(x, fid, "-o", ms=3.2, color=FID, label="fidelity")
        ax.plot(x, yld, "-s", ms=3.2, color=YLD, label="yield on LYS2")
        if log:
            ax.set_xscale("log")
            _logticks(ax.xaxis)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel(_xlab(p))
        ax.set_title(ttl, fontsize=9)
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("fraction of cells")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Free vs costly discrimination", fontsize=10)
    return _save(fig, Path(outdir) / f"two_knobs.{fmt}")


# =======================================================================================
# what the cell is HOLDING, not what it ends up doing -- the size gate slows extension on
# every joint, so the nascent D-loop it fails to extend stays on LYS2 and the population
# curve rises. This is the observable the DLC assay measures, WT curve included.
# =======================================================================================
SMOOTH_HALF_MIN = 5.0     # the per-second curve of 4000 cells is read through a +/-5 min mean


def _ladder(levels, colour=YLD):
    return [tuple(float(np.clip(v, 0.0, 1.0)) for v in rgb)
            for rgb in S.series_colours(colour, len(levels))]


def fig_nascent_dlc(curves, dt, outdir, fmt, exp=None):
    """The DLC curve on LYS2, one per level of the size gate (averaged over S, which the joints
    on a homologous donor never see -- a LYS2 joint carries no mismatch for the divergence gate
    to reject). Raising joint_l_min raises the peak and pushes it later: the joints the gate
    holds back are still there to be captured."""
    S.apply_style()
    fig, ax = plt.subplots(figsize=(PANEL + 0.95, PANEL + 0.75), layout="constrained")
    ax.set_box_aspect(1)

    lv = sorted(curves)
    k = int(SMOOTH_HALF_MIN * 60.0 / float(dt))
    for c, v in zip(_ladder(lv), lv):
        y = np.asarray(curves[v], float)
        ker = np.ones(2 * k + 1)
        ax.plot(np.arange(y.size) * float(dt) / 3600.0,
                np.convolve(y, ker, "same") / np.convolve(np.ones_like(y), ker, "same"),
                color=c, lw=1.2, label=f"{v:g}")
    if exp is not None and len(exp):
        ax.errorbar(exp["time_hour"], exp["mean"], yerr=exp["sd"], fmt="o", ms=3, lw=0.9,
                    capsize=1.8, color=S.C["exp"], zorder=5, label="_wt")
        # named on the curve itself: a second legend box would have to sit on a curve
        top = exp.loc[pd.to_numeric(exp["mean"], errors="coerce").idxmax()]
        ax.annotate("WT (measured)", xy=(top["time_hour"], top["mean"]),
                    xytext=(6.0, 0.6 * ax.get_ylim()[1]), fontsize=6.8, color=S.C["exp"],
                    ha="center", arrowprops=dict(arrowstyle="-", lw=0.6, color=S.C["exp"]))
    ax.set_xlabel("time  (h)")
    ax.set_ylabel("DLC on LYS2  (fraction of cells)")
    ax.set_title("Nascent D-loops held on LYS2", fontsize=9.5)
    ax.legend(fontsize=6.8, title=S.param_label("joint_l_min") + "  (nt)", title_fontsize=6.8,
              loc="upper left", ncol=2, columnspacing=0.8)
    ax.grid(alpha=0.15)
    return _save(fig, Path(outdir) / f"nascent_dlc.{fmt}")
