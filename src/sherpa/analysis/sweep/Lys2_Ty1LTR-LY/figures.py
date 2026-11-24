from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sherpa.analysis.figures import style as S
from sherpa.analysis.sweep import common as C

# Colour is categorical inside a panel: LYS2 green vs the dispersed LTR copies crimson (the
# substrate colours of Fig. 6A), or fidelity green vs yield blue.
ALLELIC, ECTOPIC = C.C_ALLELIC, C.C_ECTOPIC
BASE = "#4d4d4d"

# Each gate keeps one hue across the figures, distinct from the fidelity/yield pair.
KNOB_COLOUR = {"dloop_min_size": S.C["abc"], "joint_l_min": "#0072B2", "reject_stringency_S": S.C["4c4h"]}
KNOB_STAGE = {"dloop_min_size": "D-loop formation size gate",
              "joint_l_min": "D-loop extension size gate",
              "reject_stringency_S": "Divergence rejection"}
KNOB_LOG = {"dloop_min_size": True, "joint_l_min": True, "reject_stringency_S": False}
PANEL = 1.95


def marginal(df, p, m):
    g = df.dropna(subset=[m]).groupby(p)[m].mean()
    return g.index.values.astype(float), g.values


def _legend_above(ax, **kw):
    return C.legend(ax, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, columnspacing=1.0,
                    handlelength=1.2, borderaxespad=0.0, **kw)


# =======================================================================================
# bias -- at the baseline, the repeats take over D-loop formation (Fig. 6B)
# =======================================================================================
def fig_bias(dl, row, outdir, fmt, *, size_xmax=500):
    fig, (axA, axB) = C.sheet(2, side=PANEL)
    sizes, is_hom = dl["sizes"], dl["is_hom"]

    # --- size spectrum: the repeats make short D-loops, LYS2 long ones ---------------------
    bins = np.arange(0, size_xmax + 1, 10)
    tr = axA.get_xaxis_transform()
    for mask, col, lab, yfrac in ((is_hom, ALLELIC, "LYS2", 0.66),
                                  (~is_hom, ECTOPIC, "Dispersed LTRs", 0.86)):
        m = sizes[mask]
        axA.hist(m, bins=bins, density=True, histtype="stepfilled", color=col, alpha=0.35, lw=0)
        axA.hist(m, bins=bins, density=True, histtype="step", color=col, lw=1.4,
                 label=f"{lab} (n = {mask.sum():,})")
        mu = float(m.mean())
        axA.axvline(mu, color=col, ls="--", lw=1.0)
        axA.text(mu + 10, yfrac, f"$\\mu$ = {mu:.0f} bp", color=col, transform=tr,
                 fontsize=C.FS["text"], va="center")
    axA.set_xlim(0, size_xmax)
    axA.set_xlabel("D-loop size (bp)")
    axA.set_ylabel("density")
    axA.set_title("D-loop size spectrum", pad=16)
    _legend_above(axA)

    # --- outcome funnel: reached / D-loop / extended, off-target against LYS2 -------------
    stages = [("reached", row["P_assoc"], row["P_assoc_any"]),
              ("D-loop", row["yield_dloop"], row["yield_dloop_any"]),
              ("extended", row["yield_recomb"], row["leak_recomb"])]
    x = np.arange(len(stages))
    w = 0.38
    allelic = [s[1] for s in stages]
    ectopic = [s[2] for s in stages]
    axB.bar(x - w / 2, ectopic, w, color=ECTOPIC, label="Dispersed LTRs")
    axB.bar(x + w / 2, allelic, w, color=ALLELIC, label="LYS2")
    for xi, v, col in list(zip(x - w / 2, ectopic, [ECTOPIC] * 3)) + list(zip(x + w / 2, allelic, [ALLELIC] * 3)):
        axB.text(xi, v + 0.02, f"{v * 100:.0f}%", ha="center", va="bottom", fontsize=C.FS["text"], color=col)
    axB.set_xticks(x)
    axB.set_xticklabels([s[0] for s in stages])
    axB.set_ylim(0, 1.08)
    axB.set_ylabel(C.CELLS)
    axB.set_title("Outcome funnel", pad=16)
    _legend_above(axB)
    return C.save(fig, Path(outdir) / f"bias.{fmt}")


# =======================================================================================
# knobs -- the three gates, each on its own dose-response (Fig. 6C)
# =======================================================================================
def fig_knobs(batches, outdir, fmt, ref=None):
    keys = list(batches)
    t_end = float(np.nanmedian(np.concatenate([batches[p][0]["t_end_h"].to_numpy() for p in keys])))
    fid_leg = "among cells extending a D-loop,\nfraction on LYS2"
    ext_leg = f"D-loop extension on LYS2\nat {t_end:g} h (fraction of cells)"
    fig, axes = C.sheet(len(keys), side=PANEL, sharey=True)
    for ax, p in zip(axes, keys):
        df = batches[p][0]
        xf, fid = marginal(df, p, "fidelity_recomb")
        xy, yld = marginal(df, p, "yield_recomb")
        ax.plot(xf, fid, "-o", ms=3.0, color=C.C_FID, label=fid_leg)
        ax.plot(xy, yld, "-s", ms=3.0, color=C.C_YLD, label=ext_leg)
        if KNOB_LOG.get(p):
            ax.set_xscale("log")
            C.log_ticks(ax.xaxis)
        base = _base_val(p, ref)
        if np.isfinite(base):
            ax.axvline(float(np.clip(base, xf.min(), xf.max())), color=BASE, ls=":", lw=1.0, zorder=0)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel(C.label(p))
        ax.set_title(KNOB_STAGE[p])
        ax.grid(alpha=0.15)
    axes[0].set_ylabel(C.FRACTION)
    C.legend(axes[0], loc="upper left")
    return C.save(fig, Path(outdir) / f"knobs.{fmt}")


def _base_val(p, ref=None):
    from loader import BASELINE
    return {**BASELINE, **(ref or {})}.get(p, np.nan)


# =======================================================================================
# tradeoff -- the fidelity-fraction frontier, and the step each gate acts at (Fig. 6D)
# =======================================================================================
def fig_tradeoff(batches, base_row, outdir, fmt):
    fig, (axA, axB) = C.sheet(2, side=PANEL)

    for p in batches:
        df = batches[p][0].dropna(subset=["fidelity_recomb", "yield_recomb"]).sort_values("fidelity_recomb")
        axA.plot(df["fidelity_recomb"], df["yield_recomb"], "-o", ms=2.8, lw=1.3,
                 color=KNOB_COLOUR[p], label=C.symbol(p))
    axA.plot(base_row["fidelity_recomb"], base_row["yield_recomb"], marker="*", ms=11,
             color=BASE, mec="white", mew=0.6, ls="", zorder=6, label="baseline")
    axA.set_xlim(0, 1.02)
    axA.set_ylim(0, None)
    axA.set_xlabel("Extension fidelity (on LYS2)")
    axA.set_ylabel("Extension fraction (fraction of cells)")
    axA.set_title("D-loop extension with LYS2\nfidelity–fraction frontier")
    C.legend(axA, loc="upper left")
    axA.grid(alpha=0.15)

    # only the formation gate lifts the share of D-loops made on LYS2
    for p in batches:
        x, fd = marginal(batches[p][0], p, "fidelity_dloop")
        pos = (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else x * 0
        axB.plot(pos, fd, "-o", ms=2.8, lw=1.3, color=KNOB_COLOUR[p], label=C.symbol(p))
    axB.set_ylim(0, 1.03)
    axB.set_xlabel("position in tested range\n(normalized for each parameter)")
    axB.set_ylabel("fraction of D-loops formed on LYS2")
    axB.set_title("D-loop formation fidelity (on LYS2)")
    C.legend(axB, loc="upper left")
    axB.grid(alpha=0.15)
    return C.save(fig, Path(outdir) / f"tradeoff.{fmt}")


# =======================================================================================
# assays -- the DLC and DLE curves on LYS2 per level of one knob, WT overlaid
# =======================================================================================
SMOOTH_HALF_MIN = 5.0     # a per-2 s curve of 6000 cells, read through a +/-5 min mean
N_LEVELS = 5


def smooth(y, dt):
    k = int(SMOOTH_HALF_MIN * 60.0 / float(dt))
    ker = np.ones(2 * k + 1)
    return np.convolve(y, ker, "same") / np.convolve(np.ones_like(y), ker, "same")


def _wt(ax, exp):
    if exp is None or not len(exp):
        return None
    return ax.errorbar(exp["time_hour"], exp["mean"], yerr=exp["sd"], fmt="o", ms=3, lw=0.9,
                       capsize=1.8, color=S.C["exp"], zorder=5, label="WT")


# One sequential map per channel, light to dark AND drifting in hue, so neighbouring levels stay
# apart: DLC in the blue family, DLE in the orange one. The light end is cut off (unreadable on white).
LEVEL_CMAP = {0: "YlGnBu", 1: "YlOrBr"}
CMAP_SPAN = (0.35, 1.0)


def level_colours(n, channel):
    cmap = plt.get_cmap(LEVEL_CMAP[channel])
    return [cmap(x) for x in np.linspace(*CMAP_SPAN, n)] if n > 1 else [cmap(CMAP_SPAN[1])]


def _row_major(handles, labels, ncol):
    """Matplotlib fills a legend column by column; reorder so it READS row by row (left to right,
    then down). Column j holds items j, j + ncol, ...: exactly the column sizes matplotlib gives."""
    order = [r * ncol + j for j in range(ncol) for r in range(-(-len(handles) // ncol))
             if r * ncol + j < len(handles)]
    return [handles[k] for k in order], [labels[k] for k in order]


def fig_assays(p, by_level, dt, outdir, fmt, *, exp_dlc=None, exp_dle=None, n=N_LEVELS):
    """DLC (left) and DLE (right) on LYS2, one curve per level of knob `p`, light to dark."""
    lv = C.levels(list(by_level), n)
    fig, (axL, axE) = C.sheet(2, side=PANEL)
    for ax, i, ttl, ylab, exp in ((axL, 0, "DLC on LYS2", C.DLC_Y, exp_dlc),
                                  (axE, 1, "DLE on LYS2", C.DLE_Y, exp_dle)):
        for c, v in zip(level_colours(len(lv), i), lv):
            y = np.asarray(by_level[v][i], float)
            t = np.arange(y.size) * float(dt) / 3600.0
            ax.plot(t, smooth(y, dt) if i == 0 else y, color=c, lw=1.2, label=f"{v:g}")
        _wt(ax, exp)            # WT joins the level legend above the panel, not a key inside it
        h, l = ax.get_legend_handles_labels()
        ncol = 3 if len(h) <= 6 else 4
        h, l = _row_major(h, l, ncol)
        C.legend(ax, handles=h, labels=l, title=C.label(p), loc="lower left",
                 bbox_to_anchor=(0.0, 1.0), ncol=ncol, columnspacing=0.8, handlelength=1.2,
                 borderaxespad=0.0)
        C.hour_ticks(ax)
        ax.set_ylim(0, None)
        ax.set_xlabel(C.TIME)
        ax.set_ylabel(ylab)
        ax.set_title(ttl, pad=14 + 10 * -(-len(h) // ncol))
        ax.grid(alpha=0.15)
    return C.save(fig, Path(outdir) / f"assays__{p}.{fmt}")


# =======================================================================================
# fit -- the chi^2 of each level to the WT, one panel per knob
# =======================================================================================
def fig_fit(scores, outdir, fmt, *, acc=None, ref=None):
    """`scores` = {knob: DataFrame(level, d_dlc, d_dle)}; `acc` = {"dlc": chi2_n,95%, ...}."""
    chans = [(m, col, lab) for m, col, lab in (("d_dlc", S.C["dlc"], "DLC"), ("d_dle", S.C["dle"], "DLE"))
             if any(np.isfinite(df[m]).any() for df in scores.values())]
    keys = list(scores)
    fig, axes = C.sheet(len(keys), side=PANEL, sharey=True)
    for ax, p in zip(axes, keys):
        df = scores[p].sort_values(p)
        for m, col, lab in chans:
            ax.plot(df[p], df[m], "-o", ms=3.0, color=col, label=f"{lab} to WT")
            a = (acc or {}).get(m[2:])
            if a is not None:
                ax.axhline(a, color=col, ls="--", lw=0.9, alpha=0.7, zorder=0)
        if KNOB_LOG.get(p):
            ax.set_xscale("log")
            C.log_ticks(ax.xaxis)
        base = _base_val(p, ref)
        x = df[p].to_numpy(float)
        if np.isfinite(base):
            ax.axvline(float(np.clip(base, x.min(), x.max())), color=BASE, ls=":", lw=1.0, zorder=0)
        ax.set_yscale("log")
        C.log_ticks(ax.yaxis)
        ax.set_xlabel(C.label(p))
        ax.set_title(KNOB_STAGE[p])
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("$\\chi^2$ to WT")
    h, l = axes[0].get_legend_handles_labels()
    if acc:
        from matplotlib.lines import Line2D
        h.append(Line2D([], [], color="0.4", ls="--", lw=0.9))
        l.append("acceptance (95%)")
    C.legend(axes[0], handles=h, labels=l, loc="lower left")
    return C.save(fig, Path(outdir) / f"fit.{fmt}")
