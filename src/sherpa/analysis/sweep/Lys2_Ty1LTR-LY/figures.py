from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from sherpa.analysis.figures import style as S

# Within a panel, colour is categorical: the correct donor vs the repeats, or fidelity vs yield.
HOM = S.C["dlc"]      # LYS2, the correct ectopic donor              -- blue
HET = S.C["dle"]      # the Ty/LTR repeat family                     -- vermillion
FID = S.C["4c2h"]     # fidelity (share on LYS2)                     -- green
YLD = S.C["dlc"]      # yield (P(recomb on LYS2) per cell)           -- blue
BASE = "#4d4d4d"      # the baseline operating point / reference line

# Each discrimination knob keeps ONE hue wherever it appears across the figures, distinct from the
# green/blue that mean fidelity/yield inside a panel.
KNOB_COLOUR = {
    "dloop_min_size":       S.C["abc"],    # amber   -- nucleation size gate
    "joint_l_min":          "#0072B2",     # blue    -- post-D-loop size gate
    "reject_stringency_S":  S.C["4c4h"],   # pink    -- divergence rejection
}
# Where each knob acts, and the one-line mechanism a panel title carries.
KNOB_STAGE = {
    "dloop_min_size":       "D-loop formation size gate",
    "joint_l_min":          "D-loop extension size gate",
    "reject_stringency_S":  "divergence rejection",
}
# dloop_min_size and joint_l_min are geometric grids (read on log x); S is a linear 1.0-3.0 ramp.
KNOB_LOG = {"dloop_min_size": True, "joint_l_min": True, "reject_stringency_S": False}

PAGE_W = S.TEXT_WIDTH
PANEL = 1.95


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


def _sheet(n, *, side=PANEL, sharey=False):
    S.apply_style()
    w = min(PAGE_W, n * (side + 0.30) + 0.55)
    fig, axes = plt.subplots(1, n, figsize=(w, side + 1.05), layout="constrained",
                             squeeze=False, sharey=sharey)
    for ax in axes[0]:
        ax.set_box_aspect(1)
    return fig, list(axes[0])


def _marg(df, p, m):
    g = df.dropna(subset=[m]).groupby(p)[m].mean()
    return g.index.values.astype(float), g.values


# =======================================================================================
# bias -- the problem: with the Ty1LTR insertion, repeats hijack the repair
# =======================================================================================
def fig_bias(dl, row, outdir, fmt, *, size_xmax=500):
    """Baseline (all knobs at the common operating point). LEFT: the D-loop size spectrum, LYS2 vs
    the repeats -- the repeats nucleate SHORT D-loops (their shared tracts are short), LYS2 long
    ones, which is the physical signal every size gate exploits. RIGHT: the outcome funnel -- of all
    cells nearly every one recombines, but only a sliver does so on LYS2; the gap is the leak to
    repeats, and it is already this wide at the reference stringency."""
    fig, (axA, axB) = _sheet(2)
    sizes, is_hom = dl["sizes"], dl["is_hom"]

    # --- A: size spectrum -----------------------------------------------------------------
    bins = np.arange(0, size_xmax + 1, 10)
    tr = axA.get_xaxis_transform()          # x in data units, y in axes fraction
    for mask, col, lab, yfrac in ((is_hom, HOM, "LYS2", 0.44), (~is_hom, HET, "Repeated", 0.66)):
        m = sizes[mask]
        axA.hist(m, bins=bins, density=True, histtype="stepfilled", color=col, alpha=0.40, lw=0)
        axA.hist(m, bins=bins, density=True, histtype="step", color=col, lw=1.6,
                 label=f"{lab} (n = {mask.sum():,})")
        mu = float(m.mean())
        axA.axvline(mu, color=col, ls="--", lw=1.2)
        axA.text(mu + 12, yfrac, f"$\\mu$ = {mu:.0f} bp", color=col, transform=tr,
                 fontsize=8, fontweight="bold", va="center")
    axA.set_xlim(0, size_xmax)
    axA.set_xlabel("D-loop size  (bp)")
    axA.set_ylabel("density")
    axA.set_title("D-loop size spectrum", fontsize=9)
    axA.legend(fontsize=7.5, loc="upper right")

    # --- B: outcome funnel ----------------------------------------------------------------
    stages = [
        ("reached", row["P_assoc"], row["P_assoc_any"]),  # ectopic reach ~ any (≈all cells hit a repeat)
        ("D-loop", row["yield_dloop"], row["yield_dloop_any"]),  # ectopic D-loop ~ any
        ("recombined", row["yield_recomb"], row["leak_recomb"]),  # ectopic commit = the leak (exclusive)
    ]
    x = np.arange(len(stages))
    w = 0.38
    lys2 = [s[1] for s in stages]
    ecto = [s[2] for s in stages]
    axB.bar(x - w / 2, lys2, w, color=HOM, label="allelic donor (LYS2)")
    axB.bar(x + w / 2, ecto, w, color=HET, alpha=0.85, label="ectopic donors")
    for xi, v in zip(x - w / 2, lys2):
        axB.text(xi, v + 0.02, f"{v * 100:.0f}%", ha="center", va="bottom", fontsize=8, color=HOM)
    for xi, v in zip(x + w / 2, ecto):
        axB.text(xi, v + 0.02, f"{v * 100:.0f}%", ha="center", va="bottom", fontsize=8, color=HET)
    axB.set_xticks(x)
    axB.set_xticklabels([s[0] for s in stages])
    axB.set_ylim(0, 1.08)
    axB.set_ylabel("fraction of cells")
    axB.set_title("Outcome funnel", fontsize=9)
    axB.legend(fontsize=7.5, loc="upper right")

    fig.suptitle("Ty1LTR repeats hijack the repair", fontsize=9)
    return _save(fig, Path(outdir) / f"bias.{fmt}")


# =======================================================================================
# knobs -- three routes to discrimination, each on its own dose-response
# =======================================================================================
def fig_knobs(batches, outdir, fmt, ref=None):
    """One panel per knob: recombination fidelity (green) and correct-donor yield (blue) against the
    swept value, the other two knobs held at their reference (dotted line -- `ref` overrides the
    built-in baseline per knob). The three shapes are the whole story -- L_min drives fidelity to 1
    but its yield peaks then COLLAPSES (it eventually excludes the true donor too); L_1/2 lifts
    fidelity AND holds yield on a plateau; S is free but its fidelity SATURATES below 1, because the
    repeats are real homology and divergence cannot reject what barely diverges."""
    keys = list(batches)
    fig, axes = _sheet(len(keys), sharey=True)
    for ax, p in zip(axes, keys):
        df = batches[p][0]
        xf, fid = _marg(df, p, "fidelity_recomb")
        xy, yld = _marg(df, p, "yield_recomb")
        ax.plot(xf, fid, "-o", ms=3.0, color=FID, label="fidelity")
        ax.plot(xy, yld, "-s", ms=3.0, color=YLD, label="yield on LYS2")
        if KNOB_LOG.get(p):
            ax.set_xscale("log")
            _logticks(ax.xaxis)
        base = _base_val(p, ref)
        if np.isfinite(base):
            ax.axvline(float(np.clip(base, xf.min(), xf.max())), color=BASE, ls=":",
                       lw=1.0, zorder=0)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel(S.param_axis_label(p))
        ax.set_title(KNOB_STAGE[p], fontsize=9)
        ax.grid(alpha=0.15)
    axes[0].set_ylabel("fraction of cells")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Three routes to discrimination", fontsize=10)
    return _save(fig, Path(outdir) / f"knobs.{fmt}")


def _base_val(p, ref=None):
    from loader import BASELINE
    return {**BASELINE, **(ref or {})}.get(p, np.nan)


# =======================================================================================
# tradeoff -- the fidelity/yield frontier, and where each knob acts
# =======================================================================================
def fig_tradeoff(batches, base_row, outdir, fmt):
    """LEFT: every knob drawn as a parametric curve in the fidelity-yield plane. The frontier ranks
    the knobs at what a repair actually wants (high fidelity WITHOUT losing correct yield): L_1/2
    dominates, L_min buys perfect fidelity only by throwing yield away, S never reaches the right
    edge. The baseline operating point is the common start of all three. RIGHT: WHERE each knob
    acts -- nucleation fidelity (share of D-loops on LYS2) against position in the swept range. Only
    L_min lifts it, because only L_min gates nucleation; L_1/2 and S leave nucleation untouched and
    do all their work at commitment."""
    fig, (axA, axB) = _sheet(2)

    # --- A: fidelity-yield frontier -------------------------------------------------------
    for p in batches:
        df = batches[p][0].dropna(subset=["fidelity_recomb", "yield_recomb"]).copy()
        df = df.sort_values("fidelity_recomb")
        axA.plot(df["fidelity_recomb"], df["yield_recomb"], "-o", ms=2.8, lw=1.3,
                 color=KNOB_COLOUR[p], label=S.param_label(p))
    axA.plot(base_row["fidelity_recomb"], base_row["yield_recomb"], marker="*", ms=11,
             color=BASE, mec="white", mew=0.6, ls="", zorder=6, label="baseline")
    axA.set_xlim(0, 1.02)
    axA.set_ylim(0, None)
    axA.set_xlabel("fidelity (fraction of cells)")
    axA.set_ylabel("yield (fraction of cells)")
    axA.set_title("Recombination with Lys2 fidelity–yield frontier", fontsize=9)
    axA.legend(fontsize=7, loc="upper left")
    axA.grid(alpha=0.15)

    # --- B: where each knob acts ----------------------------------------------------------
    for p in batches:
        x, fd = _marg(batches[p][0], p, "fidelity_dloop")
        pos = (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else x * 0
        axB.plot(pos, fd, "-o", ms=2.8, lw=1.3, color=KNOB_COLOUR[p], label=S.param_label(p))
    axB.set_ylim(0, 1.03)
    axB.set_xlabel("position in tested range")
    axB.set_ylabel("fraction of cells")
    axB.set_title("D-loops formation on LYS2", fontsize=9)
    axB.legend(fontsize=7, loc="upper left")
    axB.grid(alpha=0.15)

    fig.suptitle("Cost and stage of discrimination", fontsize=10)
    return _save(fig, Path(outdir) / f"tradeoff.{fmt}")
