from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from sherpa.analysis.figures import style as S
from sherpa.analysis.sweep import common as C

# colour = homology length, set by the loader (LY green, L crimson, L500 orange)
GRID = 0.15
PANEL = 1.9
DLC_Y = "Proportion of D-loop (%)"


def _lab(label, d):
    kb = d.get("seq_len", 0) / 1000.0
    return f"{label} ({kb:.1f} kb)" if kb else label


def _handles(data):
    return [plt.Line2D([], [], color=c, lw=1.8, label=_lab(lab, d)) for lab, c, d in data]


# =======================================================================================
# dlc -- the synthetic DLC, and the measured one when given (Fig. 7B)
# =======================================================================================
def fig_dlc(data, outdir, fmt, *, n_hours, exp=None):
    """`exp` = {label: table(time_hour, mean, sd)} of the in vivo DLC, one per substrate."""
    exp = exp or {}
    fig, axes = C.sheet(2 if exp else 1, cbars=0, side=PANEL)
    ax = axes[0]
    for label, col, d in reversed(data):
        ax.plot(np.linspace(0.0, n_hours, d["n_tp"]), d["dlc"], color=col, lw=1.3, label=_lab(label, d))
    ax.set_ylim(0, max(np.nanmax(d["dlc"]) for _, _, d in data) * 1.08)
    ax.set_title("DLC – $in\\ silico$")
    C.legend(ax, handles=_handles(data), loc="upper right")
    if exp:
        bx = axes[1]
        for label, col, d in reversed(data):
            e = exp.get(label)
            if e is not None:
                bx.errorbar(e["time_hour"], e["mean"], yerr=e["sd"], fmt="-o", ms=3, lw=1.1,
                            capsize=1.8, color=col, label=_lab(label, d))
        bx.set_ylim(0, None)
        bx.set_title("DLC – $in\\ vivo$")
        C.legend(bx, handles=_handles([t for t in data if t[0] in exp]), loc="upper right")
    for ax in axes:
        C.hour_ticks(ax, n_hours)
        ax.grid(alpha=GRID)
        ax.set_xlabel(C.TIME)
    axes[0].set_ylabel(DLC_Y)
    return C.save(fig, Path(outdir) / f"dlc.{fmt}")


# =======================================================================================
# summary -- per-cell and per-D-loop bars, one panel each (Fig. 7C)
# =======================================================================================
def fig_summary(data, outdir, fmt, *, n_hours):
    C.apply()
    labels = [lab for lab, _, _ in data]
    colours = [c for _, c, _ in data]
    x = np.arange(len(data))
    panels = [
        ("D-loops on LYS2\n(per cell)", [d["n_per_cell"] for _, _, d in data], None),
        ("Recombination\nefficiency (%)", [d["recomb_pct"] for _, _, d in data], None),
        ("Median time to 1st\nD-loop on LYS2 (h)", [d["median_first_h"] for _, _, d in data],
         [d["median_censored"] for _, _, d in data]),
        ("Average D-loop size\non LYS2 (bp)", [d["size_bp"] for _, _, d in data], None),
    ]
    w = min(C.PAGE_W, len(panels) * 1.55 + 0.4)
    fig, axes = plt.subplots(1, len(panels), figsize=(w, 2.35), layout="constrained")
    for ax, (title, vals, censored) in zip(axes, panels):
        censored = censored or [False] * len(vals)
        ymax = max(max(vals) * 1.18, (n_hours * 1.16 if "time" in title else 0))
        bars = ax.bar(x, vals, width=0.64, color=colours, zorder=3)
        for bar, cens, col, val in zip(bars, censored, colours, vals):
            if cens:      # fewer than half the cells reach the event within the window
                bar.set(facecolor="white", edgecolor=col, linewidth=1.2, hatch="////")
                ax.text(bar.get_x() + bar.get_width() / 2, val, f">{int(n_hours)} h",
                        ha="center", va="bottom", fontsize=C.FS["text"], color=col)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=GRID)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, linespacing=1.15)
    return C.save(fig, Path(outdir) / f"summary.{fmt}")


# =======================================================================================
# size_spectrum -- the full D-loop size distribution, not just its mean
# =======================================================================================
def fig_size_spectrum(data, outdir, fmt, *, size_xmax=600):
    C.apply()
    fig, ax = plt.subplots(figsize=(0.62 * C.PAGE_W, 2.6), layout="constrained")
    bins = np.arange(0, size_xmax + 1, 15)
    for label, col, d in reversed(data):
        s = d["sizes"]
        s = s[s <= size_xmax]
        ax.hist(s, bins=bins, density=True, histtype="stepfilled", color=col, alpha=0.22, lw=0)
        ax.hist(s, bins=bins, density=True, histtype="step", color=col, lw=1.6)
        ax.axvline(float(d["sizes"].mean()), color=col, ls="--", lw=1.1)
    C.legend(ax, handles=_handles(data), loc="upper right")
    ax.set_xlim(0, size_xmax)
    ax.set_xlabel("D-loop size on LYS2 (bp)")
    ax.set_ylabel("density")
    ax.set_title("D-loop size spectrum on LYS2")
    return C.save(fig, Path(outdir) / f"size_spectrum.{fmt}")


# =======================================================================================
# kinetics -- the ECDFs: plateau = yield, slope = speed (Fig. 7D)
# =======================================================================================
def fig_kinetics(data, outdir, fmt, *, n_hours):
    fig, axes = C.sheet(2, cbars=0, side=PANEL, sharey=True)
    events = (("dloop_curve", "First D-loop on LYS2"), ("recomb_curve", "Recombination on LYS2"))
    for ax, (key, ttl) in zip(axes, events):
        for label, col, d in reversed(data):
            c = d[key]
            ax.plot(np.arange(c.size) * (n_hours / c.size), c, color=col, lw=1.5)
        ax.axhline(0.5, color="0.6", ls=":", lw=0.9, zorder=0)
        C.hour_ticks(ax, n_hours)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=GRID)
        ax.set_xlabel(C.TIME)
        ax.set_title(ttl)
    axes[0].set_ylabel(C.CELLS)
    C.legend(axes[0], handles=_handles(data), loc="upper left")
    return C.save(fig, Path(outdir) / f"kinetics.{fmt}")
