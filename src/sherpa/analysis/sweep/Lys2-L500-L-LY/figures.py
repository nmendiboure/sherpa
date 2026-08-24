from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from sherpa.analysis.figures import style as S

# The length colour code is categorical and set by the loader (LY green, L crimson, L500 orange);
# figures only lay it out in the manuscript's typography. Colour = homology length, always.
GRID = 0.15
PAGE_W = S.TEXT_WIDTH
PANEL = 1.75


def _lab(label, d):
    kb = d.get("seq_len", 0) / 1000.0
    return f"{label} ({kb:.1f} kb)" if kb else label


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# =======================================================================================
# dlc -- the experimental readout, kept on its own sheet (separate from the bar summaries)
# =======================================================================================
def fig_dlc(data, outdir, fmt, *, n_hours, donor):
    """Overlaid DLC time courses: the crosslinked proportion of D-loops on the donor over time, one
    curve per homology length. Longer homology builds and holds a larger crosslinked pool. Drawn
    longest-last so the green LY sits on top; the legend still reads LY, L, L500."""
    S.apply_style()
    fig, ax = plt.subplots(figsize=(PAGE_W, 2.7), layout="constrained")
    ymax = max(np.nanmax(d["dlc"]) for _, _, d in data) * 1.08
    for label, col, d in reversed(data):
        t = np.linspace(0.0, n_hours, d["n_tp"])
        ax.plot(t, d["dlc"], color=col, lw=1.4, label=_lab(label, d))
    handles = {lab.split()[0]: h for h, lab in zip(*ax.get_legend_handles_labels())}
    ax.legend([handles[label] for label, _, _ in data],
              [_lab(label, d) for label, _, d in data],
              frameon=False, fontsize=8, loc="upper right", handlelength=1.3)
    ax.set_xlim(0, n_hours)
    ax.set_ylim(0, ymax)
    ax.set_xticks(np.arange(0, int(n_hours) + 1))
    ax.grid(alpha=GRID)
    ax.set_xlabel("time  (h)")
    ax.set_ylabel(f"crosslinked D-loops on {donor.title()}\n(proportion)")
    ax.set_title("DLC — crosslinked D-loops on the donor", fontsize=10)
    return _save(fig, Path(outdir) / f"dlc.{fmt}")


# =======================================================================================
# summary -- the per-cell / per-D-loop bar summaries (persistence dropped), on their own sheet
# =======================================================================================
def fig_summary(data, outdir, fmt, *, n_hours, donor):
    """Four bars, one panel each: how many D-loops the length buys, how often it recombines, how fast
    the first D-loop appears, and how big the D-loops are. A censored median (fewer than half the
    cells ever reach the event) is drawn open and hatched at the >n_hours horizon."""
    S.apply_style()
    labels = [lab for lab, _, _ in data]
    colours = [c for _, c, _ in data]
    x = np.arange(len(data))
    d_ttl = donor.title()
    panels = [
        (f"D-loops on {d_ttl}\nper cell", [d["n_per_cell"] for _, _, d in data], None),
        ("recombination\nefficiency  (%)", [d["recomb_pct"] for _, _, d in data], None),
        (f"median time to 1st\nD-loop on {d_ttl}  (h)",
         [d["median_first_h"] for _, _, d in data], [d["median_censored"] for _, _, d in data]),
        (f"mean D-loop size\non {d_ttl}  (bp)", [d["size_bp"] for _, _, d in data], None),
    ]
    w = min(PAGE_W, len(panels) * 1.55 + 0.4)
    fig, axes = plt.subplots(1, len(panels), figsize=(w, 2.35), layout="constrained")
    for ax, (title, vals, censored) in zip(axes, panels):
        censored = censored or [False] * len(vals)
        ymax = max(max(vals) * 1.18, (n_hours * 1.16 if "median" in title else 0))
        bars = ax.bar(x, vals, width=0.64, color=colours, zorder=3)
        for bar, cens, col, val in zip(bars, censored, colours, vals):
            if cens:
                bar.set(facecolor="white", edgecolor=col, linewidth=1.2, hatch="////")
                ax.text(bar.get_x() + bar.get_width() / 2, val, f">{int(n_hours)} h",
                        ha="center", va="bottom", fontsize=7.5, color=col)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=GRID)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, fontsize=8.5, linespacing=1.15)
    fig.suptitle("Homology length sets D-loop yield, kinetics and size", fontsize=10)
    return _save(fig, Path(outdir) / f"summary.{fmt}")


# =======================================================================================
# size_spectrum -- the full D-loop size distribution, not just its mean
# =======================================================================================
def fig_size_spectrum(data, outdir, fmt, *, donor, size_xmax=600):
    """The per-D-loop size distribution on the donor, one filled curve per length. Longer homology
    shifts the whole distribution to larger D-loops (a mean bar hides that it is the tail that
    grows). Mean lines mark where each sits."""
    S.apply_style()
    fig, ax = plt.subplots(figsize=(0.62 * PAGE_W, 2.6), layout="constrained")
    bins = np.arange(0, size_xmax + 1, 15)
    for label, col, d in reversed(data):
        s = d["sizes"]
        s = s[s <= size_xmax]
        ax.hist(s, bins=bins, density=True, histtype="stepfilled", color=col, alpha=0.22, lw=0)
        ax.hist(s, bins=bins, density=True, histtype="step", color=col, lw=1.6)
        ax.axvline(float(d["sizes"].mean()), color=col, ls="--", lw=1.1)
    # legend in LY, L, L500 order (proxies, since hist has no single handle)
    handles = [plt.Line2D([], [], color=c, lw=1.8, label=_lab(lab, d)) for lab, c, d in data]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper right")
    ax.set_xlim(0, size_xmax)
    ax.set_xlabel(f"D-loop size on {donor.title()}  (bp)")
    ax.set_ylabel("density")
    ax.set_title("D-loop size distribution", fontsize=10)
    return _save(fig, Path(outdir) / f"size_spectrum.{fmt}")


# =======================================================================================
# kinetics -- the ECDFs themselves: plateau = yield, slope = speed
# =======================================================================================
def fig_kinetics(data, outdir, fmt, *, n_hours, donor):
    """First D-loop and recombination on the donor as cumulative fractions of cells over time. The
    PLATEAU is the yield (share of cells that ever get there), the SLOPE the speed. Longer homology
    lifts both plateaus and reaches them sooner; the 0.5 line reads off the median times."""
    S.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(min(PAGE_W, 2 * PANEL + 1.4), PANEL + 1.0),
                             layout="constrained", sharey=True)
    for ax in axes:
        ax.set_box_aspect(1)
    events = (("dloop_curve", f"first D-loop on {donor.title()}"),
              ("recomb_curve", f"recombination on {donor.title()}"))
    for ax, (key, ttl) in zip(axes, events):
        for label, col, d in reversed(data):
            c = d[key]
            t = np.arange(c.size) * (n_hours / c.size)
            ax.plot(t, c, color=col, lw=1.5, label=_lab(label, d))
        ax.axhline(0.5, color="0.6", ls=":", lw=0.9, zorder=0)
        ax.set_xlim(0, n_hours)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(np.arange(0, int(n_hours) + 1, 2))
        ax.grid(alpha=GRID)
        ax.set_xlabel("time  (h)")
        ax.set_title(ttl, fontsize=9)
    axes[0].set_ylabel("fraction of cells")
    handles = [plt.Line2D([], [], color=c, lw=1.8, label=_lab(lab, d)) for lab, c, d in data]
    axes[0].legend(handles=handles, frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("D-loop and recombination kinetics on the donor", fontsize=10)
    return _save(fig, Path(outdir) / f"kinetics.{fmt}")
