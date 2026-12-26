"""The figures of the fit: simulated curves and 4C profiles against the measured ones."""

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.legend_handler import HandlerTuple

from sherpa.analysis.figures.behaviour import order_params
from sherpa.analysis.figures.style import (
    TEXT_WIDTH,
    C,
    channel_colour,
    new_figure,
    new_sheet,
    param_label,
    save,
    set_label,
    tidy,
)


CURVE_LABELS = {"dlc": "Proportion of D-loop", "dle": "Extended D-loops"}


def exp_x(exp):
    """(times of the measured points, label of the axis, time at which the simulated curve ends): a
    curve measured until 6 h is compared to the first 6 h of a simulation of 8 h."""
    fraction = exp["time_frac"].to_numpy(float)
    if "time_hour" not in exp:
        return fraction, "time (fraction of the simulation)", 1.0
    hours = exp["time_hour"].to_numpy(float)
    return hours, "time (h)", float(np.median(hours[fraction > 0] / fraction[fraction > 0]))


def few_decimals(axis) -> None:
    """Factor a small scale out: 1.5 ×10⁻² instead of 0.015 on every tick."""
    formatter = mticker.ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-2, 3))
    axis.set_major_formatter(formatter)
    axis.get_offset_text().set_fontsize(8)


# ---------------------------------------------------------------------
# fit/ -- the model against the data
# ---------------------------------------------------------------------

def _curves(D, out: Path, channel: str) -> list[Path]:
    """The best simulated curves (thin) under the measured one."""
    fits = D["fits"].get((channel, channel))
    if not fits:
        return []
    exp = D["scorer"].curves[channel]
    col = C[channel]
    xe, xlab, xmax = exp_x(exp)
    sims = [f["curve"] for f in fits]
    fig, ax, _ = new_figure(3.20, 2.50)
    for c in sims:
        ax.plot(np.linspace(0, xmax, c.size), c, color=col, alpha=0.22, lw=0.8, zorder=2)
    ax.plot([], [], color=col, lw=1.6, alpha=0.6, label=f"{len(sims)} best fits")
    m, sd = exp["mean"].to_numpy(float), np.nan_to_num(exp["sd"].to_numpy(float))   # no sd: no bar
    ax.errorbar(xe, m, yerr=sd, color=C["exp"], lw=1.8, marker="o", ms=4.2, capsize=2.5,
                elinewidth=1.2, zorder=5, label="WT")
    ax.set_xlabel(xlab, fontsize=9)
    ax.set_ylabel(CURVE_LABELS[channel], fontsize=9)
    ax.set_xlim(0, xmax * 1.03)
    top = max((m + sd).max(), *(c.max() for c in sims))
    ax.set_ylim(min(0.0, (m - sd).min()), top * 1.10)
    if top < 0.1:
        few_decimals(ax.yaxis)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.set_title(set_label(channel), fontsize=9.5, color=col)
    ax.legend(loc="upper left", fontsize=8, handlelength=1.2, handletextpad=0.4,
              borderaxespad=0.15)
    tidy(ax, grid_axis="y")
    return [save(fig, out / f"{channel}_best_fits.pdf")]


def dlc_best_fits(D, out) -> list[Path]:
    return _curves(D, out, "dlc")


def dle_best_fits(D, out) -> list[Path]:
    return _curves(D, out, "dle")


# ---------------------------------------------------------------------
# One sheet per (observable drawn, observable that ranks the simulations)
# ---------------------------------------------------------------------
def _sheet_title(drawn: str, picker: str, n: int) -> str:
    noun = "profiles" if drawn.startswith("4c") else "curves"
    if drawn == picker:
        return f"the {n} best {set_label(drawn)} fits"
    return f"{set_label(drawn)} {noun} of the {n} best {set_label(picker)} fits"


def _panel_title(f, drawn: str, picker: str, intra: str = "") -> str:
    """Its rank and its uid, as in the table of scores; when another observable ranks the simulations,
    its rank for both."""
    detail = f"$\\chi^2$={f['score']:.2f}{intra}"
    if picker == drawn:
        return f"#{f['rank']}  {f['uid'][:8]}\n{detail}"
    return (f"{set_label(picker)} #{f['picked_rank']}  {f['uid'][:8]}\n"
            f"{set_label(drawn)} #{f['rank']}  {detail}")


def _sheet_axes(n: int):
    ncols = min(4, n)
    fig, axes = new_sheet(ncols, -(-n // ncols))
    return fig, axes, ncols


def _label_sheet(axes, n: int, ncols: int, *, xlab: str, ylab: str) -> None:
    """Label the last panel drawn of each column: the last row may be incomplete."""
    for a in axes[n:]:
        a.axis("off")
    for j in range(ncols):
        drawn = [i for i in range(n) if i % ncols == j]
        if drawn:
            axes[drawn[-1]].set_xlabel(xlab, fontsize=8)
            axes[drawn[-1]].tick_params(labelbottom=True)
    for i in range(0, n, ncols):
        axes[i].set_ylabel(ylab, fontsize=8)


def _curves_grid(fits, scorer, *, channel: str, picker: str, out: Path) -> list[Path]:
    """One panel per simulation; the DLC before smoothing is underlaid."""
    exp, col = scorer.curves[channel], C[channel]
    xe, xlab, xmax = exp_x(exp)
    m, sd = exp["mean"].to_numpy(float), np.nan_to_num(exp["sd"].to_numpy(float))   # no sd: no bar
    n = len(fits)
    fig, axes, ncols = _sheet_axes(n)
    for a, f in zip(axes, fits):
        if "raw" in f:
            a.plot(np.linspace(0, xmax, f["raw"].size), f["raw"], color=col, lw=0.7, alpha=0.30, zorder=2)
        a.plot(np.linspace(0, xmax, f["curve"].size), f["curve"], color=col, lw=1.2, zorder=3)
        a.errorbar(xe, m, yerr=sd, color=C["exp"], lw=1.0, marker="o", ms=2.4, capsize=1.8,
                   elinewidth=0.8, zorder=4)
        a.set_title(_panel_title(f, channel, picker), fontsize=7)
        a.tick_params(labelsize=7)
        tidy(a, grid_axis="y")
    _label_sheet(axes, n, ncols, xlab=xlab, ylab=CURVE_LABELS[channel])
    fig.suptitle(_sheet_title(channel, picker, n), fontsize=9)
    return [save(fig, out / _grid_name(channel, picker))]


def _fourc_grid(fits, scorer, *, channel: str, picker: str, out: Path) -> list[Path]:
    """One panel per simulation: the share of the contacts on each chromosome, measured (black) and
    simulated. The chromosome of the break is shaded."""
    measured, col, chroms = scorer.profiles[channel], C[channel], scorer.grid.chroms
    x, dsb = np.arange(len(chroms)), chroms.index(scorer.grid.dsb_chrom)
    n = len(fits)
    fig, axes, ncols = _sheet_axes(n)
    for a, f in zip(axes, fits):
        a.bar(x - 0.20, measured.shares, width=0.40, color=C["exp"], zorder=2)
        a.bar(x + 0.20, f["shares"], width=0.40, color=col, zorder=2)
        a.axvspan(dsb - 0.5, dsb + 0.5, color="#F0C070", alpha=0.20, zorder=0)
        a.set_title(_panel_title(f, channel, picker, f"  intra={f['intra']:.2f}"), fontsize=7)
        a.set_xticks(x)
        a.set_xticklabels(chroms, fontsize=5.5)
        a.tick_params(axis="y", labelsize=7)
        tidy(a, grid_axis="y")
    _label_sheet(axes, n, ncols, xlab="chromosome", ylab="share of contacts")
    fig.suptitle(f"{_sheet_title(channel, picker, n)}   (WT intra {measured.intra:.2f})",
                 fontsize=9)
    return [save(fig, out / _grid_name(channel, picker))]


def _grid_name(drawn: str, picker: str) -> str:
    """dlc_best_fits_grid, or dlc_of_4c2h_best_fits_grid: the DLC of the best fits of the 4C at 2 h."""
    return f"{drawn}{'' if drawn == picker else f'_of_{picker}'}_best_fits_grid.pdf"


def best_fits_grids(D, out) -> list[Path]:
    """The best fits of each observable, drawn on every observable."""
    made = []
    for (drawn, picker), fits in sorted(D["fits"].items()):
        if fits:
            draw = _curves_grid if drawn in D["scorer"].curves else _fourc_grid
            made += draw(fits, D["scorer"], channel=drawn, picker=picker, out=out)
    return made


# ---------------------------------------------------------------------
# 4C: one point per chromosome
# ---------------------------------------------------------------------
def _fourc_agreement(fits: dict, scorer, path: Path, *, title: str, name_sims: bool) -> list[Path]:
    """`fits`: {4c2h, 4c4h: the simulation drawn}"""
    if not fits:
        return []
    dsb = scorer.grid.chroms.index(scorer.grid.dsb_chrom)
    other = [i for i in range(len(scorer.grid.chroms)) if i != dsb]
    values = np.concatenate([x for o, f in fits.items() for x in (scorer.profiles[o].shares, f["shares"])])
    lim = (0.6 * values[values > 0].min(), 1.6 * values.max())
    fig, ax, _ = new_figure(3.40, 3.20)
    ax.plot(lim, lim, "-", color="0.55", lw=1.0, zorder=1)
    intra, inter = [], []
    for k, (o, f) in enumerate(fits.items()):
        measured, hour = scorer.profiles[o], f"{scorer.profiles[o].hour} h"
        inter.append(ax.scatter(measured.shares[other], f["shares"][other], s=24, color=C[o], alpha=0.85,
                                edgecolor="white", lw=0.5, zorder=3, label=hour))
        intra.append(ax.scatter(measured.shares[dsb], f["shares"][dsb], s=70, marker="D", color=C[o],
                                edgecolor="white", lw=0.8, zorder=4, label=hour))
        sim = f"  {f['uid'][:8]}  $\\chi^2$={f['score']:.2f}" if name_sims else ""
        ax.annotate(f"{hour}{sim}  intra: sim {f['intra']:.2f}, WT {measured.intra:.2f}",
                    xy=(0.03, 0.97 - 0.065 * k), xycoords="axes fraction", ha="left", va="top",
                    fontsize=7, fontweight="bold", color=C[o])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    for axis in (ax.xaxis, ax.yaxis):        # one decade of data: powers of ten give one tick
        axis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 3.0), numticks=12))
        axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(mticker.NullFormatter())
    ax.tick_params(labelsize=8)
    ax.set_xlabel("Experimental data", fontsize=9)
    ax.set_ylabel("Simulated data", fontsize=9)
    ax.set_title(title, fontsize=9.5)
    kw = dict(fontsize=8, handletextpad=0.4, labelspacing=0.2, title_fontsize=8,
              alignment="left", borderaxespad=0.4)
    ax.add_artist(ax.legend(handles=inter, loc="lower right", title=f"inter ({len(other)} other chr)", **kw))
    ax.legend(handles=intra, loc="lower right", bbox_to_anchor=(1.0, 0.24),
              title=f"intra (chr{scorer.grid.dsb_chrom})", **kw)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(True); ax.spines[s_].set_color("0.85")
    return [save(fig, path)]


def fourc_agreement(D, out) -> list[Path]:
    """Share of the contacts of the break on each chromosome, measured against simulated. The best
    simulation at 2 h, and the best at 4 h."""
    best = {o: D["fits"][o, o][0] for o in D["scorer"].profiles if D["fits"].get((o, o))}
    return _fourc_agreement(best, D["scorer"], out / "fourc_agreement.pdf", title="4C contact share",
                            name_sims=True)


def fourc_agreement_joint(D, out) -> list[Path]:
    """The same with one simulation for both: the lowest sum of the two scores."""
    return _fourc_agreement(D["fourc_joint"], D["scorer"], out / "fourc_agreement_joint.pdf",
                            title="4C contact share, joint best fit", name_sims=False)


def fourc_intra_distribution(D, out) -> list[Path]:
    """The intra share of every simulation: can the design reach the measured one at all?"""
    made = []
    for o, intra in D["intra"].items():
        measured = D["scorer"].profiles[o]
        fig, ax, _ = new_figure(3.20, 2.40)
        ax.hist(intra, bins=45, color=C[o], alpha=0.75,
                edgecolor="white", lw=0.3)
        ax.axvline(measured.intra, color=C["exp"], lw=1.8)
        ax.annotate(f"WT {measured.intra:.2f}", (measured.intra, 1.0),
                    xycoords=("data", "axes fraction"), textcoords="offset points",
                    xytext=(4, -11), fontsize=8.5, color=C["exp"])
        ax.set_xlabel("simulated intra share", fontsize=9)
        ax.set_ylabel("simulations", fontsize=9)
        ax.set_title(f"4C, {measured.hour} h", fontsize=9.5)
        tidy(ax, grid_axis="y")
        made.append(save(fig, out / f"fourc_intra_distribution_{o[2:]}.pdf"))
    return made


def fit_sensitivity(D, out) -> list[Path]:
    """Which parameters move the score of each experiment. Left of 0, raising the parameter improves the
    fit; the size of a marker is its importance. Markers on both sides of 0: two experiments want
    opposite values."""
    imp = D.get("fit_imp")
    if imp is None or not len(imp):
        return []
    params = order_params(imp.assign(trusted=True))
    labels = {c: str(c).replace("log_d_", "") for c in imp["metric"].unique()}
    chans = list(dict.fromkeys(imp["metric"]))
    piv_r = imp.pivot(index="param", columns="metric", values="spearman_rho")
    piv_i = imp.pivot(index="param", columns="metric", values="rf_importance")
    fig, ax, _ = new_figure(TEXT_WIDTH, 3.80)
    ax.axvline(0, color="0.35", lw=1.0, zorder=1)
    for i, p in enumerate(params):
        rs = [float(piv_r.loc[p, c]) for c in chans]
        if min(rs) < 0 < max(rs) and min(abs(r) for r in rs) >= 0.08:
            ax.plot([min(rs), max(rs)], [i, i], color=C["dle"], lw=2.0, alpha=0.30, zorder=2)
        for c in chans:
            ax.scatter(float(piv_r.loc[p, c]), i, s=25 + 700 * float(piv_i.loc[p, c]),
                       color=channel_colour(labels[c], C["dlc"]), alpha=0.85,
                       edgecolor="white", lw=0.5, zorder=3)
    for c in chans:
        ax.scatter([], [], s=45, color=channel_colour(labels[c], C["dlc"]),
                   label=set_label(labels[c]))
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels([param_label(p) for p in params], fontsize=8)
    ax.set_ylim(len(params) - 0.4, -0.6)
    r_max = float(np.nanmax(np.abs(piv_r.to_numpy(float))))
    ax.set_xlim(-1.35 * r_max, 1.35 * r_max)
    ax.set_xlabel("$\\rho$ (parameter vs log distance to WT)\n"
                  "$\\leftarrow$ improves the fit    worsens it $\\rightarrow$", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", fontsize=8, ncol=2, columnspacing=0.8)
    tidy(ax, grid_axis="x")
    return [save(fig, out / "fit_sensitivity.pdf")]


# ---------------------------------------------------------------------
# noisefloor/ -- can the best fits be told apart?
# ---------------------------------------------------------------------

def ranking_resolution(D, out) -> list[Path]:
    """Can the best fits be ranked? Grey: the difference between the best fit and the last one drawn.
    Colour: how much one score moves when the same simulation is run again (noisefloor)."""
    nf = D.get("nf")
    if nf is None or not len(nf):
        return []
    chans = list(dict.fromkeys(nf["objective"]))
    fig, ax, _ = new_figure(4.10, 2.90)
    for i, ch in enumerate(chans):
        g = nf[nf["objective"] == ch]
        obs = g["score_observed"].to_numpy(float)
        span = float(obs.max() - obs.min())
        delta = float(np.median(g["delta"].to_numpy(float)))
        ax.barh(i + 0.17, span, height=0.30, color=C["muted"], zorder=2)
        ax.barh(i - 0.17, delta, height=0.30,
                color=channel_colour(ch, C["dlc"]), zorder=2)
        ax.text(max(span, delta) * 1.03, i,
                "indistinguishable" if delta >= span else "distinguishable",
                va="center", ha="left", fontsize=8.5,
                color="0.35" if delta >= span else C["exp"])
    ax.set_yticks(range(len(chans)))
    ax.set_yticklabels([set_label(str(c).lower()) for c in chans], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("how far apart, in $\\chi^2$", fontsize=9)
    ax.set_xlim(0, None)
    ax.margins(x=0.30)
    delta_handle = tuple(mpatches.Patch(color=channel_colour(c, C["dlc"])) for c in chans)
    ax.legend(handles=[mpatches.Patch(color=C["muted"]), delta_handle],
              labels=[f"the best fit against the {nf.groupby('objective').size().max()}th best",
                      "noise on a single fit ($\\Delta$)"],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)},
              loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8,
              columnspacing=1.2)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    tidy(ax, grid_axis="x")
    return [save(fig, out / "ranking_resolution.pdf")]


def reroll_detail(D, out) -> list[Path]:
    """Each of the best fits: its score (dot), and where it falls when the simulation is run again, 9 times
    out of 10 (bar)."""
    nf = D.get("nf")
    if nf is None or not len(nf):
        return []
    made = []
    for channel in dict.fromkeys(nf["objective"]):
        g = nf[nf["objective"] == channel].sort_values("score_observed").reset_index(drop=True)
        col = channel_colour(channel, C["dlc"])
        fig, ax, _ = new_figure(3.40, 2.60)
        for i, r in g.iterrows():
            ax.plot([r["reroll_q05"], r["reroll_q95"]], [i, i], color=col, lw=2.6, alpha=0.55,
                    solid_capstyle="butt", zorder=2)
            ax.plot([r["score_observed"]], [i], "o", ms=3.4, color=C["exp"], zorder=3, mec="white",
                    mew=0.4)
        ax.axvspan(g["score_observed"].min(), g["score_observed"].max(), color=C["muted"],
                   alpha=0.30, zorder=0)
        ax.set_yticks([])
        ax.set_ylim(len(g) - 0.4, -0.6)
        ax.set_xlim(0, None)
        ax.set_ylabel(f"The {len(g)} best fits noise", fontsize=9)
        ax.set_xlabel("$\\chi^2$ to WT", fontsize=9)
        ax.set_title(set_label(str(channel).lower()), fontsize=9.5, color=col)
        ax.spines["left"].set_visible(False)
        made.append(save(fig, out / f"reroll_{str(channel).lower()}.pdf"))
    return made


# ---------------------------------------------------------------------
# jointfit/ -- which theta are acceptable?
# ---------------------------------------------------------------------

def acceptance_dlc_dle(D, out) -> list[Path]:
    """Every parameter set on its two scores, and what is accepted: each curve on its own (dashed box),
    or their sum (shaded). The star is the score expected of a correct model: the number of points of
    each curve. On the Pareto front, no curve can be improved without degrading the other."""
    m, limits = D.get("pareto"), D.get("limits", {})
    if "dlc+dle" not in limits:
        return []
    acc_dlc, acc_dle, acc_joint = limits["dlc"], limits["dle"], limits["dlc+dle"]
    n_dlc, n_dle = (D["scorer"].n_measures[o] for o in ("dlc", "dle"))
    x, y = m["d_dlc"].to_numpy(float), m["d_dle"].to_numpy(float)
    ok = (x + y) <= acc_joint
    fig, ax, _ = new_figure(3.70, 3.50)
    ax.add_patch(mpatches.Polygon([(0, 0), (acc_joint, 0), (0, acc_joint)], closed=True,
                                  facecolor=C["accept"], alpha=0.10, lw=0, zorder=0))
    ax.plot([acc_joint, 0], [0, acc_joint], "-", color=C["accept"], lw=1.5, zorder=3,
            label="$\\chi^2_{dlc}+\\chi^2_{dle}\\leq\\chi^2_{n_{dle}+n_{dlc},95\\%}$")
    ax.add_patch(plt.Rectangle((0, 0), acc_dlc, acc_dle, fill=False, edgecolor=C["dlc"],
                               ls=(0, (4, 2)), lw=1.2, zorder=3,
                               label="$\\chi^2_{dlc}\\leq\\chi^2_{n_{dlc},95\\%}\\ \\wedge\\ "
                                     "\\chi^2_{dle}\\leq\\chi^2_{n_{dle},95\\%}$"))
    ax.scatter(x[~ok], y[~ok], s=6, color=C["muted"], alpha=0.55, lw=0, zorder=1, rasterized=True)
    ax.scatter(x[ok], y[ok], s=20, color=C["accept"], edgecolor="white", lw=0.35, zorder=4)
    if bool(m["is_pareto"].any()):
        fr = m[m["is_pareto"]].sort_values("d_dlc")
        ax.plot(fr["d_dlc"], fr["d_dle"], "-o", color=C["dle"], ms=3.4, lw=1.3, zorder=5,
                label="Pareto front")
    ax.plot([n_dlc], [n_dle], marker="*", ms=15, color=C["exp"], mec="white", mew=0.9,
            zorder=6, ls="none", label=f"A correct model ({n_dlc}, {n_dle})")
    cap = 1.12 * acc_joint
    ax.set_xlim(0, cap); ax.set_ylim(0, cap); ax.set_aspect("equal")
    ax.set_xlabel("DLC  $\\chi^2$ to WT", fontsize=9)
    ax.set_ylabel("DLE  $\\chi^2$ to WT", fontsize=9)
    # in the legend: each alone (the box), both at once, the star, then the front
    h, lab = ax.get_legend_handles_labels()
    rank = [0 if isinstance(k, mpatches.Rectangle) else 2 if t == "Pareto front" else 1
            for k, t in zip(h, lab)]
    order = sorted(range(len(h)), key=lambda i: (rank[i], i))
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="upper right", fontsize=7.3,
              handletextpad=0.5, labelspacing=0.35, framealpha=0.9, frameon=True,
              edgecolor="none", facecolor="white")
    tidy(ax, grid_axis="both")
    return [save(fig, out / "acceptance_dlc_dle.pdf")]


def acceptance_cascade(D, out) -> list[Path]:
    """How many parameter sets each experiment accepts, then several together. Each row: (label, number,
    observable that gives its colour; None for the whole design)."""
    rows = D.get("cascade")
    if not rows:
        return []
    labels, counts, tags = zip(*rows)
    vals = np.array(counts, float)
    fig, ax, _ = new_figure(5.30, 2.40)
    ax.barh(range(len(vals)), np.maximum(vals, 0.6), height=0.68,
            color=[C["muted"] if t is None else channel_colour(t) for t in tags])
    for i, v in enumerate(vals):
        ax.text(max(v, 0.6) * 1.12, i, f"{int(v)}", va="center", fontsize=8.5, color="0.2")
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(0.6, vals.max() * 4)
    ax.set_xlabel("simulations accepted", fontsize=9)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return [save(fig, out / "acceptance_cascade.pdf")]


FIT_FIGURES = [dlc_best_fits, dle_best_fits, best_fits_grids, fourc_agreement, fourc_agreement_joint,
               fourc_intra_distribution, fit_sensitivity]
NOISEFLOOR_FIGURES = [ranking_resolution, reroll_detail]
JOINTFIT_FIGURES = [acceptance_dlc_dle, acceptance_cascade]
