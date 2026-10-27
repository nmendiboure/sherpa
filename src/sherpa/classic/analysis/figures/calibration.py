from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.legend_handler import HandlerTuple
import numpy as np
import pandas as pd

from sherpa.classic.analysis.figures.style import (C, TEXT_WIDTH, channel_colour, new_figure, new_sheet,
                                           param_label, save, set_label, tidy)


def _exp_x(exp: pd.DataFrame):
    """Hours when the curve carries them, the 0-1 fraction otherwise. A biologist reads hours.

    The third value is the time at time_frac = 1, i.e. where the END of the simulated curve goes,
    read off the file as time_hour / time_frac -- NOT the last measured hour. A WT curve that
    stops at 6 h (time_frac 0.75) is scored against the sim at 6 h of 8 (score.chi2_curve maps
    time_frac onto the sim), so it must be drawn that way too: stretching the sim over [0, 6 h]
    would put its 8 h value under the 6 h point."""
    tf = exp["time_frac"].to_numpy(float)
    if "time_hour" in exp.columns:
        th = exp["time_hour"].to_numpy(float)
        ok = tf > 0
        full = float(np.median(th[ok] / tf[ok])) if ok.any() else float(th.max())
        return th, "time (h)", full
    return tf, "time (fraction of experiment)", 1.0


# --------------------------------------------------------------------------- #
# fit/ -- the model against the data
# --------------------------------------------------------------------------- #

def _curves(fits, exp, *, channel: str, ylabel: str, out: Path, name: str) -> list[Path]:
    """The best-scoring simulated curves (thin) under the WT measurement (bold, with its replicate
    spread). Drawn on the same axis as the data, so a systematic miss shows up as a miss instead of
    disappearing inside a distance."""
    if not fits or exp is None:
        return []
    col = channel_colour(channel, C["dlc"])
    xe, xlab, xmax = _exp_x(exp)
    sims = [np.asarray(f["curve"], float) for f in fits]
    fig, ax, _ = new_figure(3.20, 2.50)
    for c in sims:
        ax.plot(np.linspace(0, xmax, c.size), c, color=col, alpha=0.22, lw=0.8, zorder=2)
    ax.plot([], [], color=col, lw=1.6, alpha=0.6, label=f"{len(sims)} best fits")
    m, sd = exp["mean"].to_numpy(float), np.nan_to_num(exp["sd"].to_numpy(float))   # no sd: no bar
    ax.errorbar(xe, m, yerr=sd, color=C["exp"], lw=1.8, marker="o", ms=4.2, capsize=2.5,
                elinewidth=1.2, zorder=5, label="WT")
    ax.set_xlabel(xlab, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xlim(0, xmax * 1.03)
    top = max(float((m + sd).max()), max((float(np.max(c)) for c in sims), default=0.0))
    ax.set_ylim(min(0.0, float((m - sd).min())), top * 1.10)   # never clip a WT error bar
    if top < 0.1:            # a DLC frequency ~0.01 gives "0.015" on every tick; factor it out
        f = mticker.ScalarFormatter(useMathText=True)
        f.set_powerlimits((-2, 3))
        ax.yaxis.set_major_formatter(f)
        ax.yaxis.get_offset_text().set_fontsize(8)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    ax.set_title(set_label(channel), fontsize=9.5, color=col)
    ax.legend(loc="upper left", fontsize=8, handlelength=1.2, handletextpad=0.4,
              borderaxespad=0.15)
    tidy(ax, grid_axis="y")
    return [save(fig, out / f"{name}.pdf")]


def dlc_best_fits(D, out) -> list[Path]:
    return _curves((D.get("fits") or {}).get(("dlc", "dlc")), D.get("exp_dlc"), channel="dlc",
                   ylabel=_CURVE_YLABEL["dlc"], out=out, name="dlc_best_fits")


def dle_best_fits(D, out) -> list[Path]:
    return _curves((D.get("fits") or {}).get(("dle", "dle")), D.get("exp_dle"), channel="dle",
                   ylabel=_CURVE_YLABEL["dle"], out=out, name="dle_best_fits")


# --------------------------------------------------------------------------- #
# the best-fit grids: one sheet per (channel drawn, channel that picked the sims)
# --------------------------------------------------------------------------- #

# as the manuscript's panels say them: DLC is the nascent D-loop signal, DLE the extended one
_CURVE_YLABEL = {"dlc": "Proportion of D-loop", "dle": "Extended D-loops"}


def _grid_name(drawn: str, picker: str) -> str:
    """<drawn>_best_fits_grid for a channel's own top-n, <drawn>_of_<picker>_best_fits_grid for
    a cross sheet. Both halves are the channel tags the score tables use (dlc, dle, 4c2h, 4c4h),
    so a sheet's file name says what is drawn and who chose the sims, in that order."""
    return f"{drawn}_best_fits_grid" if drawn == picker else f"{drawn}_of_{picker}_best_fits_grid"


def _sheet_title(drawn: str, picker: str, n: int) -> str:
    noun = "profiles" if drawn.startswith("4c") else "curves"
    if drawn == picker:
        return f"the {n} best {set_label(drawn)} fits"
    return f"{set_label(drawn)} {noun} of the {n} best {set_label(picker)} fits"


def _panel_title(f, drawn: str, picked_by: str | None, detail: str) -> str:
    """Two lines. Own grid: '#rank uid' over the detail. Cross grid: '<picker> #i uid' over
    '<drawn> #j detail' -- the rank that chose the sim, then the rank it holds here."""
    if picked_by is None:
        return f"#{f['rank']}  {f['uid'][:8]}\n{detail}"
    return (f"{set_label(picked_by)} #{f['picked_rank']}  {f['uid'][:8]}\n"
            f"{set_label(drawn)} #{f['rank']}  {detail}")


def _sheet_axes(n: int, ncols: int):
    ncols = max(1, min(int(ncols), n))
    fig, axes = new_sheet(ncols, -(-n // ncols))
    return fig, axes, ncols


def _label_sheet(axes, n: int, ncols: int, *, xlab: str, ylab: str) -> None:
    """Axis labels go on the panels actually DRAWN: with a partly-filled last row the bottom of a
    column is one row up, and sharex would otherwise leave it without ticks or a label."""
    for a in axes[n:]:
        a.axis("off")
    for j in range(ncols):
        drawn = [i for i in range(n) if i % ncols == j]
        if drawn:
            axes[drawn[-1]].set_xlabel(xlab, fontsize=8)
            axes[drawn[-1]].tick_params(labelbottom=True)
    for i in range(0, n, ncols):
        axes[i].set_ylabel(ylab, fontsize=8)


def _curves_grid(fits, exp, *, channel: str, picker: str, out: Path, ncols: int = 4) -> list[Path]:
    """Small multiples of a DLC or DLE channel: one panel per fit, so each candidate is judged on
    its own instead of inside the overlay's ribbon. A SCREENING sheet, not a manuscript figure.

    Every panel names its fit (rank, uid prefix, chi^2, crosslinker), which is what makes it
    actionable: the same uid is the first column of the channel's score table, so a fit that
    looks wrong here can be tracked down and dropped by hand. Where the score smooths the curve,
    the raw one is underlaid faintly, so the bold curve is exactly what the chi^2 saw.

    When `picker` is another channel the sheet is the CROSS view: the sims were selected by that
    channel (each fit carries `picked_rank`) and are drawn in its order, so panel i sits where
    panel i of the picker's own grid does."""
    if not fits or exp is None:
        return []
    picked_by = None if picker == channel else picker
    col = channel_colour(channel, C["dlc"])
    xe, xlab, xmax = _exp_x(exp)
    m, sd = exp["mean"].to_numpy(float), np.nan_to_num(exp["sd"].to_numpy(float))   # no sd: no bar
    n = len(fits)
    fig, axes, ncols = _sheet_axes(n, ncols)
    for a, f in zip(axes, fits):
        if f.get("raw") is not None:
            raw = np.asarray(f["raw"], float)
            a.plot(np.linspace(0, xmax, raw.size), raw, color=col, lw=0.7, alpha=0.30, zorder=2)
        c = np.asarray(f["curve"], float)
        a.plot(np.linspace(0, xmax, c.size), c, color=col, lw=1.2, zorder=3)
        a.errorbar(xe, m, yerr=sd, color=C["exp"], lw=1.0, marker="o", ms=2.4, capsize=1.8,
                   elinewidth=0.8, zorder=4)
        detail = f"$\\chi^2$={f['score']:.2f}" + (f"  xc={f['xc']}" if "xc" in f else "")
        a.set_title(_panel_title(f, channel, picked_by, detail), fontsize=7)
        a.tick_params(labelsize=7)
        tidy(a, grid_axis="y")
    _label_sheet(axes, n, ncols, xlab=xlab, ylab=_CURVE_YLABEL[channel])
    fig.suptitle(_sheet_title(channel, picker, n), fontsize=9)
    return [save(fig, out / f"{_grid_name(channel, picker)}.pdf")]


def _fourc_grid(fits, exp, *, channel: str, picker: str, out: Path, ncols: int = 4) -> list[Path]:
    """The same small multiples for a 4C timepoint, each panel a fourc_profile: WT (black) and the
    sim (colour) share of contacts per chromosome, the DSB chromosome shaded. What the chi^2
    scores is exactly these shares, so a panel shows WHICH chromosomes a candidate misses and
    whether its intra share (named in the title, WT's in the sheet title) is the miss."""
    if not fits or exp is None:
        return []
    picked_by = None if picker == channel else picker
    col = channel_colour(channel, C["4c2h"])
    e = np.asarray(exp["perc"], float)
    x = np.arange(len(e))
    dsb = int(np.argmax(e))
    n = len(fits)
    fig, axes, ncols = _sheet_axes(n, ncols)
    for a, f in zip(axes, fits):
        a.bar(x - 0.20, e, width=0.40, color=C["exp"], zorder=2)
        a.bar(x + 0.20, f["perc"], width=0.40, color=col, zorder=2)
        a.axvspan(dsb - 0.5, dsb + 0.5, color="#F0C070", alpha=0.20, zorder=0)
        detail = f"$\\chi^2$={f['score']:.2f}  intra={f['intra']:.2f}"
        a.set_title(_panel_title(f, channel, picked_by, detail), fontsize=7)
        a.set_xticks(x)
        a.set_xticklabels([str(c) for c in exp["chroms"]], fontsize=5.5)
        a.tick_params(axis="y", labelsize=7)
        tidy(a, grid_axis="y")
    _label_sheet(axes, n, ncols, xlab="chromosome", ylab="share of contacts")
    fig.suptitle(f"{_sheet_title(channel, picker, n)}   (WT intra {exp['intra']:.2f})",
                 fontsize=9)
    return [save(fig, out / f"{_grid_name(channel, picker)}.pdf")]


def best_fits_grids(D, out) -> list[Path]:
    """Every sheet the bundle's fits allow, one per (drawn, picker) pair of scored channels: the
    four own grids on the diagonal and the twelve cross grids off it, when all four channels
    (DLC, DLE, 4C 2 h, 4C 4 h) are scored. See _grid_name for the file names."""
    made = []
    for (drawn, picker), fits in sorted((D.get("fits") or {}).items()):
        if drawn in _CURVE_YLABEL:
            made += _curves_grid(fits, D.get(f"exp_{drawn}"), channel=drawn, picker=picker, out=out)
        else:
            made += _fourc_grid(fits, (D.get("fourc_exp") or {}).get(drawn), channel=drawn,
                                picker=picker, out=out)
    return made


def fourc_agreement(D, out) -> list[Path]:
    """4C agreement, one point per chromosome, against the identity line -- both timepoints on one
    axis so the 2 h and 4 h profiles are read together.

    Both axes carry what the 4C chi^2 scores: the share of the break's contacts landing on each
    chromosome, after the donor region is neutralised on both sides and the profile renormalised.
    The 16 shares sum to one, so a point above the line is over-contacted AT THE EXPENSE OF the
    others. The diamond is the DSB-carrying chromosome (the intra contacts), the dots are the 15
    inter ones. That split is the mobility read-out: a filament that stays put keeps intra high, a
    filament that explores spends it on the dots. Colour is the timepoint (green 2 h, pink 4 h),
    shape is intra (diamond) versus inter (dot); the two timepoints share one identity line and one
    pair of limits, so a shift with time shows up as a shift against the SAME reference.

    Each timepoint shows its OWN best sim (uid and chi^2 named top left); fourc_agreement_joint
    shows the one sim that fits both at once.
    """
    return _fourc_agreement(D.get("fourc") or [], out / "fourc_agreement.pdf",
                            title="4C contact share", name_sims=True)


def fourc_agreement_joint(D, out) -> list[Path]:
    """fourc_agreement for ONE sim at every timepoint: the one minimising d_4c2h + d_4c4h. A
    sim that fits 2 h only by missing 4 h (or the reverse) loses here to one that fits both."""
    chans = D.get("fourc_joint") or []
    if not chans:
        return []
    # Fig. 2C names the batch ("of B4"); the bundle only knows its directory, so that stays manual
    return _fourc_agreement(chans, out / "fourc_agreement_joint.pdf",
                            title="4C contact share, joint best fit")


def _fourc_agreement(chans, path: Path, *, title: str, name_sims: bool = False) -> list[Path]:
    if not chans:
        return []
    es = [np.asarray(ch["exp_perc"], float) for ch in chans]
    ss = [np.asarray(ch["sim_perc"], float) for ch in chans]
    allv = np.concatenate(es + ss)
    lo = allv[allv > 0].min()
    lim = (0.6 * lo, 1.6 * allv.max())       # one pair of limits shared by both timepoints
    fig, ax, _ = new_figure(3.40, 3.20)
    ax.plot(lim, lim, "-", color="0.55", lw=1.0, zorder=1)
    intra_h, inter_h = [], []
    for ch, e, s in zip(chans, es, ss):
        col = channel_colour(ch["tag"], C["4c2h"])
        dsb = int(np.argmax(e))              # the break's own chromosome dominates the profile
        other = [i for i in range(len(e)) if i != dsb]
        inter_h.append(ax.scatter(e[other], s[other], s=24, color=col, alpha=0.85,
                                  edgecolor="white", lw=0.5, zorder=3, label=ch["hour"]))
        intra_h.append(ax.scatter([e[dsb]], [s[dsb]], s=70, marker="D", color=col,
                                  edgecolor="white", lw=0.8, zorder=4, label=ch["hour"]))
    dsb0 = int(np.argmax(es[0]))
    # each timepoint's intra share against WT's; per-timepoint sims are also named (uid prefix, as
    # in the score tables and the best-fit grids) with their chi^2 there
    for k, ch in enumerate(chans):
        sim = (f"  {str(ch.get('uid', '?'))[:8]}  $\\chi^2$={ch['score']:.2f}" if name_sims else "")
        ax.annotate(f"{ch['hour']}{sim}  intra: sim {ch['intra_sim']:.2f}, WT {ch['intra_exp']:.2f}",
                    xy=(0.03, 0.97 - 0.065 * k), xycoords="axes fraction", ha="left", va="top",
                    fontsize=7, fontweight="bold", color=channel_colour(ch["tag"], C["4c2h"]))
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
    inter = ax.legend(handles=inter_h, loc="lower right",
                      title=f"inter ({len(es[0]) - 1} other chr)", **kw)
    ax.add_artist(inter)
    ax.legend(handles=intra_h, loc="lower right", bbox_to_anchor=(1.0, 0.24),
              title=f"intra (chr{chans[0]['chroms'][dsb0]})", **kw)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(True); ax.spines[s_].set_color("0.85")
    return [save(fig, path)]


def fourc_profile(D, out) -> list[Path]:
    """The same numbers as fourc_agreement, laid out as the genome: this is what shows WHICH
    chromosomes the model misses, and makes the intra bar visible as the outlier it is."""
    made = []
    for ch in D.get("fourc") or []:
        col = channel_colour(ch["tag"], C["4c2h"])
        x = np.arange(len(ch["chroms"]))
        dsb = int(np.argmax(np.asarray(ch["exp_perc"])))
        fig, ax, _ = new_figure(TEXT_WIDTH, 2.30)
        ax.bar(x - 0.20, ch["exp_perc"], width=0.40, color=C["exp"], label="WT")
        ax.bar(x + 0.20, ch["sim_perc"], width=0.40, color=col, label="best fit")
        ax.axvspan(dsb - 0.5, dsb + 0.5, color="#F0C070", alpha=0.20, zorder=0)
        ax.annotate("intra", xy=(dsb, 1.0), xycoords=("data", "axes fraction"),
                    textcoords="offset points", xytext=(0, -11), ha="center", fontsize=8,
                    color="0.35")
        ax.set_xticks(x)
        ax.set_xticklabels([str(c) for c in ch["chroms"]], fontsize=8)
        ax.set_xlabel("chromosome", fontsize=9)
        ax.set_ylabel("share of contacts", fontsize=9)
        ax.set_title(f"4C, {ch['hour']}", fontsize=9.5)
        ax.annotate(f"intra share: WT {ch['intra_exp']:.2f}, sim {ch['intra_sim']:.2f}",
                    xy=(0.985, 0.98), xycoords="axes fraction", ha="right", va="top", fontsize=8,
                    color="0.3")
        ax.legend(loc="upper right", fontsize=8, bbox_to_anchor=(1.0, 0.88))
        tidy(ax, grid_axis="y")
        made.append(save(fig, out / f"fourc_profile_{ch['tag'][2:]}.pdf"))
    return made


def fourc_intra_distribution(D, out) -> list[Path]:
    """Does the design BRACKET the measured intra share, or sit wholly to one side? A knob the
    calibration can turn brackets it; a systematic it cannot reach does not, and that distinction
    is invisible from the best fit alone."""
    made = []
    for ch in D.get("fourc") or []:
        v = np.asarray(ch["intra_batch"], float)
        v = v[np.isfinite(v)]
        if not v.size:
            continue
        fig, ax, _ = new_figure(3.20, 2.40)
        ax.hist(v, bins=45, color=channel_colour(ch["tag"], C["4c2h"]), alpha=0.75,
                edgecolor="white", lw=0.3)
        ax.axvline(ch["intra_exp"], color=C["exp"], lw=1.8)
        ax.annotate(f"WT {ch['intra_exp']:.2f}", (ch["intra_exp"], 1.0),
                    xycoords=("data", "axes fraction"), textcoords="offset points",
                    xytext=(4, -11), fontsize=8.5, color=C["exp"])
        ax.set_xlabel("simulated intra share", fontsize=9)
        ax.set_ylabel("simulations", fontsize=9)
        ax.set_title(f"4C, {ch['hour']}", fontsize=9.5)
        tidy(ax, grid_axis="y")
        made.append(save(fig, out / f"fourc_intra_distribution_{ch['tag'][2:]}.pdf"))
    return made


def fit_sensitivity(D, out) -> list[Path]:
    """What drives the FIT rather than the model: signed rho of each parameter against each
    observable's log distance-to-WT (left of zero improves the fit), marker area = permutation
    importance. Markers straddling zero mean two experiments pull that parameter apart, and that,
    not the size of any single importance, is what a combined fit pays for."""
    imp = D.get("fit_imp")
    if imp is None or not len(imp):
        return []
    from sherpa.classic.analysis.figures.behaviour import order_params
    params = order_params(imp.assign(trusted=True))
    labels = {c: str(c).replace("log_d_", "") for c in imp["target"].unique()}
    chans = list(dict.fromkeys(imp["target"]))
    piv_r = imp.pivot(index="param", columns="target", values="spearman_rho")
    piv_i = imp.pivot(index="param", columns="target", values="rf_importance")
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
    ax.set_xlim(-1.35 * r_max, 1.35 * r_max)   # markers are large; a data-tight limit clips them
    ax.set_xlabel("$\\rho$ (parameter vs log distance to WT)\n"
                  "$\\leftarrow$ improves the fit    worsens it $\\rightarrow$", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", fontsize=8, ncol=2, columnspacing=0.8)
    tidy(ax, grid_axis="x")
    return [save(fig, out / "fit_sensitivity.pdf")]


# --------------------------------------------------------------------------- #
# noisefloor/ -- can the best fits be told apart?
# --------------------------------------------------------------------------- #

def ranking_resolution(D, out) -> list[Path]:
    """Can the best fits be RANKED, one row per observable. Two bars, both in chi^2 units: grey is
    how far apart the top-k fits are, colour is Delta, the MEDIAN over the top-k of how far one
    fit's chi^2 moves when its cells are re-drawn and it is re-scored (not any single fit's own
    width, which is itself a noisy draw -- see NoiseFloorStage). When colour covers grey, the
    whole difference between the best fit and the k-th is smaller than the typical noise on any
    one of them.

    Both bars are differences, so four observables on four unrelated chi^2 scales share one axis.
    This figure gates nothing; acceptance is the analytic chi^2 in acceptance_dlc_dle.pdf.
    """
    nf = D.get("nf")
    if nf is None or not len(nf):
        return []
    top_k = int(D.get("top_k", 20))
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
    # Legend under the axes: every corner inside is taken by a bar or its verdict. The Delta
    # handle carries the SAME colours as the bars (one per observable), so the key matches what
    # is drawn instead of inventing a colour no bar uses.
    delta_handle = tuple(mpatches.Patch(color=channel_colour(c, C["dlc"])) for c in chans)
    ax.legend(handles=[mpatches.Patch(color=C["muted"]), delta_handle],
              labels=[f"the best fit against the {top_k}th best",
                      "noise on a single fit ($\\Delta$)"],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)},
              loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=8,
              columnspacing=1.2)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    tidy(ax, grid_axis="x")
    return [save(fig, out / "ranking_resolution.pdf")]


def reroll_detail(D, out) -> list[Path]:
    """Where the resolution bars come from, one figure per observable: each top-k fit, the chi^2 it
    was observed to score (dot) and the q05-q95 range that same theta lands on when re-run (bar)."""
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


# --------------------------------------------------------------------------- #
# jointfit/ -- which theta are acceptable?
# --------------------------------------------------------------------------- #

def _acceptance(D, out, *, show_pareto: bool, name: str) -> list[Path]:
    """The acceptance geometry in raw chi^2, two statistically defined regions and nothing tuned.
    Dashed box: each observable below its own chi^2_{n,0.95}, so neither experiment ON ITS OWN can
    reject that theta. Shaded triangle: d_dlc + d_dle <= chi^2_{n_dlc+n_dle,0.95}, the calibrated
    "compatible with both at once" region with a real 5% false-positive rate.

    The star is where a CORRECT model is expected to land. A chi^2 is a sum of n squared
    standardised residuals, so a right model measured against noisy data scores its own degrees of
    freedom (one per timepoint), not zero. Fits below the star landed inside their own error bars
    on a good roll. Named in the legend (not annotated on the plot), so it reads as a third region
    alongside the two acceptance boxes instead of a text box that can land on top of a point.
    """
    j = D.get("joint")
    if j is None:
        return []
    m = j["table"]
    acc_dlc, acc_dle, acc_joint = j["acc_dlc"], j["acc_dle"], j["acc_joint"]
    n_dlc, n_dle = j["n_dlc"], j["n_dle"]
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
    # thousands of rejected points, rasterised: keeps the PDF small, every label stays vector
    ax.scatter(x[~ok], y[~ok], s=6, color=C["muted"], alpha=0.55, lw=0, zorder=1, rasterized=True)
    ax.scatter(x[ok], y[ok], s=20, color=C["accept"], edgecolor="white", lw=0.35, zorder=4)
    if show_pareto and "is_pareto" in m.columns and bool(m["is_pareto"].any()):
        fr = m[m["is_pareto"]].sort_values("d_dlc")
        ax.plot(fr["d_dlc"], fr["d_dle"], "-o", color=C["dle"], ms=3.4, lw=1.3, zorder=5,
                label="Pareto front")
    if not show_pareto:      # Fig. 2D (the Pareto version) drops the star
        ax.plot([n_dlc], [n_dle], marker="*", ms=15, color=C["exp"], mec="white", mew=0.9,
                zorder=6, ls="none", label=f"A correct model ({n_dlc}, {n_dle})")
    cap = 1.12 * acc_joint
    ax.set_xlim(0, cap); ax.set_ylim(0, cap); ax.set_aspect("equal")
    ax.set_xlabel("DLC  $\\chi^2$ to WT", fontsize=9)
    ax.set_ylabel("DLE  $\\chi^2$ to WT", fontsize=9)
    # the manuscript's order: each alone (the box), both at once, the star, then the front
    h, lab = ax.get_legend_handles_labels()
    rank = [0 if isinstance(k, mpatches.Rectangle) else 2 if t == "Pareto front" else 1
            for k, t in zip(h, lab)]
    order = sorted(range(len(h)), key=lambda i: (rank[i], i))
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="upper right", fontsize=7.3,
              handletextpad=0.5, labelspacing=0.35, framealpha=0.9, frameon=True,
              edgecolor="none", facecolor="white")
    tidy(ax, grid_axis="both")
    return [save(fig, out / f"{name}.pdf")]


def acceptance_dlc_dle(D, out) -> list[Path]:
    return _acceptance(D, out, show_pareto=False, name="acceptance_dlc_dle")


def pareto_front_dlc_dle(D, out) -> list[Path]:
    return _acceptance(D, out, show_pareto=True, name="pareto_front_dlc_dle")


def acceptance_cascade(D, out) -> list[Path]:
    """How many theta survive each observable on its own, and how few survive every one. Log axis:
    the point is that the counts fall by orders of magnitude. Every row names its observables.

    Colour comes from each row's TAG: one observable takes its own colour, a combination is
    neutral (it has no single colour) and the whole design is the light bar to read against."""
    counts = D.get("cascade")
    if not counts:
        return []
    labels = [c[0] for c in counts]
    vals = np.array([c[1] for c in counts], float)
    tags = [(c[2] if len(c) > 2 else None) for c in counts]
    cols = [C["muted"] if t is None else channel_colour(t) for t in tags]
    fig, ax, _ = new_figure(5.30, 2.40)
    ax.barh(range(len(vals)), np.maximum(vals, 0.6), color=cols[:len(vals)], height=0.68)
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


FIT_FIGURES = [dlc_best_fits, dle_best_fits, best_fits_grids,
                     fourc_agreement, fourc_agreement_joint, fourc_profile, fourc_intra_distribution,
                     fit_sensitivity]
NOISEFLOOR_FIGURES = [ranking_resolution, reroll_detail]
JOINTFIT_FIGURES = [acceptance_dlc_dle, pareto_front_dlc_dle, acceptance_cascade]
