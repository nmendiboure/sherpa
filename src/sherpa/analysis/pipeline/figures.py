"""The single presentation layer: ONE style, all the paper/PowerPoint-ready figures, and
NO analysis logic (every drawer receives already-computed tidy data and just draws it).

One figure = one claim, self-explanatory (title says what it shows, caption-free). Style is
applied via apply_style() inside each drawer (no import-time rcParams mutation). Drawers save
to the exact path given (PDF for the manuscript, PNG for slides) -- one file, no PDF+PNG spam.

  main_effects         (S1) model-free E[Y|level] curves + bootstrap band, grid targets x params
  importance_panel     (S1) stacked importance bars per observable, coloured by signed rho
  importance_heatmaps  (S1) the same numbers as a rho | importance | trust matrix (reads down a
                            column, where importance_panel reads across a row -- both are kept)
  convergence          (S1) the design's own benchmark: how well two DISJOINT halves of a batch
                            of size B agree on the ranking, vs B. Answers "is the QMC big
                            enough?" and nothing else -- deliberately two curves on one axis
  distance_sensitivity (S2) what drives the FIT + which parameter the two experiments fight over
  noise_floor          (S3) each top-k fit re-run and re-scored: the RESOLUTION limit Δ on ranking
                            the best fits. Purely a ranking-precision diagnostic -- no acceptance
                            line, nothing is accepted or rejected here (that is calibration's job).
  bestfit_overlay      (S3) top-N simulated curves vs the WT curve (+ its error band)
  pareto               (S4) DLC-vs-DLE chi^2 scatter, the per-channel + joint acceptance, overlap
  joint_region         (S4) the good-fit corner: the per-channel box AND the calibrated joint chi^2
                            region (d_dlc+d_dle <= chi2_{n_dlc+n_dle}); a correct model sits at
                            (n_dlc, n_dle), not the origin
  identifiability      (S5) MARGINALS: per-parameter prior->posterior shrinkage (what the data
                            learned) + prior-vs-posterior overlays for the pinned parameters
  sloppy_spectrum      (S5) COMBINATIONS: the accepted-ensemble PCA -- scree vs the prior baseline,
                            the loadings heatmap (which combination is pinned), and the projection

Calibration and uncertainty are kept in SEPARATE figures on purpose. chi^2 (+ its threshold,
the Pareto, the joint region, the best fits) answers "does the model reproduce the data?"; the
noise floor answers only "can two best fits be told apart?" and the identifiability pair answers
"what did the fit leave constrained?". The noise floor never carries an acceptance line.

ENCODING RULE (learned the hard way, see importance_panel): reach for a length scale before a
colour scale. Every quantity here is concentrated -- one driver takes most of the importance,
one channel is orders of magnitude from its null -- and a shared colour ramp spends all of its
dynamic range on the winner, leaving the ranking below it as indistinguishable dark cells. Bars,
positions and log axes keep the small numbers readable next to the big ones; colour is for
category and sign, not for magnitude.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

from sherpa.analysis.pipeline.metrics import pretty_label
from sherpa.analysis.pipeline.sensitivity import to_unit_scale  # the one log/linear normaliser (display use)

# one place for every colour + style choice
PALETTE = {"dlc": "#2c7fb8", "dle": "#c0392b", "wt": "#1a1a1a", "good": "#e67e22",
           "accept": "#27ae60", "muted": "#b9b9b9", "stiff": "#c0392b", "sloppy": "#b9b9b9"}
_PAPER_RC = {
    "axes.titlesize": 10, "axes.labelsize": 9, "font.size": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.constrained_layout.use": True,
}


def apply_style() -> None:
    import sherpa.utils as utils
    matplotlib.rcParams.update(getattr(utils, "MPL_CARLITO_FONT", {}))
    matplotlib.rcParams.update(_PAPER_RC)


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# S1
# --------------------------------------------------------------------------- #

def main_effects(effects: Mapping, params: Sequence[str], targets: Sequence[str], path) -> Path:
    """Grid of model-free marginal curves: rows = metrics, cols = parameters."""
    apply_style()
    nr, nc = len(targets), len(params)
    fig, ax = plt.subplots(nr, nc, figsize=(1.7 * nc, 1.7 * nr), squeeze=False, sharex="col")
    for i, t in enumerate(targets):
        for j, p in enumerate(params):
            a = ax[i][j]
            d = effects.get((p, t))
            if d is not None:
                a.fill_between(d["levels"], d["lo"], d["hi"], color=PALETTE["dlc"], alpha=0.2)
                a.plot(d["levels"], d["median"], "-o", color=PALETTE["dlc"], ms=3, lw=1.2)
            if i == 0:
                a.set_title(p, fontsize=8)
            if j == 0:
                a.set_ylabel(pretty_label(t), fontsize=7)
            a.tick_params(labelsize=6)
    fig.suptitle("Main effects: median observable vs each parameter level (model-free, bootstrap band)", fontsize=10)
    return _save(fig, path)


def importance_panel(imp: pd.DataFrame, path, *, label_min: float = 0.06) -> Path:
    """One stacked bar per observable: segment width = RF permutation importance (the row sums
    to 1), segment colour = that parameter's signed Spearman rho, CV-R² printed at the bar's end.

    Deliberately NOT a heatmap. The importances are normalised per row and are strongly
    concentrated (one driver routinely takes 0.5-0.9), so a parameters x observables image on a
    shared colour scale renders as one bright cell per row against a uniformly dark background:
    the encoding spends all its dynamic range on the winner and none on the ranking below it,
    which is the part a reader actually wants. A stacked bar puts the same numbers on a length
    scale, where 0.86 vs 0.10 vs 0.02 are all legible at once, and folds the direction (rho) and
    the trust (CV-R²) into the same panel instead of two more images to cross-reference.

    Parameters with importance >= `label_min` are named inside their segment; the rest are still
    drawn (the bar is complete) but unlabelled. Untrusted rows (CV-R² < gate) are hatched.
    """
    apply_style()
    targets = list(dict.fromkeys(imp["target"]))
    cvr2 = imp.groupby("target")["cv_r2"].first()
    trusted = imp.groupby("target")["trusted"].first()
    norm = matplotlib.colors.Normalize(vmin=-1, vmax=1)
    cmap = matplotlib.colormaps["RdBu_r"]

    fig, ax = plt.subplots(figsize=(9.0, 1.1 + 0.42 * len(targets)))
    for i, t in enumerate(targets):
        g = imp[imp["target"] == t].sort_values("rf_importance", ascending=False)
        left = 0.0
        for _, r in g.iterrows():
            w = float(r["rf_importance"])
            if w <= 0:
                continue
            ax.barh(i, w, left=left, height=0.72, color=cmap(norm(float(r["spearman_rho"]))),
                    edgecolor="white", lw=0.6)
            if w >= label_min:
                ax.text(left + w / 2, i, r["param"], ha="center", va="center", fontsize=6.5,
                        color="white" if abs(float(r["spearman_rho"])) > 0.45 else "0.15")
            left += w
        if not bool(trusted.loc[t]):                       # hatch the whole bar: do not rank it
            ax.add_patch(plt.Rectangle((0, i - 0.36), left, 0.72, fill=False,
                                       hatch="////", edgecolor="0.35", lw=0))
        ax.text(1.015, i, f"R²={cvr2.loc[t]:.2f}", ha="left", va="center", fontsize=7,
                color="0.25" if bool(trusted.loc[t]) else "0.6")

    ax.set_yticks(range(len(targets)))
    ax.set_yticklabels([pretty_label(t) for t in targets], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel("share of RF permutation importance (each bar sums to 1)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.025,
                 pad=0.09, label="signed Spearman ρ")
    fig.suptitle("Per-observable sensitivity — width = how much a parameter matters, "
                 "colour = which way it pushes\nhatched = CV-R² below the trust gate, ranking not "
                 "reportable", fontsize=9.5)
    return _save(fig, path)


def convergence(conv: pd.DataFrame, path, *, top_k: int = 3) -> Path:
    """ONE claim, two curves: at the batch size actually run, two independent halves of the
    design already rank the parameters the same way, so a second batch would not move it.

    Both curves are agreements on the same 0-1 scale on purpose -- a second y-axis would buy
    nothing and cost the reader the one comparison the figure exists to make."""
    apply_style()
    g = conv.groupby("batch_size")
    B = np.asarray(sorted(conv["batch_size"].unique()), dtype=float)
    rho, sd = g["rank_rho"].mean().to_numpy(), g["rank_rho"].std().to_numpy()
    top = g["top_same"].mean().to_numpy()

    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    ax.fill_between(B, rho - sd, rho + sd, color=PALETTE["dlc"], alpha=0.15, lw=0)
    ax.plot(B, rho, "-o", color=PALETTE["dlc"], ms=5.5, lw=2,
            label="whole ranking agrees (Spearman $\\rho$)")
    ax.plot(B, top, "-s", color=PALETTE["good"], ms=5, lw=2,
            label=f"same top-{top_k} drivers")

    lo = float(min(0.5, np.floor(min(top.min(), (rho - sd).min()) * 20) / 20))
    ax.axvline(B[-1], color=PALETTE["muted"], lw=1, ls=(0, (4, 3)), zorder=0)
    ax.annotate("batch used\nin this study", xy=(B[-1], 1.06), fontsize=7.5,
                color="#6b6b6b", ha="right", va="top",
                xytext=(-6, 0), textcoords="offset points")

    ax.set_xscale("log")
    ax.set_xticks(B)
    ax.set_xticklabels([f"{int(b)}" for b in B])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_ylim(lo, 1.07)
    ax.set_yticks(np.arange(np.ceil(lo * 10) / 10, 1.001, 0.1))
    ax.set_xlabel("simulations in the batch")
    ax.set_ylabel("agreement between two\nindependent halves")
    ax.set_title("The sensitivity ranking is reproducible at the sample size used", fontsize=10)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.18, lw=0.6)
    ax.set_axisbelow(True)
    return _save(fig, path)


def importance_heatmaps(imp: pd.DataFrame, path, *, gamma: float = 0.45) -> Path:
    """The two matrix views side by side: signed Spearman ρ | RF importance | CV-R² trust strip.
    Rows = observables, cols = parameters. The companion of importance_panel, which reads better
    per row; this one reads better DOWN a column ("does any observable see r_elong at all?").

    Both scales are fixed against the two ways this figure goes blind:

      ρ        symmetric about 0 and capped at max|ρ| rather than at 1, because ρ rarely leaves
               ±0.6 here and a ±1 scale renders everything pale. Zero stays white (diverging
               data needs a diverging map centred on 0) and the cap is printed on the bar, so a
               strong colour never silently means a different number between two figures.
      RF imp   viridis on a PowerNorm(gamma<1), not a linear scale. The importances sum to 1 per
               row and are strongly concentrated (one driver takes 0.5-0.9), so a linear ramp
               puts every remaining parameter in the bottom 10% of the colour range and the
               matrix reads as one bright cell per row on black. gamma≈0.45 is roughly a
               square-root stretch: it spends colour where the small values are without moving
               any of them out of order. The stretch is what buys the visibility; the colormap
               is free to be whichever one reads best.
    """
    apply_style()
    targets = list(dict.fromkeys(imp["target"]))
    params = list(dict.fromkeys(imp["param"]))
    rho = imp.pivot(index="target", columns="param", values="spearman_rho").reindex(index=targets, columns=params)
    imps = imp.pivot(index="target", columns="param", values="rf_importance").reindex(index=targets, columns=params)
    cvr2 = imp.groupby("target")["cv_r2"].first().reindex(targets)
    trusted = imp.groupby("target")["trusted"].first().reindex(targets)

    rmax = float(np.nanmax(np.abs(rho.values))) or 1.0
    imax = float(np.nanmax(imps.values)) or 1.0
    fig, ax = plt.subplots(1, 3, figsize=(3.0 + 0.42 * len(params) * 2, 1.4 + 0.42 * len(targets)),
                           gridspec_kw={"width_ratios": [len(params), len(params), 1]})
    im0 = ax[0].imshow(rho.values, cmap="RdBu_r", vmin=-rmax, vmax=rmax, aspect="auto")
    ax[0].set_title(f"signed Spearman ρ (direction)\nscale capped at ±{rmax:.2f}", fontsize=9)
    im1 = ax[1].imshow(imps.values, cmap="viridis", aspect="auto",
                       norm=matplotlib.colors.PowerNorm(gamma=gamma, vmin=0.0, vmax=imax))
    ax[1].set_title(f"RF importance (magnitude)\nγ={gamma} stretch, max={imax:.2f}", fontsize=9)
    for a, im in ((ax[0], im0), (ax[1], im1)):
        a.set_xticks(range(len(params))); a.set_xticklabels(params, rotation=90, fontsize=7.5)
        a.set_yticks(range(len(targets))); a.set_yticklabels([pretty_label(t) for t in targets], fontsize=8)
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
        for i, ok in enumerate(trusted.values):       # hatch untrusted rows
            if not bool(ok):
                a.add_patch(plt.Rectangle((-0.5, i - 0.5), len(params), 1, fill=False,
                                          hatch="////", edgecolor="0.9", lw=0))
    ax[2].imshow(cvr2.values.reshape(-1, 1), cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax[2].set_title("CV-R²\ntrust", fontsize=9)
    ax[2].set_xticks([]); ax[2].set_yticks(range(len(targets))); ax[2].set_yticklabels([])
    for i, v in enumerate(cvr2.values):
        ax[2].text(0, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                   color="white" if v > 0.5 else "black")
    fig.suptitle("Per-observable sensitivity, matrix view — high RF + low |ρ| = interaction · "
                 "hatched rows = untrusted", fontsize=10)
    return _save(fig, path)


def distance_sensitivity(imp: pd.DataFrame, path, *, labels=("DLC", "DLE")) -> Path:
    """What drives the FIT, and whether the two experiments want the same thing.

    One row per parameter, two markers: x = signed Spearman rho against that channel's distance
    (left of 0 = raising the parameter IMPROVES the fit), marker area ∝ RF permutation
    importance. A parameter whose two markers straddle 0 is pulled in OPPOSITE directions by the
    two experiments: that, and not the size of any single importance, is what decides whether a
    joint fit can exist at all. Such parameters are joined by a red span and named in bold.

    The companion of the Pareto front: the Pareto lives in distance space and shows THAT the
    trade-off exists, this lives in parameter space and shows WHICH knob carries it.
    """
    apply_style()
    chans = list(dict.fromkeys(imp["target"]))
    params = (imp.groupby("param")["rf_importance"].max().sort_values().index.tolist())
    piv_r = imp.pivot(index="param", columns="target", values="spearman_rho")
    piv_i = imp.pivot(index="param", columns="target", values="rf_importance")
    cols = {chans[0]: PALETTE["dlc"], chans[-1]: PALETTE["dle"]}

    fig, ax = plt.subplots(figsize=(6.6, 0.8 + 0.34 * len(params)))
    ax.axvline(0, color="0.35", lw=1, zorder=1)
    n_conf = 0
    for i, p in enumerate(params):
        rs = [float(piv_r.loc[p, c]) for c in chans]
        if min(rs) < 0 < max(rs) and min(abs(r) for r in rs) >= 0.08:   # opposite pull, both real
            n_conf += 1
            ax.plot([min(rs), max(rs)], [i, i], color=PALETTE["dle"], lw=2.2, alpha=0.35, zorder=2)
            ax.text(-1.06, i, p, ha="right", va="center", fontsize=8, fontweight="bold",
                    color=PALETTE["dle"])
        else:
            ax.text(-1.06, i, p, ha="right", va="center", fontsize=7.5, color="0.3")
        for c in chans:
            ax.scatter(float(piv_r.loc[p, c]), i, s=40 + 900 * float(piv_i.loc[p, c]),
                       color=cols[c], alpha=0.85, edgecolor="white", lw=0.6, zorder=3)

    for c, lab in zip(chans, labels):
        r2 = float(imp[imp["target"] == c]["cv_r2"].iloc[0])
        ax.scatter([], [], s=90, color=cols[c], label=f"{lab}   (forest CV-R² = {r2:.2f})")
    ax.set_yticks([]); ax.set_ylim(-0.8, len(params) - 0.2)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xlabel("signed Spearman ρ  (parameter vs log distance-to-WT)\n"
                  "← raising it improves the fit          worsens the fit →", fontsize=8)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9)
    ax.grid(axis="x", alpha=0.15)
    verdict = ("no parameter is pulled both ways: the two experiments are compatible"
               if n_conf == 0 else
               f"{n_conf} parameter(s) pulled BOTH WAYS — this is what a joint fit has to pay")
    fig.suptitle(f"What drives the fit — marker area = RF importance\n{verdict}", fontsize=9.5)
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# S2
# --------------------------------------------------------------------------- #

def noise_floor(panels: Mapping[str, Sequence[dict]], delta: Mapping[str, float], path) -> Path:
    """RESOLUTION only -- how finely can the best fits be ranked, NOT which fits pass. One row per
    top-k fit (best at the top): the bar is that same θ re-run and re-scored (its q05-q95 spread),
    the dot is the χ² we happened to observe. The grey band is the whole top-k observed span -- the
    difference we would have to resolve to name a single winner. When one re-run (Δ) is as wide as
    that entire span, the fits are statistically tied and 'the best θ' is just the luckiest roll.

    This figure has NO acceptance line and shades nothing as accepted: it gates nothing. Whether a
    sim reproduces the data is decided elsewhere (χ², the Pareto, the joint region); here we only
    ask whether two good fits can be told apart. The x-axis is cropped to the best-fit window for
    that reason -- the acceptance threshold is off-scale to the right and deliberately absent.
    """
    apply_style()
    chans = list(panels)
    fig, axes = plt.subplots(1, len(chans), squeeze=False,
                             figsize=(4.2 * len(chans), 1.1 + 0.18 * max(len(v) for v in panels.values())))
    for ax, ch in zip(axes[0], chans):
        fits = list(panels[ch])
        col = PALETTE["dlc"] if ch.upper().startswith("DLC") else PALETTE["dle"]
        obs = [f["observed"] for f in fits]
        lo_obs, hi_obs = min(obs), max(obs)
        # the span we are trying to resolve, and Δ = the width of a single re-run, drawn to scale
        ax.axvspan(lo_obs, hi_obs, color=PALETTE["muted"], alpha=0.28, zorder=0)
        for i, f in enumerate(fits):
            ax.plot([f["q05"], f["q95"]], [i, i], color=col, lw=3.0, alpha=0.5,
                    solid_capstyle="butt", zorder=3)
            ax.plot([f["observed"]], [i], "o", ms=4.0, color="k", zorder=4,
                    markeredgecolor="white", markeredgewidth=0.4)
        y_scale = len(fits) + 0.4                              # Δ reference bar just below the last row
        ax.plot([lo_obs, lo_obs + delta[ch]], [y_scale, y_scale], color="0.25", lw=2.4,
                solid_capstyle="butt", zorder=5, clip_on=False)
        ax.annotate(f"Δ = {delta[ch]:.3g} = re-run scatter (q05–q95, median of {len(fits)})",
                    xy=(lo_obs, y_scale), textcoords="offset points", xytext=(0, 4),
                    fontsize=7, color="0.25")
        tied = max(f["q05"] for f in fits) <= min(f["q95"] for f in fits)
        ax.set_yticks([]); ax.set_ylim(len(fits) + 1.0, -0.8)  # inverted: best fit on top, room for the Δ bar
        ax.set_xlim(0, 1.15 * max(f["q95"] for f in fits))
        ax.set_ylabel(f"the {len(fits)} best fits", fontsize=8)
        ax.set_xlabel("χ² to WT  (best-fit window; acceptance is off-scale →)", fontsize=8)
        span = hi_obs - lo_obs
        verdict = f"all {len(fits)} tied (span {span:.2g} < Δ {delta[ch]:.2g})" if tied else \
                  f"span {span:.2g} vs Δ {delta[ch]:.2g}"
        ax.set_title(f"{ch} — {verdict}", fontsize=9)
    axes[0][0].plot([], [], color=PALETTE["dlc"], lw=3.0, alpha=0.5, label="same θ, re-run (q05–q95)")
    axes[0][0].plot([], [], "ko", ms=4.0, label="χ² observed")
    axes[0][0].add_patch(plt.Rectangle((0, 0), 0, 0, color=PALETTE["muted"], alpha=0.28,
                                       label="top-k observed span"))
    fig.legend(fontsize=7, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Ranking resolution of the best fits — re-running the same θ moves its χ² by Δ, "
                 "so fits within Δ are tied\n(this is a precision limit, not an acceptance test — "
                 "nothing is accepted or rejected here)", fontsize=9.5)
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# S3
# --------------------------------------------------------------------------- #

def bestfit_overlay(sim_curves: Sequence[np.ndarray], exp: pd.DataFrame, path,
                    *, channel: str = "DLC") -> Path:
    """Top-N simulated curves (faint) over the WT curve (bold + error band). The peak match
    is read directly off this figure (no separate peak-time score needed)."""
    apply_style()
    col = PALETTE["dlc"] if channel.upper() == "DLC" else PALETTE["dle"]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for c in sim_curves:
        c = np.asarray(c, dtype=float)
        ax.plot(np.linspace(0, 1, c.size), c, color=col, alpha=0.25, lw=0.9)
    tf, m, sd = exp["time_frac"].to_numpy(float), exp["mean"].to_numpy(float), exp["sd"].to_numpy(float)
    ax.errorbar(tf, m, yerr=sd, color=PALETTE["wt"], lw=2.2, marker="o", ms=5,
                capsize=3, zorder=5, label="WT (experiment)")
    ax.set_xlabel("time (fraction of experiment)"); ax.set_ylabel(channel)
    ax.legend(loc="best")
    ax.set_title(f"Best-fitting simulated {channel} curves vs WT")
    return _save(fig, path)


def bestfit_grid(sim_curves: Sequence[np.ndarray], exp: pd.DataFrame, path,
                 *, channel: str = "DLC", labels=None, raw_curves=None, ncols: int = 4) -> Path:
    """Small-multiples: each top-k simulated curve on its OWN panel vs the WT, so each
    candidate fit can be judged individually (the overlay shows them all at once). If raw_curves
    is given, the un-smoothed curve is underlaid faintly, so the smoothing is visible and the bold
    curve is exactly what the chi^2 scored."""
    apply_style()
    col = PALETTE["dlc"] if channel.upper() == "DLC" else PALETTE["dle"]
    tf, m, sd = exp["time_frac"].to_numpy(float), exp["mean"].to_numpy(float), exp["sd"].to_numpy(float)
    n = len(sim_curves)
    ncols = max(1, min(ncols, n))
    nrows = -(-n // ncols)                                     # ceil
    fig, ax = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.0 * nrows),
                           squeeze=False, sharex=True, sharey=True)
    for i in range(nrows * ncols):
        a = ax[i // ncols][i % ncols]
        if i < n:
            if raw_curves is not None:                         # raw (un-smoothed) curve, faint underlay
                rc = np.asarray(raw_curves[i], dtype=float)
                a.plot(np.linspace(0, 1, rc.size), rc, color=col, lw=0.7, alpha=0.3)
            c = np.asarray(sim_curves[i], dtype=float)
            a.plot(np.linspace(0, 1, c.size), c, color=col, lw=1.0)   # scored curve (smoothed if k>0)
            a.errorbar(tf, m, yerr=sd, color=PALETTE["wt"], lw=1.1, marker="o", ms=2.5, capsize=2)
            if labels:
                a.set_title(labels[i], fontsize=6)
        else:
            a.axis("off")
    fig.suptitle(f"Top-{n} best {channel} fits — each simulated curve vs WT", fontsize=10)
    return _save(fig, path)


def preferences_slopegraph(rows, path, *, top_k: int = 15, strong: float = 0.15) -> Path:
    """Slopegraph: each parameter from its best-DLC-preferred value to its best-DLE-preferred
    value (0=min..1=max of the prior). Flat = the two channels agree; steep (red) = they pull it
    differently. The parameter-space companion to the Pareto (which lives in distance space)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 6))
    for r in rows:
        st = r["gap"] >= strong
        col = PALETTE["dle"] if st else "#cfcfcf"
        ax.plot([0, 1], [r["dlc_pos"], r["dle_pos"]], "-o", color=col, lw=2.6 if st else 1.0,
                ms=6, zorder=3 if st else 1, alpha=1.0 if st else 0.6)
        if st:
            ax.text(-0.03, r["dlc_pos"], r["param"], ha="right", va="center",
                    fontsize=10, color=col, fontweight="bold")
            ax.text(1.03, r["dle_pos"], f"{r['param']}  (Δ={r['gap']:.2f})", ha="left", va="center",
                    fontsize=10, color=col, fontweight="bold")
    n_conf = sum(1 for r in rows if r["gap"] >= strong)
    ax.set_xlim(-0.42, 1.6); ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["best DLC\nfits prefer", "best DLE\nfits prefer"], fontsize=11)
    ax.set_ylabel("parameter value  (position in prior range, 0=min  1=max)")
    ax.set_title("Do the best DLC and best DLE fits prefer the same parameters?\n"
                 f"flat = agree · steep red = pull apart   ({n_conf} axis(es) with Δ≥{strong}, top-{top_k} each)",
                 fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# S4 — the headline
# --------------------------------------------------------------------------- #

def pareto(df: pd.DataFrame, acc_dlc: float, acc_dle: float, acc_joint: float, path) -> Path:
    """DLC-vs-DLE chi^2 scatter (the full landscape): the Pareto front, the two per-channel
    acceptance lines, and the CALIBRATED joint line d_dlc + d_dle = chi2_{n_dlc+n_dle}. A sim
    left of BOTH dashed lines passes each experiment on its own; a sim below the solid diagonal
    is compatible with both AT ONCE (a real 95% joint test). The joint count is the headline."""
    apply_style()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(df["d_dlc"], df["d_dle"], s=6, color=PALETTE["muted"], alpha=0.45, label="all sims")
    if "is_pareto" in df.columns:
        fr = df[df["is_pareto"]].sort_values("d_dlc")
        ax.plot(fr["d_dlc"], fr["d_dle"], "-o", color=PALETTE["dle"], ms=5, lw=1.4,
                label=f"Pareto front (n={len(fr)})")
    n_box = int(((df["d_dlc"] <= acc_dlc) & (df["d_dle"] <= acc_dle)).sum())
    n_joint = int(((df["d_dlc"] + df["d_dle"]) <= acc_joint).sum())
    ax.axvline(acc_dlc, color=PALETTE["dlc"], ls="--", lw=1, label=f"DLC accepted, χ² ≤ {acc_dlc:.2f}")
    ax.axhline(acc_dle, color=PALETTE["accept"], ls="--", lw=1, label=f"DLE accepted, χ² ≤ {acc_dle:.2f}")
    xs = np.linspace(0.05, acc_joint - 0.05, 200)             # d_dlc + d_dle = acc_joint, a curve in log-log
    ax.plot(xs, acc_joint - xs, "-", color=PALETTE["wt"], lw=1.4,
            label=f"joint accepted, χ² sum ≤ {acc_joint:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("DLC χ² to WT"); ax.set_ylabel("DLE χ² to WT")
    ax.legend(loc="upper right", fontsize=7)
    verdict = ("no θ is compatible with both" if n_joint == 0
               else f"{n_joint} of {len(df)} θ are jointly compatible (χ² sum)")
    ax.set_title(f"DLC vs DLE — {verdict}")
    return _save(fig, path)


def joint_region(df: pd.DataFrame, acc_dlc: float, acc_dle: float, acc_joint: float,
                 n_dlc: int, n_dle: int, path) -> Path:
    """The good-fit corner in raw χ², with TWO statistically-defined regions and nothing arbitrary:

      box       each channel below its own χ²_{n,0.95}. Passing this means each experiment,
                taken on its own, cannot reject the model.
      joint     d_dlc + d_dle ≤ χ²_{n_dlc+n_dle,0.95} (the solid diagonal). The two assays are
                independent, so their χ² sum is χ²_{n_dlc+n_dle}: this is the calibrated "fits
                BOTH at once" region, with a real 95% false-positive rate. It is the headline.

    The box and the joint region are genuinely different: a θ can pass both channels separately
    yet spend too much χ² combined (below the box's outer corner but above the diagonal), and a
    θ excellent on one channel can sit inside the diagonal while just missing the other's line.

    A correct model does NOT sit at the origin: with n independent timepoints its expected χ² is
    n, so the target is the point (n_dlc, n_dle) -- marked. Fits scoring below it are landing
    inside their own error bars (a good roll, or a mildly conservative σ), not overfitting to 0.
    """
    apply_style()
    x = df["d_dlc"].to_numpy(float)
    y = df["d_dle"].to_numpy(float)
    in_box = (x <= acc_dlc) & (y <= acc_dle)
    in_joint = (x + y) <= acc_joint

    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    # per-channel box (marginal reference) + the calibrated joint triangle (the rule)
    ax.add_patch(plt.Rectangle((0, 0), acc_dlc, acc_dle, fill=False, edgecolor=PALETTE["dlc"],
                               ls="--", lw=1.3, label=f"each channel ≤ 95%  ·  n={int(in_box.sum())}"))
    ax.add_patch(mpatches.Polygon([(0, 0), (acc_joint, 0), (0, acc_joint)], closed=True,
                                  facecolor=PALETTE["accept"], alpha=0.14, lw=0))
    ax.plot([acc_joint, 0], [0, acc_joint], "-", color=PALETTE["accept"], lw=1.6,
            label=f"joint χ² ≤ {acc_joint:.2f}  ·  n={int(in_joint.sum())}")

    ax.scatter(x[~in_joint], y[~in_joint], s=8, color=PALETTE["muted"], alpha=0.4, label="all sims")
    ax.scatter(x[in_joint], y[in_joint], s=26, color=PALETTE["accept"], edgecolor="white", lw=0.3,
               zorder=5)
    if "is_pareto" in df.columns and bool(df["is_pareto"].any()):
        fr = df[df["is_pareto"]].sort_values("d_dlc")
        ax.plot(fr["d_dlc"], fr["d_dle"], "-o", color=PALETTE["dle"], ms=4, lw=1.4,
                label=f"Pareto front  ·  n={len(fr)}", zorder=4)

    ax.plot([n_dlc], [n_dle], marker="*", color=PALETTE["wt"], ms=13, zorder=6,
            markeredgecolor="white", markeredgewidth=0.8)
    ax.annotate(f"correct model\nE[χ²] = ({n_dlc}, {n_dle})", (n_dlc, n_dle),
                textcoords="offset points", xytext=(12, 12), fontsize=7.5, color=PALETTE["wt"], zorder=7,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))

    # zoom to hold the whole joint region; flag the rest so the crop reads as intentional
    cap = 1.15 * acc_joint
    n_beyond = int(((x > cap) | (y > cap)).sum())
    if n_beyond:
        ax.annotate(f"+{n_beyond} of {len(x)} sims beyond these axes  →",
                    xy=(0.98, 0.02), xycoords="axes fraction", ha="right", va="bottom",
                    fontsize=7, color="0.45", style="italic")
    ax.set_xlim(0, cap); ax.set_ylim(0, cap); ax.set_aspect("equal")
    ax.set_xlabel("DLC χ² to WT"); ax.set_ylabel("DLE χ² to WT")
    ax.grid(alpha=0.15)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
    ax.set_title(f"Joint fit — {int(in_joint.sum())} of {len(df)} θ jointly compatible "
                 f"(χ² sum ≤ {acc_joint:.1f})", fontsize=10)
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# S5
# --------------------------------------------------------------------------- #

def identifiability(entropy: pd.DataFrame, accepted: pd.DataFrame, prior: pd.DataFrame, path, *,
                    log_params: set, lo: Mapping[str, float], hi: Mapping[str, float],
                    concordance: float | None = None) -> Path:
    """MARGINALS — what the fit learned about each parameter ON ITS OWN (the COMBINATION view is
    sloppy_spectrum). Two linked panels tell one story: prior -> posterior.

    Left — uncertainty reduction. Per parameter, the prior 80% interval [q10,q90] (light) with the
      posterior 80% interval (bold) drawn over it, both on a shared 'position in prior range' axis
      so parameters on different scales are comparable. A bar that collapses toward its median = a
      parameter the data pinned; a bar that keeps the prior's full width = one left free. Colour =
      whether that shrinkage clears the finite-sample null (z <= -3, red), so noise-sized shrinkage
      is not oversold.
    Right — the same for the pinned parameters as densities: the ~uniform prior (grey) vs the
      posterior (red). The information gained is the posterior's peak; showing only the pinned few
      keeps it from bloating into a 14-panel grid.

    Why the z-score and not the raw entropy: the plug-in marginal entropy is biased DOWN at finite
    n, so an UNCONSTRAINED parameter already scores ~0.98 and a fixed threshold calls everything
    free (see sensitivity.abc_entropy). z is measured against a null that redraws the same n from
    the design, which removes exactly that bias and is comparable across parameters.
    """
    apply_style()
    e = entropy.sort_values("z").reset_index(drop=True)       # most-constrained (most negative z) first

    def npos(param, v):                                       # a raw value's position in its prior range
        return float(to_unit_scale(v, param, log_params, lo, hi))

    pinned = e[e["constrained"]]["param"].tolist()
    K = min(len(pinned), 6)
    nrows = max(K, 1)
    fig = plt.figure(figsize=(9.8, max(3.4, 0.8 + 0.40 * len(e))))
    gs = fig.add_gridspec(nrows, 2, width_ratios=[1.4, 1.0])
    axL = fig.add_subplot(gs[:, 0])
    for i, r in e.iterrows():
        p = r["param"]
        pq = sorted((npos(p, r["prior_q10"]), npos(p, r["prior_q90"])))
        oq = sorted((npos(p, r["post_q10"]), npos(p, r["post_q90"])))
        col = PALETTE["stiff"] if bool(r["constrained"]) else PALETTE["sloppy"]
        axL.plot(pq, [i, i], color="0.82", lw=6.5, solid_capstyle="butt", zorder=1)
        axL.plot(oq, [i, i], color=col, lw=6.5, solid_capstyle="butt", zorder=2)
        axL.plot([npos(p, r["post_median"])], [i], "o", ms=4.2, color="white",
                 markeredgecolor=col, markeredgewidth=1.3, zorder=3)
    axL.set_yticks(range(len(e))); axL.set_yticklabels(e["param"], fontsize=7.5)
    axL.set_ylim(len(e) - 0.5, -0.5); axL.set_xlim(-0.02, 1.02)
    axL.set_xlabel("position in prior range (0 = min, 1 = max)\n"
                   "light = prior 80% · bold = posterior 80% · dot = posterior median", fontsize=7.5)
    axL.set_title("Uncertainty reduction — prior → posterior", fontsize=9.5)
    axL.grid(axis="x", alpha=0.12)

    if pinned:
        bins = np.linspace(0, 1, 16)
        for j in range(K):
            p = pinned[j]
            ax = fig.add_subplot(gs[j, 1])
            pv = to_unit_scale(prior[p].to_numpy(float), p, log_params, lo, hi)
            av = to_unit_scale(accepted[p].to_numpy(float), p, log_params, lo, hi)
            ax.hist(pv, bins=bins, density=True, color="0.82", zorder=1,
                    label="prior" if j == 0 else None)
            ax.hist(av, bins=bins, density=True, color=PALETTE["stiff"], alpha=0.55, zorder=2,
                    label="posterior" if j == 0 else None)
            ax.set_yticks([]); ax.set_xlim(0, 1); ax.tick_params(labelsize=6)
            ax.set_title(f"pinned: {p}" if j == 0 else p, fontsize=7)
            ax.set_xticklabels([]) if j < K - 1 else ax.set_xlabel("position in prior range", fontsize=6.5)
            if j == 0:
                ax.legend(fontsize=6, loc="upper left", frameon=False, handlelength=1.0)
    else:
        ax = fig.add_subplot(gs[:, 1]); ax.axis("off")
        ax.text(0.5, 0.5, "no parameter pinned\n(z > −3 for all)", ha="center", va="center",
                fontsize=9, color="0.45")

    n_c = int(entropy["constrained"].sum())
    sub = (f" · agrees with the combination view (concordance ρ={concordance:.2f})"
           if concordance is not None else "")
    fig.suptitle(f"What the data learned: {n_c} of {len(entropy)} parameters pinned "
                 f"(n={int(e['n_accept'].iloc[0])} accepted){sub}", fontsize=10)
    return _save(fig, path)


def sloppy_spectrum(spec: Mapping, path) -> Path:
    """COMBINATIONS — which PARAMETER COMBINATIONS the fit constrains (the marginals in
    identifiability show single parameters; a fit can pin a sum while leaving each term free).
    PCA of the accepted ensemble in the shared [0,1] parameter cube; three linked panels.

    A — spectrum. Posterior variance per eigen-direction (small = stiff/constrained), with the
        PRIOR variance along each direction as the dashed reference: a direction sitting BELOW it
        is one the data actually shrank. The twin axis is the cumulative share of posterior
        variance, which climbs almost entirely over the last (sloppy) directions — the signature
        of a sloppy model. Condition number = how many decades separate the stiffest and sloppiest.
    B — loadings. Each eigenvector as a column (stiff -> sloppy), rows = parameters, colour = signed
        weight: this is the part the bare spectrum cannot show — WHICH combination each direction
        is. The stiffest column, spelled out in the title, is the combination the data pins hardest.
    C — projection. The accepted sims in the plane of their two FREEST (sloppiest) directions, with
        the parameter loadings as arrows: the shape of what the data could not resolve.
    """
    apply_style()
    w = np.asarray(spec["eigenvalues"], float)
    V = np.asarray(spec["vectors"], float)
    params = list(spec["params"])
    d = w.size
    x = np.arange(1, d + 1)
    fig = plt.figure(figsize=(11.0, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.15])
    axA = fig.add_subplot(gs[0, 0])
    axC = fig.add_subplot(gs[1, 0])
    axB = fig.add_subplot(gs[:, 1])

    # A — spectrum vs the prior baseline + cumulative variance
    yerr = np.clip(np.vstack([w - spec["eig_lo"], spec["eig_hi"] - w]), 0.0, None)
    axA.errorbar(x, w, yerr=yerr, fmt="-o", color=PALETTE["dle"], ms=4, capsize=2, zorder=3,
                 label="posterior variance")
    n_constrained = None
    pv = spec.get("prior_var")
    if pv is not None:
        pv = np.asarray(pv, float)
        axA.plot(x, pv, "--", color="0.4", lw=1.2, zorder=2, label="prior variance")
        axA.fill_between(x, w, pv, where=(w < pv), color=PALETTE["stiff"], alpha=0.14, zorder=1,
                         interpolate=True)   # the shrinkage gap: posterior below prior = constrained
        n_constrained = int((w < pv).sum())
    axA.set_yscale("log")
    axA.set_xlabel("eigen-direction  (1 = stiffest / most constrained)", fontsize=8)
    axA.set_ylabel("variance", fontsize=8)
    axA.legend(loc="upper left", fontsize=6.5, framealpha=0.85)
    vr = np.asarray(spec.get("var_ratio", w / max(w.sum(), 1e-12)), float)
    axA2 = axA.twinx()
    axA2.plot(x, np.cumsum(vr) * 100, color="0.55", lw=1.1, marker="s", ms=2.4, zorder=2)
    axA2.set_ylim(0, 105); axA2.set_ylabel("cumulative % of posterior variance", color="0.5", fontsize=7)
    axA2.tick_params(axis="y", labelsize=6, colors="0.5")
    ttl = f"Spectrum (cond={spec['condition']:.1f}"
    ttl += f", {n_constrained}/{d} below prior)" if n_constrained is not None else ")"
    axA.set_title(ttl, fontsize=9)

    # B — loadings heatmap (which combination each direction is)
    m = float(np.nanmax(np.abs(V))) or 1.0
    im = axB.imshow(V, cmap="RdBu_r", vmin=-m, vmax=m, aspect="auto")
    axB.set_xticks(range(d)); axB.set_xticklabels(range(1, d + 1), fontsize=7)
    axB.set_yticks(range(len(params))); axB.set_yticklabels(params, fontsize=7.5)
    axB.set_xlabel("eigen-direction  (1 = stiffest → sloppiest)", fontsize=8)
    axB.axvline(0.5, color="0.15", lw=1.0)                    # set the stiffest column apart
    fig.colorbar(im, ax=axB, fraction=0.045, pad=0.03, label="signed loading")
    v0 = V[:, 0]
    top = np.argsort(np.abs(v0))[::-1][:3]
    combo = "  ".join(f"{'+' if v0[k] >= 0 else '−'}{abs(v0[k]):.2f}·{params[k]}" for k in top)
    axB.set_title(f"Loadings — the pinned (stiffest) combination is\n{combo}", fontsize=8)

    # C — projection on the two sloppiest (freest) directions + loading arrows
    S = spec.get("scores")
    if S is not None and d >= 2:
        S = np.asarray(S, float)
        xi, yi = d - 1, d - 2                                 # sloppiest, 2nd sloppiest (largest variance)
        axC.scatter(S[:, xi], S[:, yi], s=8, color=PALETTE["muted"], alpha=0.5, zorder=1)
        span = 0.9 * max(np.ptp(S[:, xi]) or 1.0, np.ptp(S[:, yi]) or 1.0) / 2
        for k, p in enumerate(params):
            ax_, ay_ = V[k, xi], V[k, yi]
            if np.hypot(ax_, ay_) < 0.30:                     # label only the strong loadings
                continue
            axC.annotate("", xy=(ax_ * span, ay_ * span), xytext=(0, 0),
                         arrowprops=dict(arrowstyle="->", color=PALETTE["dle"], lw=1.3), zorder=3)
            axC.text(ax_ * span * 1.08, ay_ * span * 1.08, p, fontsize=6.5, color=PALETTE["dle"],
                     ha="center", va="center", zorder=4)
        axC.axhline(0, color="0.85", lw=0.8); axC.axvline(0, color="0.85", lw=0.8)
        axC.set_xlabel(f"sloppiest direction ({vr[xi] * 100:.0f}% of variance)", fontsize=8)
        axC.set_ylabel(f"2nd sloppiest ({vr[yi] * 100:.0f}%)", fontsize=8)
        axC.set_title("Accepted sims on their two freest directions", fontsize=9)
    else:
        axC.axis("off")

    fig.suptitle("Which parameter COMBINATIONS the data constrains "
                 "(the marginals' companion — a fit can pin a combination it leaves each term free in)",
                 fontsize=10)
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# 4C (calibrate)
# --------------------------------------------------------------------------- #

def fourc_overlay(exp_perc: np.ndarray, sim_perc: np.ndarray, chroms: Sequence[int],
                  intra_exp: float, intra_sim: float, path, *, tag: str = "4c2h",
                  dropped_mass: float = 0.0) -> Path:
    """Per-chromosome contact split: the best-fitting simulated profile (bars) over the WT
    experiment (bars), one timepoint. The DSB chromosome (intra) is highlighted, and the intra
    fraction — the mobility read-out — is annotated for both. The dropped mass is the share of the
    experimental signal on sequences the model does not carry (mitochondrion, 2-micron, the
    artificial cut-site constructs), removed before renormalising."""
    apply_style()
    chroms = list(chroms)
    x = np.arange(len(chroms))
    dsb = int(np.argmax(np.asarray(exp_perc)))  # DSB chromosome dominates the experimental cis signal
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(x - 0.2, exp_perc, width=0.4, color=PALETTE["wt"], label="WT (experiment)")
    ax.bar(x + 0.2, sim_perc, width=0.4, color=PALETTE["dlc"], label="best sim")
    ax.axvspan(dsb - 0.5, dsb + 0.5, color=PALETTE["good"], alpha=0.12, zorder=0)
    ax.set_xticks(x); ax.set_xticklabels([str(c) for c in chroms])
    ax.set_xlabel("chromosome"); ax.set_ylabel("contact fraction")
    ax.set_title(f"4C per-chromosome contact split — {tag}")
    ax.text(0.98, 0.95, f"intra: exp {intra_exp:.3f} · sim {intra_sim:.3f}\n"
                        f"dropped {dropped_mass * 100:.1f}% (non-model seqs)",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round", fc="white", ec="0.8"))
    ax.legend(loc="upper left", fontsize=7.5)
    return _save(fig, path)


def fourc_intra_hist(intra_values: np.ndarray, intra_exp: float, path, *, tag: str = "4c2h") -> Path:
    """Distribution of the simulated intra fraction across the whole batch, with the experimental
    target line: shows whether the design brackets the target (a calibratable knob) or sits wholly
    to one side (a systematic the mobility parameters cannot reach)."""
    apply_style()
    v = np.asarray(intra_values, dtype=float)
    v = v[np.isfinite(v)]
    fig, ax = plt.subplots(figsize=(5, 3.0))
    if v.size:
        ax.hist(v, bins=40, color=PALETTE["muted"], edgecolor="white")
    ax.axvline(intra_exp, color=PALETTE["dle"], lw=2.0, label=f"WT target {intra_exp:.3f}")
    ax.set_xlabel("simulated intra (DSB-chromosome) fraction"); ax.set_ylabel("sims")
    ax.set_title(f"Intra fraction across the batch — {tag}")
    ax.legend(loc="best", fontsize=8)
    return _save(fig, path)
