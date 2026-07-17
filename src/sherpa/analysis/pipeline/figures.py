"""The single presentation layer: ONE style, all the paper/PowerPoint-ready figures, and
NO analysis logic (every drawer receives already-computed tidy data and just draws it).

One figure = one claim, self-explanatory (title says what it shows, caption-free). Style is
applied via apply_style() inside each drawer (no import-time rcParams mutation). Drawers save
to the exact path given (PDF for the manuscript, PNG for slides) -- one file, no PDF+PNG spam.

  main_effects         (S1) model-free E[Y|level] curves + bootstrap band, grid targets x params
  importance_panel     (S1) stacked importance bars per observable, coloured by signed rho
  importance_heatmaps  (S1) the same numbers as a rho | importance | trust matrix (reads down a
                            column, where importance_panel reads across a row -- both are kept)
  distance_sensitivity (S2) what drives the FIT + which parameter the two experiments fight over
  noise_floor          (S3) each top-k fit re-run and re-scored; the tied region, best + Δ
  bestfit_overlay      (S3) top-N simulated curves vs the WT curve (+ its error band)
  pareto               (S4) DLC-vs-DLE chi^2 scatter, the two acceptance lines, the overlap count
  identifiability      (S5) per-parameter entropy z vs its null + the sloppy eigen-spectrum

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

from sherpa.analysis.pipeline.metrics import pretty_label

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

def noise_floor(panels: Mapping[str, Sequence[dict]], delta: Mapping[str, float],
                accept: Mapping[str, float], path) -> Path:
    """How finely can these fits be ranked? One row per top-k fit, best at the top: the bar is that
    same θ re-run and re-scored, the dot is the score we observed. Bars overlapping = tied."""
    apply_style()
    chans = list(panels)
    fig, axes = plt.subplots(1, len(chans), squeeze=False,
                             figsize=(4.2 * len(chans), 0.9 + 0.18 * max(len(v) for v in panels.values())))
    for ax, ch in zip(axes[0], chans):
        fits = list(panels[ch])
        col = PALETTE["dlc"] if ch.upper().startswith("DLC") else PALETTE["dle"]
        ax.axvspan(0, accept[ch], color=PALETTE["accept"], alpha=0.13, zorder=0)
        ax.axvline(accept[ch], color=PALETTE["accept"], ls="--", lw=1.4, zorder=2)
        for i, f in enumerate(fits):
            ax.plot([f["q05"], f["q95"]], [i, i], color=col, lw=3.0, alpha=0.5,
                    solid_capstyle="butt", zorder=3)
            ax.plot([f["observed"]], [i], "o", ms=4.0, color="k", zorder=4,
                    markeredgecolor="white", markeredgewidth=0.4)
        tied = max(f["q05"] for f in fits) <= min(f["q95"] for f in fits)
        ax.set_yticks([]); ax.invert_yaxis(); ax.set_xlim(left=0)
        ax.set_ylabel(f"the {len(fits)} best fits", fontsize=8)
        ax.set_xlabel("χ² to WT", fontsize=8)
        ax.set_title(f"{ch} — all {len(fits)} are tied" if tied else ch, fontsize=9)
        ax.annotate(f"Δ = {delta[ch]:.3g}", xy=(0.97, 0.06), xycoords="axes fraction",
                    ha="right", va="bottom", fontsize=7.5, color="0.3")
    axes[0][0].plot([], [], color=PALETTE["dlc"], lw=3.0, alpha=0.5, label="same θ, re-run")
    axes[0][0].plot([], [], "ko", ms=4.0, label="χ² observed")
    axes[0][0].plot([], [], color=PALETTE["accept"], ls="--", lw=1.4, label="accepted (χ² of a correct model)")
    fig.legend(fontsize=7, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Re-running the same θ moves its χ² by Δ. Closer than Δ = tied.", fontsize=9.5)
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

def pareto(df: pd.DataFrame, acc_dlc: float, acc_dle: float, path, *, radius: float = 2 ** 0.5) -> Path:
    """DLC-vs-DLE chi^2 scatter: the Pareto front, the two acceptance lines, and the box where a
    sim is compatible with BOTH experiments. That overlap count is the headline."""
    apply_style()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(df["d_dlc"], df["d_dle"], s=6, color=PALETTE["muted"], alpha=0.45, label="all sims")
    if "is_pareto" in df.columns:
        fr = df[df["is_pareto"]].sort_values("d_dlc")
        ax.plot(fr["d_dlc"], fr["d_dle"], "-o", color=PALETTE["dle"], ms=5, lw=1.4,
                label=f"Pareto front (n={len(fr)})")
    n_box = int(((df["d_dlc"] <= acc_dlc) & (df["d_dle"] <= acc_dle)).sum())
    ax.axvline(acc_dlc, color=PALETTE["dlc"], ls="--", lw=1, label=f"DLC accepted, χ² ≤ {acc_dlc:.2f}")
    ax.axhline(acc_dle, color=PALETTE["accept"], ls="--", lw=1, label=f"DLE accepted, χ² ≤ {acc_dle:.2f}")
    ax.add_patch(plt.Rectangle((0, 0), acc_dlc, acc_dle, color=PALETTE["accept"], alpha=0.10))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("DLC χ² to WT"); ax.set_ylabel("DLE χ² to WT")
    ax.legend(loc="upper right", fontsize=7)
    verdict = ("no θ is compatible with both" if n_box == 0
               else f"{n_box} of {len(df)} θ are compatible with both")
    ax.set_title(f"DLC vs DLE — {verdict}")
    return _save(fig, path)


def good_region(df: pd.DataFrame, acc_dlc: float, acc_dle: float, radius: float, path) -> Path:
    """Same scatter, each channel rescaled by its own acceptance so the two are comparable: 1 = the
    threshold. The unit square is "compatible with both" (the rule); the quarter-disc is a tolerant
    ball around a perfect joint fit (illustrative). Equal-aspect so the disc reads as a ball."""
    apply_style()
    r = float(radius)
    x = df["d_dlc"].to_numpy(float) / acc_dlc
    y = df["d_dle"].to_numpy(float) / acc_dle
    in_box = (x <= 1) & (y <= 1)
    in_good = (x ** 2 + y ** 2) <= r ** 2
    r_note = " (≈√2)" if abs(r - 2.0 ** 0.5) < 0.05 else ""   # r >= √2 encloses the unit box

    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    # tolerant ball (quarter disc) + the acceptance box
    ax.add_patch(mpatches.Wedge((0, 0), r, 0, 90, facecolor=PALETTE["good"], alpha=0.10, lw=0))
    ax.add_patch(mpatches.Wedge((0, 0), r, 0, 90, fill=False, edgecolor=PALETTE["good"], ls="--", lw=1.4,
                                label=f"good region  r={r:g}{r_note}  ·  n={int(in_good.sum())}"))
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=PALETTE["accept"], alpha=0.16))
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=PALETTE["accept"], ls="--", lw=1.4,
                               label=f"compatible with both  ·  n={int(in_box.sum())}"))

    ax.scatter(x[~in_good], y[~in_good], s=8, color=PALETTE["muted"], alpha=0.4, label="all sims")
    ax.scatter(x[in_good & ~in_box], y[in_good & ~in_box], s=22, color=PALETTE["good"],
               edgecolor="white", lw=0.3, zorder=4)
    if in_box.any():
        ax.scatter(x[in_box], y[in_box], s=26, color=PALETTE["accept"], edgecolor="white", lw=0.3, zorder=5)

    if "is_pareto" in df.columns and bool(df["is_pareto"].any()):
        fr = df[df["is_pareto"]].assign(nx=lambda t: t["d_dlc"] / acc_dlc,
                                        ny=lambda t: t["d_dle"] / acc_dle).sort_values("nx")
        ax.plot(fr["nx"], fr["ny"], "-o", color=PALETTE["dle"], ms=4, lw=1.4,
                label=f"Pareto front  ·  n={len(fr)}", zorder=3)

    ax.plot([0], [0], marker="*", color=PALETTE["wt"], ms=14, zorder=6)
    ax.annotate("perfect fit", (0, 0), textcoords="offset points", xytext=(8, 6), fontsize=8)

    # zoom on the good-fit corner; flag the rest so the crop reads as intentional, not truncated
    cap = max(1.4 * r, 3.0)
    n_beyond = int(((x > cap) | (y > cap)).sum())
    if n_beyond:
        ax.annotate(f"+{n_beyond} of {len(x)} sims beyond these axes  →",
                    xy=(0.98, 0.02), xycoords="axes fraction", ha="right", va="bottom",
                    fontsize=7, color="0.45", style="italic")
    ax.set_xlim(0, cap); ax.set_ylim(0, cap); ax.set_aspect("equal")
    ax.set_xlabel("DLC χ² / its acceptance"); ax.set_ylabel("DLE χ² / its acceptance")
    ax.grid(alpha=0.15)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
    ax.set_title(f"Joint fit — {int(in_box.sum())} compatible with both · "
                 f"{int(in_good.sum())} in the ball · {len(df)} sims", fontsize=10)
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# S5
# --------------------------------------------------------------------------- #

def identifiability(entropy: pd.DataFrame, spectrum, path, *, concordance: float | None = None) -> Path:
    """Two agreeing diagnostics: per-parameter marginal entropy READ AGAINST ITS NULL, and the
    PCA eigen-spectrum of the accepted ensemble (small=stiff). NOT the same object -> agreement
    (concordance) is the honest, stronger claim.

    The left panel plots the entropy z-score, not the raw entropy, and this matters. The raw
    normalised entropy cannot reach 0 at finite n: with n accepted sims over k levels an
    UNCONSTRAINED parameter already scores ~1 - (k-1)/(2n log k), which on a real posterior
    (n≈180, k≈21) is ~0.98. Plotted raw against a 0..1 axis with a threshold at 0.5, every
    parameter looks free and the figure says "the data constrain nothing" no matter what the
    data did. The z-score against a null built by drawing n sims at random from the design
    removes exactly that bias, and is comparable across parameters with different k. The grey
    band is where an unconstrained parameter lives.
    """
    apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.6))
    e = entropy.sort_values("z")
    colors = [PALETTE["stiff"] if c else PALETTE["sloppy"] for c in e["constrained"]]
    # grey = everything the null can explain, i.e. all of z > -3 (z is standardised, so an
    # unconstrained parameter sits at z ~ 0 by construction, whichever side of it it lands).
    right = max(3.0, float(e["z"].max()) + 1.0)
    ax[0].set_xlim(min(float(e["z"].min()) * 1.08, -4.0), right)
    ax[0].axvspan(-3, right, color="0.88", alpha=0.9, zorder=0)
    ax[0].barh(range(len(e)), e["z"], color=colors, zorder=2)
    ax[0].axvline(-3, color="0.35", ls=":", lw=1.2, zorder=3)
    ax[0].set_yticks(range(len(e))); ax[0].set_yticklabels(e["param"], fontsize=7)
    ax[0].set_xlabel("entropy z vs the finite-sample null\n"
                     "(grey = what an UNCONSTRAINED parameter scores · z ≤ −3 = the data pin it)",
                     fontsize=7.5)
    ax[0].set_title(f"ABC marginal identifiability  (n={int(e['n_accept'].iloc[0])} accepted)")
    if spectrum is not None:
        w = np.asarray(spectrum["eigenvalues"], float)
        x = np.arange(1, w.size + 1)
        # The point-estimate eigenvalue can fall outside its bootstrap [5,95] band (common for the
        # smallest/stiffest direction), which would make an asymmetric yerr go negative -> clip the
        # bar LENGTHS at 0 (the cap then rests on the point on that side).
        yerr = np.clip(np.vstack([w - spectrum["eig_lo"], spectrum["eig_hi"] - w]), 0.0, None)
        ax[1].errorbar(x, w, yerr=yerr, fmt="-o", color=PALETTE["dle"], ms=4, capsize=2)
        ax[1].set_yscale("log")
        ax[1].set_xlabel("eigen-direction (small = stiff/constrained)")
        ax[1].set_ylabel("eigenvalue (variance)")
        ax[1].set_title(f"Sloppy spectrum (cond={spectrum['condition']:.1f})")
    n_c = int(entropy["constrained"].sum())
    sub = "two independent diagnostics" + (f" — concordance ρ={concordance:.2f}" if concordance is not None else "")
    fig.suptitle(f"What the data constrains: {n_c} of {len(entropy)} parameters pinned · {sub}",
                 fontsize=10)
    return _save(fig, path)
