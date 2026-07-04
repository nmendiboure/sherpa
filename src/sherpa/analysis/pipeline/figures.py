"""The single presentation layer: ONE style, all the paper/PowerPoint-ready figures, and
NO analysis logic (every drawer receives already-computed tidy data and just draws it).

One figure = one claim, self-explanatory (title says what it shows, caption-free). Style is
applied via apply_style() inside each drawer (no import-time rcParams mutation). Drawers save
to the exact path given (PDF for the manuscript, PNG for slides) -- one file, no PDF+PNG spam.

  main_effects     (S1) model-free E[Y|level] curves + bootstrap band, grid targets x params
  importance_panel (S1) signed Spearman rho | RF importance | CV-R2 trust strip
  noise_floor      (S2) per channel: the replicate-noise band vs the observed best fit
  bestfit_overlay  (S3) top-N simulated curves vs the WT curve (+ its error band)
  pareto           (S4) DLC-vs-DLE scatter, the two noise-floor boxes, the overlap count
  identifiability  (S5) per-parameter entropy (stiff..sloppy) + the sloppy eigen-spectrum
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


def importance_panel(imp: pd.DataFrame, path) -> Path:
    """Three panels: signed Spearman rho | RF permutation importance | CV-R2 trust strip.
    Rows = metrics, cols = parameters. Untrusted rows (CV-R2 < gate) are hatched out."""
    apply_style()
    targets = list(dict.fromkeys(imp["target"]))
    params = list(dict.fromkeys(imp["param"]))
    rho = imp.pivot(index="target", columns="param", values="spearman_rho").reindex(index=targets, columns=params)
    imps = imp.pivot(index="target", columns="param", values="rf_importance").reindex(index=targets, columns=params)
    cvr2 = imp.groupby("target")["cv_r2"].first().reindex(targets)
    trusted = imp.groupby("target")["trusted"].first().reindex(targets)

    fig, ax = plt.subplots(1, 3, figsize=(2.2 + 0.45 * len(params) * 2, 1.0 + 0.4 * len(targets)),
                           gridspec_kw={"width_ratios": [len(params), len(params), 1]})
    im0 = ax[0].imshow(rho.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax[0].set_title("signed Spearman ρ (direction)")
    im1 = ax[1].imshow(imps.values, cmap="viridis", vmin=0, aspect="auto")
    ax[1].set_title("RF importance (magnitude)")
    for a, im in ((ax[0], im0), (ax[1], im1)):
        a.set_xticks(range(len(params))); a.set_xticklabels(params, rotation=90, fontsize=8)
        a.set_yticks(range(len(targets))); a.set_yticklabels([pretty_label(t) for t in targets], fontsize=9)
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
        for i, ok in enumerate(trusted.values):       # hatch untrusted rows
            if not bool(ok):
                a.add_patch(plt.Rectangle((-0.5, i - 0.5), len(params), 1, fill=False,
                                          hatch="////", edgecolor="0.4", lw=0))
    ax[2].imshow(cvr2.values.reshape(-1, 1), cmap="Greens", vmin=0, vmax=1, aspect="auto")
    ax[2].set_title("CV-R² trust")
    ax[2].set_xticks([]); ax[2].set_yticks(range(len(targets))); ax[2].set_yticklabels([])
    for i, v in enumerate(cvr2.values):
        ax[2].text(0, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                   color="white" if v > 0.5 else "black")
    fig.suptitle("Per-observable sensitivity: high RF + low |ρ| = interaction; greyed rows = untrusted", fontsize=10)
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# S2
# --------------------------------------------------------------------------- #

def noise_floor(panels: Mapping[str, dict], path, *, quantile: float = 0.95) -> Path:
    """One histogram per channel: the distribution of distance-to-WT when the SAME best-fit θ
    is RE-ROLLED (the model is random — re-running it lands at slightly different distances).
    The black line = the observed best fit; the dashed line = the floor (high quantile of the
    re-rolls). A fit to the LEFT of the floor is indistinguishable from a perfect one. If the
    best fit sits at the left edge, it was a lucky draw (winner's curse)."""
    apply_style()
    chans = list(panels)
    fig, axes = plt.subplots(1, len(chans), figsize=(4.3 * len(chans), 3.1), squeeze=False)
    for ax, ch in zip(axes[0], chans):
        p = panels[ch]
        s = np.asarray(p["samples"], dtype=float)
        col = PALETTE["dlc"] if ch.upper().startswith("DLC") else PALETTE["dle"]
        ax.hist(s, bins=30, color=col, alpha=0.5, edgecolor="white")
        ax.axvline(p["observed"], color="k", lw=2, label=f"best fit = {p['observed']:.3f}")
        ax.axvline(p["floor"], color=col, ls="--", lw=2,
                   label=f"floor (q{int(quantile * 100)}) = {p['floor']:.3f}")
        ax.set_title(ch)
        ax.set_xlabel("distance to WT when the same θ is re-rolled")
        ax.set_ylabel("count")
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Noise floor — spread of the distance when the SAME θ is re-run.  "
                 "Left of the floor = as good as a perfect fit.\n"
                 "(bootstrap on the cells: a conservative lower bound; assumes cells are independent)",
                 fontsize=9)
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

def pareto(df: pd.DataFrame, floor_dlc: float, floor_dle: float, path, *, radius: float = 2 ** 0.5) -> Path:
    """DLC-vs-DLE distance scatter with the Pareto front, the two noise-floor lines, the
    joint-acceptance box, and the good-region boundary (a ball in noise-floor units = a
    quarter-ellipse in raw units). The overlap count (sims inside BOTH floors) is the headline."""
    apply_style()
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(df["d_dlc"], df["d_dle"], s=6, color=PALETTE["muted"], alpha=0.45, label="all sims")
    if "is_pareto" in df.columns:
        fr = df[df["is_pareto"]].sort_values("d_dlc")
        ax.plot(fr["d_dlc"], fr["d_dle"], "-o", color=PALETTE["dle"], ms=5, lw=1.4,
                label=f"Pareto front (n={len(fr)})")
    n_box = int(((df["d_dlc"] <= floor_dlc) & (df["d_dle"] <= floor_dle)).sum())
    ax.axvline(floor_dlc, color=PALETTE["dlc"], ls="--", lw=1, label=f"DLC floor={floor_dlc:.2f}")
    ax.axhline(floor_dle, color=PALETTE["accept"], ls="--", lw=1, label=f"DLE floor={floor_dle:.2f}")
    ax.add_patch(plt.Rectangle((0, 0), floor_dlc, floor_dle, color=PALETTE["accept"], alpha=0.10))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("DLC distance to WT"); ax.set_ylabel("DLE distance to WT")
    ax.legend(loc="upper right", fontsize=7)
    verdict = "no θ fits both within noise" if n_box == 0 else f"{n_box} θ fit both within noise"
    ax.set_title(f"DLC vs DLE — {verdict}  ({n_box} in the joint box of {len(df)})")
    return _save(fig, path)


def good_region(df: pd.DataFrame, floor_dlc: float, floor_dle: float, radius: float, path) -> Path:
    """Pedagogical DLC-vs-DLE view in NOISE-FLOOR UNITS (each distance / its own floor): the
    perfect joint fit is the origin, the noise floor is the unit square, and the 'good simulations'
    are the quarter-disc of the given radius (Euclidean distance to the perfect fit). Three objects,
    three shapes: Pareto front (line, the boundary), noise-floor box (square, strict), good region
    (disc, tolerant). Linear & equal-aspect so the disc reads as a real ball."""
    apply_style()
    r = float(radius)
    x = df["d_dlc"].to_numpy(float) / floor_dlc
    y = df["d_dle"].to_numpy(float) / floor_dle
    in_box = (x <= 1) & (y <= 1)
    in_good = (x ** 2 + y ** 2) <= r ** 2
    r_note = " (≈√2)" if abs(r - 2.0 ** 0.5) < 0.05 else ""   # r >= √2 encloses the unit box

    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    # good-region ball (quarter disc) + within-noise unit box
    ax.add_patch(mpatches.Wedge((0, 0), r, 0, 90, facecolor=PALETTE["good"], alpha=0.10, lw=0))
    ax.add_patch(mpatches.Wedge((0, 0), r, 0, 90, fill=False, edgecolor=PALETTE["good"], ls="--", lw=1.4,
                                label=f"good region  r={r:g}{r_note}  ·  n={int(in_good.sum())}"))
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor=PALETTE["accept"], alpha=0.16))
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor=PALETTE["accept"], ls="--", lw=1.4,
                               label=f"within noise, both  ·  n={int(in_box.sum())}"))

    ax.scatter(x[~in_good], y[~in_good], s=8, color=PALETTE["muted"], alpha=0.4, label="all sims")
    ax.scatter(x[in_good & ~in_box], y[in_good & ~in_box], s=22, color=PALETTE["good"],
               edgecolor="white", lw=0.3, zorder=4)
    if in_box.any():
        ax.scatter(x[in_box], y[in_box], s=26, color=PALETTE["accept"], edgecolor="white", lw=0.3, zorder=5)

    if "is_pareto" in df.columns and bool(df["is_pareto"].any()):
        fr = df[df["is_pareto"]].assign(nx=lambda t: t["d_dlc"] / floor_dlc,
                                        ny=lambda t: t["d_dle"] / floor_dle).sort_values("nx")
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
    ax.set_xlabel("DLC distance (noise-floor units)"); ax.set_ylabel("DLE distance (noise-floor units)")
    ax.grid(alpha=0.15)
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
    ax.set_title(f"Joint fit in noise-floor units — {int(in_box.sum())} within the noise · "
                 f"{int(in_good.sum())} in the ball · {len(df)} sims", fontsize=10)
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# S5
# --------------------------------------------------------------------------- #

def identifiability(entropy: pd.DataFrame, spectrum, path, *, concordance: float | None = None) -> Path:
    """Two agreeing diagnostics: per-parameter marginal entropy (stiff..sloppy) and the PCA
    eigen-spectrum of the accepted ensemble (small=stiff). NOT the same object -> agreement
    (concordance) is the honest, stronger claim."""
    apply_style()
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    e = entropy.sort_values("norm_entropy")
    colors = [PALETTE["stiff"] if v < 0.5 else PALETTE["sloppy"] for v in e["norm_entropy"]]
    ax[0].barh(range(len(e)), e["norm_entropy"], color=colors)
    ax[0].set_yticks(range(len(e))); ax[0].set_yticklabels(e["param"], fontsize=7)
    ax[0].axvline(0.5, color="0.5", ls=":", lw=1)
    ax[0].set_xlabel("normalised entropy   (0 = constrained · 1 = free)")
    ax[0].set_title("ABC marginal identifiability")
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
    sub = "two independent diagnostics" + (f" — concordance ρ={concordance:.2f}" if concordance is not None else "")
    fig.suptitle(f"What the data constrains: {sub}", fontsize=10)
    return _save(fig, path)
