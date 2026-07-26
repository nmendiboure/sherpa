"""Posterior figures: what the calibration learned about the parameters.

Two independent views, kept in separate figures on purpose. The MARGINALS say which parameters the
data pinned on their own; the COMBINATION view (the ensemble's PCA) says which parameter
combinations it pinned, which a fit can do while leaving every term in the combination free.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sherpa.analysis.figures.style import (AXIS_PRIOR_POS, C, CMAP_PIN, SET_ORDER, TEXT_WIDTH,
                                           colorbar, log_params, new_figure, param_label, save,
                                           set_label, slug, tidy)
from sherpa.analysis.pipeline.sensitivity import to_unit_scale


def parameter_shrinkage(D, out) -> list[Path]:
    """Prior to posterior per parameter, on a shared position-in-the-prior-range axis so unrelated
    scales sit side by side. Light bar = prior 80%, bold = posterior 80%, dot = posterior median.

    Colour is whether the shrinkage clears the finite-sample null (z <= -3), not whether it looks
    large: the plug-in marginal entropy is biased down, so an untouched parameter already scores
    ~0.98 here and only the z-score against a null redrawn from the design separates a real
    constraint from that bias. Drawn on the strictest acceptance set that supports a posterior;
    constraint_map.pdf is the same question asked of every set.
    """
    ent = D.get("ent")
    if ent is None or not len(ent):
        return []
    logp, lo, hi = D["logp"], D["lo"], D["hi"]
    e = ent.sort_values("z").reset_index(drop=True)

    def pos(p, v):
        return float(to_unit_scale(v, p, logp, lo, hi))

    fig, ax, _ = new_figure(3.60, 4.30)
    for i, r in e.iterrows():
        p = r["param"]
        pq = sorted((pos(p, r["prior_q10"]), pos(p, r["prior_q90"])))
        oq = sorted((pos(p, r["post_q10"]), pos(p, r["post_q90"])))
        col = C["pinned"] if bool(r["constrained"]) else C["free"]
        ax.plot(pq, [i, i], color="#E8E8E8", lw=7.5, solid_capstyle="butt", zorder=1)
        ax.plot(oq, [i, i], color=col, lw=7.5, solid_capstyle="butt", zorder=2)
        ax.plot([pos(p, r["post_median"])], [i], "o", ms=4.0, color="white", mec=col, mew=1.3,
                zorder=3)
    ax.set_yticks(range(len(e)))
    ax.set_yticklabels([param_label(p) for p in e["param"]], fontsize=8.5)
    ax.set_ylim(len(e) - 0.5, -0.5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel(AXIS_PRIOR_POS, fontsize=9)
    ax.plot([], [], color="#E8E8E8", lw=5, label="tested range")
    ax.plot([], [], color=C["pinned"], lw=5, label="pinned ($z \\leq -3$)")
    ax.plot([], [], color=C["free"], lw=5, label="left free")
    ax.legend(loc="lower center", fontsize=8, bbox_to_anchor=(0.5, 1.002), ncol=3)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    tidy(ax, grid_axis="x")
    return [save(fig, out / "parameter_shrinkage.pdf")]


def constraint_map(D, out) -> list[Path]:
    """WHICH observable pins WHICH parameter. Rows = parameters, columns = acceptance sets (the
    four observables, then the combinations, then all), with the accepted count under each.

    A single acceptance set answers only "what did this survive". Read across a row instead and the
    question becomes which experiment carries the constraint, and what a combination adds over its
    members -- which is invisible from any one posterior, and is why the pinned set changes when
    the acceptance set does.

    COLOUR IS AN EFFECT SIZE, THE MARKER IS THE TEST, and they must not be conflated. z is a
    detection statistic that grows with the number of accepted sims, so on a z scale the set with
    5 000 accepted would out-colour the set with 36 whatever the constraints are, and the map would
    show sample size. The colour is the share of the null's entropy the posterior lost, 1 - H/Hnull,
    comparable across sets of wildly different size; the marker is still z <= -3. How much was lost
    and whether that much is distinguishable from noise are two questions and both belong here.
    """
    ents = D.get("ents")
    if not ents:
        return []
    tags = [t for t in SET_ORDER if t in ents and ents[t] is not None and len(ents[t])]
    if not tags:
        return []
    n_accept = D.get("n_accept") or {}
    params = list(ents[tags[-1]].sort_values("z")["param"])
    Z = np.column_stack([ents[t].set_index("param")["z"].reindex(params).to_numpy(float)
                         for t in tags])
    M = np.column_stack([(1.0 - ents[t].set_index("param")["norm_entropy"]
                          / ents[t].set_index("param")["null_med"]).reindex(params).to_numpy(float)
                         for t in tags])
    M = np.clip(M, 0.0, None)   # a posterior MORE uniform than its null is noise, not evidence
    fig, ax, cax = new_figure(3.90, 4.30, colorbar=True)
    im = ax.imshow(M, cmap=CMAP_PIN, aspect="auto", vmin=0.0, vmax=float(np.nanmax(M)) or 1.0)
    for i in range(len(params)):
        for j in range(len(tags)):
            if np.isfinite(Z[i, j]) and Z[i, j] <= -3.0:
                ax.plot(j, i, marker="o", ms=3.0, color="white", mec=C["exp"], mew=0.9, zorder=3)
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels([set_label(t) + (f"\nn={n_accept[t]}" if t in n_accept else "")
                        for t in tags], rotation=90, fontsize=8)
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels([param_label(p) for p in params], fontsize=8.5)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("0.75")
    ax.tick_params(length=0)
    colorbar(fig, im, ax, cax, "uncertainty removed  (0 = none)")
    ax.plot([], [], "o", ms=3.5, color="white", mec=C["exp"], mew=0.9,
            label="pinned ($z \\leq -3$)")
    ax.legend(loc="lower center", fontsize=8, bbox_to_anchor=(0.5, 1.002))
    return [save(fig, out / "constraint_map.pdf")]


def pinned_parameters(D, out) -> list[Path]:
    """Each pinned parameter on its OWN scale (log where it was sampled in log), prior against
    posterior. parameter_shrinkage says a parameter was constrained; these say to what value. One
    file per pinned parameter, named after it."""
    pinned = D.get("pinned")
    if not pinned:
        return []
    logp = D["logp"]
    made = []
    for k, d in enumerate(pinned):
        param = d["param"]
        pv, av = np.asarray(d["prior"], float), np.asarray(d["post"], float)
        use_log = param in logp and pv.min() > 0
        bins = (np.logspace(np.log10(pv.min()), np.log10(pv.max()), 14) if use_log
                else np.linspace(pv.min(), pv.max(), 14))
        fig, ax, _ = new_figure(2.60, 2.20)
        # share per bin, not a density: on log bins a density divides by the bin width, so the
        # narrow low-value bins tower over the rest and the figure shows the binning
        ax.hist(pv, bins=bins, weights=np.full(pv.size, 1.0 / pv.size), color="#DCDCDC", zorder=1,
                label="prior")
        ax.hist(av, bins=bins, weights=np.full(av.size, 1.0 / av.size), color=C["pinned"],
                alpha=0.70, zorder=2, label="posterior")
        if use_log:
            ax.set_xscale("log")
        ax.set_xlabel(param_label(param), fontsize=9)
        ax.set_ylabel("share of $\\theta$", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.legend(loc="upper left", fontsize=8, handlelength=1.0)
        made.append(save(fig, out / f"pinned_{slug(param)}.pdf"))
    return made


def sloppy_spectrum(D, out) -> list[Path]:
    """Which parameter COMBINATIONS the data constrained. PCA of the accepted ensemble in the
    shared [0,1] cube: posterior variance per eigen-direction against the variance the PRIOR design
    already carried there. A direction below the dashed line is one the data shrank; an eigenvalue
    alone has no such reference and cannot be read as constrained or free."""
    spec = D.get("spec")
    if spec is None:
        return []
    w = np.asarray(spec["eigenvalues"], float)
    x = np.arange(1, w.size + 1)
    yerr = np.clip(np.vstack([w - spec["eig_lo"], spec["eig_hi"] - w]), 0.0, None)
    fig, ax, _ = new_figure(3.60, 2.60)
    ax.errorbar(x, w, yerr=yerr, fmt="-o", color=C["dle"], ms=4, lw=1.6, capsize=2, zorder=3,
                label="posterior")
    pv = spec.get("prior_var")
    if pv is not None:
        pv = np.asarray(pv, float)
        ax.plot(x, pv, "--", color="0.45", lw=1.3, zorder=2, label="prior")
        ax.fill_between(x, w, pv, where=(w < pv), color=C["pinned"], alpha=0.13, zorder=1,
                        interpolate=True)
    ax.set_yscale("log")
    ax.set_xticks(x[::2])
    ax.set_xlabel("eigen-direction  (1 = stiffest)", fontsize=9)
    ax.set_ylabel("variance", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    tidy(ax, grid_axis="y")
    return [save(fig, out / "sloppy_spectrum.pdf")]


def eigenvector_loadings(D, out) -> list[Path]:
    """Each eigen-direction as a column of signed parameter weights: what a spectrum cannot show,
    WHICH combination each direction is. Column 1 is the one the data pins hardest.

    Columns whose eigenvector is NOT IDENTIFIED are hatched, and this is not a detail. An
    eigenvalue can be measured precisely while its eigenvector is free to rotate: that happens
    whenever a direction's variance is nearly tied with its neighbour's, which on this design is
    the entire sloppy end. Bootstrapping the ensemble, those columns come back no closer to the
    reference than two random directions would, so the loadings printed for them are one arbitrary
    choice among infinitely many. Without the hatching a reader has every reason to read column 14
    as a finding.
    """
    spec = D.get("spec")
    if spec is None:
        return []
    V = np.asarray(spec["vectors"], float)
    params = list(spec["params"])
    ident = np.asarray(spec.get("identified", np.ones(V.shape[1], bool)))
    m = float(np.nanmax(np.abs(V))) or 1.0
    fig, ax, cax = new_figure(TEXT_WIDTH, 3.30, colorbar=True)
    im = ax.imshow(V, cmap="RdBu_r", vmin=-m, vmax=m, aspect="auto")
    for j, ok in enumerate(ident):
        if not bool(ok):
            ax.add_patch(plt.Rectangle((j - 0.5, -0.5), 1, len(params), fill=False, hatch="////",
                                       edgecolor="0.45", lw=0))
    ax.set_xticks(range(V.shape[1]))
    ax.set_xticklabels(range(1, V.shape[1] + 1), fontsize=8)
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels([param_label(p) for p in params], fontsize=8)
    # the hatching note is printed only when something IS hatched, so the axis never points at
    # a convention the figure does not use
    note = ("\nhatched = eigenvector not identified, loadings not readable"
            if not bool(np.all(ident)) else "")
    ax.set_xlabel(f"eigen-direction  (1 = stiffest $\\rightarrow$ sloppiest){note}", fontsize=9)
    ax.tick_params(length=0)
    colorbar(fig, im, ax, cax, "signed loading")
    return [save(fig, out / "eigenvector_loadings.pdf")]


def accepted_stiff_plane(D, out) -> list[Path]:
    """The accepted ensemble in the plane of its two most CONSTRAINED directions, with the
    parameter loadings as arrows: the shape of what the data actually resolved.

    Deliberately the stiff end and not the sloppy one. The sloppiest directions are the
    unconstrained parameters by construction, so a sloppy projection repeats what
    constraint_map already says; worse, its eigenvalues are near-degenerate, so the plane it
    projects onto is not identified and the arrows are an arbitrary rotation (bootstrap |cos| at
    its 5th percentile falls to what two random directions score). The stiff plane is stable, and
    it shows the pinned combination as a real correlation in the cloud, which no other figure does.

    The bootstrap stability of each axis is printed on it, so the reader can see that this one is
    not the sloppy figure in disguise -- and so the figure polices itself on a batch where even
    the stiff end turns out to be shaky.
    """
    spec = D.get("spec")
    if spec is None:
        return []
    S = np.asarray(spec["scores"], float)
    V = np.asarray(spec["vectors"], float)
    params = list(spec["params"])
    stab = np.asarray(spec.get("vec_stability", np.full(V.shape[1], np.nan)), float)
    d = V.shape[1]
    xi, yi = 0, 1                                   # stiffest, 2nd stiffest
    # A parameter's loadings across ALL directions form a unit vector, so one spread evenly over
    # the d directions lands at sqrt(2/d) in any plane. That, and not a hand-picked number, is
    # where "this parameter prefers this plane" starts: below it an arrow is shorter than no
    # preference at all. The circle is drawn so the reader sees the reference rather than being
    # asked to trust a cut.
    floor = float(np.sqrt(2.0 / d))
    fig, ax, _ = new_figure(3.40, 3.10)
    ax.scatter(S[:, xi], S[:, yi], s=16, color=C["muted"], alpha=0.8, lw=0, zorder=1)
    span = 0.85 * max(np.ptp(S[:, xi]) or 1.0, np.ptp(S[:, yi]) or 1.0) / 2
    ax.add_patch(plt.Circle((0, 0), floor * span, fill=False, edgecolor="0.72", lw=0.9,
                            ls=(0, (3, 2)), zorder=2))
    ax.annotate("no preference", xy=(-floor * span * 0.71, -floor * span * 0.71),
                textcoords="offset points", xytext=(-2, -4), ha="right", va="top", fontsize=7.5,
                color="0.55", zorder=2)
    # EVERY parameter gets an arrow. Dropping the ones below the reference hides the difference
    # between a parameter sitting at 93% of it and one at 6%, which is most of what the plane has
    # to say: the eye needs the fan of short grey arrows to see that nothing else comes close.
    # Only the ones that clear the reference are coloured and named.
    lengths = np.hypot(V[:, xi], V[:, yi])
    n_above = int((lengths >= floor).sum())
    n_near = int(((lengths < floor) & (lengths >= 0.85 * floor)).sum())
    for k, p in enumerate(params):
        ax_, ay_ = V[k, xi], V[k, yi]
        above = lengths[k] >= floor
        ax.annotate("", xy=(ax_ * span, ay_ * span), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=C["dle"] if above else "#C9C9C9",
                                    lw=1.4 if above else 0.9),
                    zorder=3 if above else 2)
        if above:
            ax.text(ax_ * span * 1.10, ay_ * span * 1.10, param_label(p), fontsize=8.5,
                    color=C["dle"], ha="center", va="center", zorder=4)
    ax.axhline(0, color="0.88", lw=0.8, zorder=0)
    ax.axvline(0, color="0.88", lw=0.8, zorder=0)
    # The two eigen-directions are orthonormal, so the plane must be shown isotropically or the
    # reference circle becomes an ellipse and every angle in the plot lies. Square, symmetric
    # limits rather than a data-tight box, so equal aspect does not squeeze the axes to a sliver.
    lim = 1.08 * max(np.abs(S[:, [xi, yi]]).max(), floor * span,
                     max((np.hypot(V[k, xi], V[k, yi]) * span for k in range(d)), default=0.0))
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"stiffest direction   (stability {stab[xi]:.2f})", fontsize=9)
    ax.set_ylabel(f"2nd stiffest   (stability {stab[yi]:.2f})", fontsize=9)
    ax.annotate(f"{n_above} of {d} above the reference, {n_near} more within 10% of it",
                xy=(0.5, 1.005), xycoords="axes fraction", ha="center", va="bottom", fontsize=8,
                color="0.35")
    return [save(fig, out / "accepted_stiff_plane.pdf")]


def preference_dlc_vs_dle(D, out, *, strong: float = 0.15) -> list[Path]:
    """Do DLC and DLE, fitted SEPARATELY, prefer the same theta? Each parameter runs from its
    best-DLC-preferred value to its best-DLE-preferred one. Flat = they agree; steep = they pull it
    apart, and that is what a combination has to absorb."""
    rows = D.get("pref")
    if not rows:
        return []
    fig, ax, _ = new_figure(3.40, 3.10)
    for r in rows:
        st = r["gap"] >= strong
        col = C["dle"] if st else "#D8D8D8"
        ax.plot([0, 1], [r["dlc_pos"], r["dle_pos"]], "-o", color=col, lw=2.2 if st else 0.9,
                ms=4.5, zorder=3 if st else 1, alpha=1.0 if st else 0.7)
        if st:                              # named once, on the right: twice would only collide
            ax.text(1.05, r["dle_pos"], param_label(r["param"]), ha="left", va="center",
                    fontsize=8.5, color=col)
    ax.set_xlim(-0.12, 1.75)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["best DLC\nfits prefer", "best DLE\nfits prefer"], fontsize=8.5)
    ax.set_ylabel(AXIS_PRIOR_POS, fontsize=9)
    ax.tick_params(axis="x", length=0)
    tidy(ax, grid_axis="y")
    return [save(fig, out / "preference_dlc_vs_dle.pdf")]


FIGURES = [parameter_shrinkage, constraint_map, pinned_parameters, sloppy_spectrum,
           eigenvector_loadings, accepted_stiff_plane, preference_dlc_vs_dle]
