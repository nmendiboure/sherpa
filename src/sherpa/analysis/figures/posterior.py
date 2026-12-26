"""The figures of the parameters that fit: their ranges, the directions the data constrain."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sherpa.analysis.figures.style import (
    AXIS_PRIOR_POS,
    CMAP_PIN,
    TEXT_WIDTH,
    C,
    colorbar,
    new_figure,
    param_label,
    save,
    set_label,
    tidy,
)


def parameter_shrinkage(D, out) -> list[Path]:
    """The range of each parameter: tested (light bar, 80 % of the design), accepted (bold bar, 80 % of the
    accepted sets) and the median accepted value. Coloured: narrower than chance (z <= -3)."""
    ent = D.get("ent")
    if ent is None:
        return []
    pos, e = D["scale"], ent.sort_values("z").reset_index(drop=True)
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
    """Which experiment constrains which parameter: one column per group of accepted sets. The colour is the
    share of the entropy that the data removed, comparable between groups of any size; the marker
    says that it is more than chance (z <= -3)."""
    ents = D.get("ents")
    if not ents:
        return []
    tags = list(ents)
    params = list(ents[tags[-1]].sort_values("z")["param"])
    tables = [ents[t].set_index("param").reindex(params) for t in tags]
    Z = np.column_stack([t["z"].to_numpy(float) for t in tables])
    M = np.column_stack([(1.0 - t["norm_entropy"] / t["null_med"]).to_numpy(float) for t in tables])
    M = np.clip(M, 0.0, None)
    fig, ax, cax = new_figure(3.90, 4.30, colorbar=True)
    im = ax.imshow(M, cmap=CMAP_PIN, aspect="auto", vmin=0.0, vmax=float(np.nanmax(M)) or 1.0)
    for i in range(len(params)):
        for j in range(len(tags)):
            if Z[i, j] <= -3.0:
                ax.plot(j, i, marker="o", ms=3.0, color="white", mec=C["exp"], mew=0.9, zorder=3)
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels([f"{set_label(t)}\nn={ents[t]['n_accept'].iloc[0]}" for t in tags], rotation=90, fontsize=8)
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
    """The tested and the accepted values of each constrained parameter, on its own scale. One file each."""
    made = []
    for param, (pv, av) in D.get("pinned", {}).items():
        use_log = D["scale"].log(param)
        bins = (np.logspace(np.log10(pv.min()), np.log10(pv.max()), 14) if use_log
                else np.linspace(pv.min(), pv.max(), 14))
        fig, ax, _ = new_figure(2.60, 2.20)
        # the share of the sets in each bin, not their density: the bins of a log axis differ in width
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
        made.append(save(fig, out / f"pinned_{param}.pdf"))
    return made


def sloppy_spectrum(D, out) -> list[Path]:
    """The variance of the accepted sets along each principal direction (pipeline/posterior.py), against that
    of the design. Below the dashed line, the data constrain that combination of parameters."""
    spec = D.get("spec")
    if spec is None:
        return []
    w = spec["eigenvalues"]
    x = np.arange(1, w.size + 1)
    yerr = np.clip(np.vstack([w - spec["eig_lo"], spec["eig_hi"] - w]), 0.0, None)
    fig, ax, _ = new_figure(3.60, 2.60)
    ax.errorbar(x, w, yerr=yerr, fmt="-o", color=C["dle"], ms=4, lw=1.6, capsize=2, zorder=3,
                label="posterior")
    prior = spec["prior_var"]
    ax.plot(x, prior, "--", color="0.45", lw=1.3, zorder=2, label="prior")
    ax.fill_between(x, w, prior, where=(w < prior), color=C["pinned"], alpha=0.13, zorder=1, interpolate=True)
    ax.set_yscale("log")
    ax.set_xticks(x[::2])
    ax.set_xlabel("eigen-direction  (1 = stiffest)", fontsize=9)
    ax.set_ylabel("variance", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    tidy(ax, grid_axis="y")
    return [save(fig, out / "sloppy_spectrum.pdf")]


def eigenvector_loadings(D, out) -> list[Path]:
    """The weight of each parameter in each principal direction. Hatched: the direction changes from one
    bootstrap to the next, its weights mean nothing."""
    spec = D.get("spec")
    if spec is None:
        return []
    V, params, ident = spec["vectors"], spec["params"], spec["identified"]
    m = float(np.abs(V).max())
    fig, ax, cax = new_figure(TEXT_WIDTH, 3.30, colorbar=True)
    im = ax.imshow(V, cmap="RdBu_r", vmin=-m, vmax=m, aspect="auto")
    for j, ok in enumerate(ident):
        if not ok:
            ax.add_patch(plt.Rectangle((j - 0.5, -0.5), 1, len(params), fill=False, hatch="////",
                                       edgecolor="0.45", lw=0))
    ax.set_xticks(range(V.shape[1]))
    ax.set_xticklabels(range(1, V.shape[1] + 1), fontsize=8)
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels([param_label(p) for p in params], fontsize=8)
    note = "" if ident.all() else "\nhatched = eigenvector not identified, loadings not readable"
    ax.set_xlabel(f"eigen-direction  (1 = stiffest $\\rightarrow$ sloppiest){note}", fontsize=9)
    ax.tick_params(length=0)
    colorbar(fig, im, ax, cax, "signed loading")
    return [save(fig, out / "eigenvector_loadings.pdf")]


def accepted_stiff_plane(D, out) -> list[Path]:
    """The accepted sets along their two most constrained directions, and the weight of each parameter
    there (arrows). Beyond the circle, a parameter counts more in this plane than if its weight was
    spread evenly over every direction. The stability of each axis is its median |cos| with its
    bootstrap copies (1 = always the same)."""
    spec = D.get("spec")
    if spec is None:
        return []
    S, V, params, stab = spec["scores"], spec["vectors"], spec["params"], spec["stability"]
    d, xi, yi = len(params), 0, 1
    floor = float(np.sqrt(2.0 / d))
    fig, ax, _ = new_figure(3.40, 3.10)
    ax.scatter(S[:, xi], S[:, yi], s=16, color=C["muted"], alpha=0.8, lw=0, zorder=1)
    span = 0.85 * max(np.ptp(S[:, xi]) or 1.0, np.ptp(S[:, yi]) or 1.0) / 2
    ax.add_patch(plt.Circle((0, 0), floor * span, fill=False, edgecolor="0.72", lw=0.9,
                            ls=(0, (3, 2)), zorder=2))
    ax.annotate("no preference", xy=(-floor * span * 0.71, -floor * span * 0.71),
                textcoords="offset points", xytext=(-2, -4), ha="right", va="top", fontsize=7.5,
                color="0.55", zorder=2)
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
    lim = 1.08 * max(np.abs(S[:, [xi, yi]]).max(), floor * span, lengths.max() * span)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"stiffest direction   (stability {stab[xi]:.2f})", fontsize=9)
    ax.set_ylabel(f"2nd stiffest   (stability {stab[yi]:.2f})", fontsize=9)
    ax.annotate(f"{n_above} of {d} above the reference, {n_near} more within 15% of it",
                xy=(0.5, 1.005), xycoords="axes fraction", ha="center", va="bottom", fontsize=8,
                color="0.35")
    return [save(fig, out / "accepted_stiff_plane.pdf")]


def preference_dlc_vs_dle(D, out, *, strong: float = 0.15) -> list[Path]:
    """Do the DLC and the DLE, fitted separately, accept the same values? From the median accepted by one to
    that accepted by the other, for each parameter."""
    table: pd.DataFrame | None = D.get("pref")
    if table is None:
        return []
    fig, ax, _ = new_figure(3.40, 3.10)
    for _, r in table.iterrows():
        st = r["gap"] >= strong
        col = C["dle"] if st else "#D8D8D8"
        ax.plot([0, 1], [r["dlc_pos"], r["dle_pos"]], "-o", color=col, lw=2.2 if st else 0.9,
                ms=4.5, zorder=3 if st else 1, alpha=1.0 if st else 0.7)
        if st:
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
