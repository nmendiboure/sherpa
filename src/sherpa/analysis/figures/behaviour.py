"""Sensitivity figures: which parameters control which observables. One function per figure, each
writing a file named after what it shows, into the behaviour/ folder next to the table it reads.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from sherpa.analysis.figures.style import (C, CMAP_IMP, TEXT_WIDTH, colorbar, label_len,
                                           log_params, new_figure, param_axis_label, param_label,
                                           save, slug, tidy)
from sherpa.analysis.pipeline.metrics import axis_label, axis_scale, pretty_label


# --------------------------------------------------------------------------- #
# ordering (shared, so no two figures disagree about rows or columns)
# --------------------------------------------------------------------------- #

def order_params(imp: pd.DataFrame) -> list[str]:
    """Parameters by total influence over the trusted observables. Ordering by influence rather
    than by YAML order turns the matrix from a lookup table into a ranking read left to right."""
    t = imp[imp["trusted"]] if bool(imp["trusted"].any()) else imp
    tot = t.groupby("param")["rf_importance"].sum().sort_values(ascending=False)
    return list(tot.index) + [p for p in dict.fromkeys(imp["param"]) if p not in tot.index]


def order_targets(imp: pd.DataFrame) -> list[str]:
    """Observables in KEY_METRICS_FAMILIES order, which is the biological one."""
    from sherpa.analysis.pipeline.metrics import KEY_METRICS_FAMILIES
    declared = [m for fam in KEY_METRICS_FAMILIES.values() for m in fam]
    present = list(dict.fromkeys(imp["target"]))
    return [m for m in declared if m in present] + [m for m in present if m not in declared]


def top_pairs(imp: pd.DataFrame, k: int) -> list[tuple[str, str]]:
    """The k strongest (parameter, observable) dependencies, in three tiers: first no parameter
    and no biological family twice (hom and het members of a family are one fact), then no
    parameter twice, then anything. With k >= the parameter count the first tiers make the set one
    entry per PARAMETER, each at the observable it moves most, which is a census of the design
    rather than a top-k that could show one knob four times."""
    g = imp[imp["trusted"]].sort_values("rf_importance", ascending=False)
    rows = [(str(r["param"]), str(r["target"]), pretty_label(str(r["target"])).split(" (")[0])
            for _, r in g.iterrows()]
    out, seen_p, seen_f = [], set(), set()
    for tier in (0, 1, 2):
        for p, t, fam in rows:
            if len(out) == int(k):
                return out
            if (p, t) in out:
                continue
            if tier == 0 and (p in seen_p or fam in seen_f):
                continue
            if tier == 1 and p in seen_p:
                continue
            out.append((p, t))
            seen_p.add(p); seen_f.add(fam)
    return out


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #

def _matrix(D: Mapping, out: Path, *, kind: str, name: str, gamma: float = 0.5) -> list[Path]:
    """Shared body of the two sensitivity matrices, rows = observables, columns = parameters.

    kind='imp' is permutation importance (MAGNITUDE) on a PowerNorm(gamma<1): each row sums to 1
    and one driver takes 0.5-0.9, so a linear ramp would put every other parameter in the bottom
    tenth of the scale. kind='rho' is signed Spearman rho (DIRECTION), diverging and capped at the
    observed max|rho| rather than at 1, which rho never approaches here.

    Rows below the trust gate are hatched: a forest that cannot predict an observable cannot rank
    its drivers. The R^2 values themselves are in forest_trust.pdf.
    """
    imp = D.get("imp")
    if imp is None or not len(imp):
        return []
    params, targets = D["params"], D["targets"]
    piv = imp.pivot(index="target", columns="param",
                    values="spearman_rho" if kind == "rho" else "rf_importance")
    M = piv.reindex(index=targets, columns=params).to_numpy(float)
    trusted = imp.groupby("target")["trusted"].first().reindex(targets).to_numpy()

    fig, ax, cax = new_figure(TEXT_WIDTH, 3.10, colorbar=True)
    if kind == "rho":
        cap = float(np.nanmax(np.abs(M))) or 1.0
        im = ax.imshow(M, cmap="RdBu_r", vmin=-cap, vmax=cap, aspect="auto")
        label = "Spearman $\\rho$"
    else:
        cap = float(np.nanmax(M)) or 1.0
        im = ax.imshow(M, cmap=CMAP_IMP, aspect="auto",
                       norm=mcolors.PowerNorm(gamma=gamma, vmin=0.0, vmax=cap))
        label = "importance"
    ax.set_xticks(range(len(params)))
    ax.set_xticklabels([param_label(p) for p in params], rotation=90, fontsize=8)
    ax.set_yticks(range(len(targets)))
    ax.set_yticklabels([pretty_label(t) for t in targets], fontsize=8.5)
    for i, ok in enumerate(trusted):
        if not bool(ok):
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), len(params), 1, fill=False,
                                       hatch="////", edgecolor="0.55", lw=0))
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("0.75")
    ax.tick_params(length=0)
    colorbar(fig, im, ax, cax, label)
    return [save(fig, out / f"{name}.pdf")]


def importance_matrix(D, out) -> list[Path]:
    """How much each parameter moves each observable."""
    return _matrix(D, out, kind="imp", name="importance_matrix")


def direction_matrix(D, out) -> list[Path]:
    """Which way each parameter pushes each observable."""
    return _matrix(D, out, kind="rho", name="direction_matrix")


def importance_composition(D, out, *, label_min: float = 0.11) -> list[Path]:
    """One stacked bar per observable: segment width = share of permutation importance, colour =
    that parameter's signed rho. Reads across a row where the matrices read down a column."""
    imp = D.get("imp")
    if imp is None or not len(imp):
        return []
    targets = D["targets"]
    fig, ax, cax = new_figure(TEXT_WIDTH, 3.20, colorbar=True)
    norm = mcolors.Normalize(vmin=-1, vmax=1)
    cmap = matplotlib.colormaps["RdBu_r"]
    trusted = imp.groupby("target")["trusted"].first()
    for i, t in enumerate(targets):
        left = 0.0
        for _, r in imp[imp["target"] == t].sort_values("rf_importance", ascending=False).iterrows():
            w = float(r["rf_importance"])
            if w <= 0:
                continue
            ax.barh(i, w, left=left, height=0.74, color=cmap(norm(float(r["spearman_rho"]))),
                    edgecolor="white", lw=0.7)
            name = param_label(r["param"])
            # name it only if it FITS: a spilled label costs more than the one it saves
            if w >= label_min and w >= 0.014 * label_len(name):
                ax.text(left + w / 2, i, name, ha="center", va="center", fontsize=7.5,
                        clip_on=True,
                        color="white" if abs(float(r["spearman_rho"])) > 0.45 else "0.15")
            left += w
        if not bool(trusted.loc[t]):
            ax.add_patch(plt.Rectangle((0, i - 0.37), left, 0.74, fill=False, hatch="////",
                                       edgecolor="0.35", lw=0))
    ax.set_yticks(range(len(targets)))
    ax.set_yticklabels([pretty_label(t) for t in targets], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of permutation importance", fontsize=9)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    colorbar(fig, matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax, cax, "Spearman $\\rho$")
    return [save(fig, out / "importance_composition.pdf")]


def parameter_influence(D, out) -> list[Path]:
    """Total influence per parameter over the trusted observables: which knobs do anything."""
    imp = D.get("imp")
    if imp is None or not len(imp):
        return []
    t = imp[imp["trusted"]] if bool(imp["trusted"].any()) else imp
    tot = t.groupby("param")["rf_importance"].sum().reindex(D["params"]).fillna(0.0).sort_values()
    fig, ax, _ = new_figure(3.00, 3.00)
    ax.barh(range(len(tot)), tot.to_numpy(), color=C["dlc"], height=0.74)
    ax.set_yticks(range(len(tot)))
    ax.set_yticklabels([param_label(p) for p in tot.index], fontsize=8)
    ax.set_xlabel("summed importance", fontsize=9)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    tidy(ax, grid_axis="x")
    return [save(fig, out / "parameter_influence.pdf")]


def forest_trust(D, out, *, gate: float = 0.5) -> list[Path]:
    """Cross-validated R^2 per observable against the trust gate. This is what licenses the two
    matrices: their hatched rows are the grey bars here."""
    imp = D.get("imp")
    if imp is None or not len(imp):
        return []
    targets = D["targets"]
    r2 = imp.groupby("target")["cv_r2"].first().reindex(targets)
    fig, ax, _ = new_figure(3.30, 2.90)
    ax.barh(range(len(r2)), r2.to_numpy(float), height=0.74,
            color=[C["dlc"] if v >= gate else C["free"] for v in r2])
    ax.axvline(gate, color=C["dle"], lw=1.2, ls="--")
    ax.set_yticks(range(len(r2)))
    ax.set_yticklabels([pretty_label(t) for t in targets], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("cross-validated $R^2$", fontsize=9)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    tidy(ax, grid_axis="x")
    return [save(fig, out / "forest_trust.pdf")]


def design_convergence(D, out, *, top_k: int = 3) -> list[Path]:
    """Two DISJOINT halves of the batch, each ranked on its own, and how well they agree. That is
    what an independent replicate of the study would have produced, without running one. Needs the
    behaviour stage run with --convergence."""
    conv = D.get("conv")
    if conv is None or not len(conv):
        return []
    g = conv.groupby("batch_size")
    B = np.asarray(sorted(conv["batch_size"].unique()), float)
    rho, sd = g["rank_rho"].mean().to_numpy(), g["rank_rho"].std().to_numpy()
    top = g["top_same"].mean().to_numpy()
    fig, ax, _ = new_figure(3.40, 2.60)
    ax.fill_between(B, rho - sd, rho + sd, color=C["dlc"], alpha=0.16, lw=0)
    ax.plot(B, rho, "-o", color=C["dlc"], ms=4.5, lw=1.8, label="whole ranking ($\\rho$)")
    ax.plot(B, top, "-s", color=C["dle"], ms=4.2, lw=1.8, label=f"same top-{top_k}")
    ax.axvline(B[-1], color="0.6", lw=0.9, ls=(0, (4, 3)), zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(B)
    ax.set_xticklabels([f"{int(b)}" for b in B], fontsize=8)
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_ylim(float(min(0.5, np.floor(min(top.min(), (rho - sd).min()) * 20) / 20)), 1.04)
    ax.set_xlabel("simulations in the batch", fontsize=9)
    ax.set_ylabel("agreement between halves", fontsize=9)
    ax.legend(loc="lower right", fontsize=8)
    tidy(ax, grid_axis="y")
    return [save(fig, out / "design_convergence.pdf")]


def dose_responses(D, out) -> list[Path]:
    """One dose-response per parameter, each at the observable it moves most: the median
    observable at each sampled level, with a bootstrap band on that median. Under an independent
    QMC design the marginal IS the main effect, so nothing is fitted and nothing has to be trusted
    for these to be read.

    One file per parameter, named for the pair it shows, in dose/ so that a folder listing of
    behaviour/ stays short."""
    eff, pairs = D.get("effects"), D.get("pairs")
    if not eff or not pairs:
        return []
    logp = log_params()
    dt_min = D.get("dt_min")          # timestep in MINUTES, so time metrics read in minutes
    made = []
    for param, target in pairs:
        d = eff.get((param, target))
        if d is None:
            continue
        s = axis_scale(target, dt_min=dt_min)
        fig, ax, _ = new_figure(2.60, 2.20)
        x = np.asarray(d["levels"], float)
        ax.fill_between(x, np.asarray(d["lo"], float) * s, np.asarray(d["hi"], float) * s,
                        color=C["dlc"], alpha=0.20, lw=0)
        ax.plot(x, np.asarray(d["median"], float) * s, "-o", color=C["dlc"], ms=3.0, lw=1.5,
                mec="white", mew=0.5)
        if param in logp and np.all(x > 0):
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=4))
            ax.xaxis.set_minor_locator(mticker.NullLocator())
        else:
            ax.xaxis.set_major_locator(mticker.MaxNLocator(4, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax.set_xlabel(param_axis_label(param), fontsize=9)
        ax.set_ylabel(axis_label(target, dt_min=dt_min), fontsize=9)
        ax.margins(x=0.06)
        tidy(ax, grid_axis="y")
        made.append(save(fig, out / "dose" / f"{slug(param)}__{slug(pretty_label(target))}.pdf"))
    return made


FIGURES = [importance_matrix, direction_matrix, importance_composition, parameter_influence,
           forest_trust, design_convergence, dose_responses]
