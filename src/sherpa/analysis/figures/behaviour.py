"""The figures of `sherpa importance`: which parameters drive which outputs of the model."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from sherpa.analysis.figures.style import (C, CMAP_IMP, TEXT_WIDTH, apply_style, colorbar,
                                           label_len, log_params, new_figure, param_label, save,
                                           tidy)
from sherpa.analysis.pipeline.metrics import axis_scale, pretty_label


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


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #

def _matrix(D: Mapping, out: Path, *, kind: str, name: str) -> list[Path]:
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

    # cell height follows targets/params so a batch with fewer swept parameters doesn't
    # get stretched into a thin ribbon
    height = min(5.2, max(3.10, TEXT_WIDTH * len(targets) / len(params) + 1.05))
    fig, ax, cax = new_figure(TEXT_WIDTH, height, colorbar=True)
    if kind == "rho":
        cap = float(np.nanmax(np.abs(M))) or 1.0
        im = ax.imshow(M, cmap="RdBu_r", vmin=-cap, vmax=cap, aspect="auto")
        label = "Spearman $\\rho$"
    else:
        cap = float(np.nanmax(M)) or 1.0
        im = ax.imshow(M, cmap=CMAP_IMP, aspect="auto",
                       norm=mcolors.PowerNorm(gamma=0.5, vmin=0.0, vmax=cap))
        label = "Normalised permutation importance"
    ax.set_xticks(range(len(params)))
    ax.set_xticklabels([param_label(p) for p in params], rotation=90, fontsize=8)
    ax.set_yticks(range(len(targets)))
    ax.set_yticklabels([pretty_label(t) for t in targets], fontsize=8.5)
    ax.set_xticks(np.arange(-0.5, len(params)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(targets)), minor=True)
    ax.grid(which="minor", color=C["grid"], lw=0.6)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=3, width=0.8, color="black")
    for i, ok in enumerate(trusted):
        if not bool(ok):
            ax.add_patch(plt.Rectangle((-0.5, i - 0.5), len(params), 1, fill=False,
                                       hatch="////", edgecolor="0.55", lw=0))
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("black")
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


def main_effects(D, out) -> list[Path]:
    """Grid of model-free marginal curves, rows = observables, columns = parameters: every
    (parameter, observable) pair the design can show, side by side, rather than a curated top-k.
    Under an independent QMC design the marginal IS the main effect, so nothing here is fitted and
    nothing has to be trusted for it to be read -- it is the raw material the two sensitivity
    matrices each reduce to a single number."""
    eff, params, targets = D.get("effects"), D.get("params"), D.get("targets")
    if not eff or not params or not targets:
        return []
    apply_style()
    logp = log_params()
    nr, nc = len(targets), len(params)
    fig, ax = plt.subplots(nr, nc, figsize=(1.55 * nc, 1.35 * nr), squeeze=False, sharex="col",
                           layout="constrained")
    for i, t in enumerate(targets):
        s = axis_scale(t)
        for j, p in enumerate(params):
            a = ax[i][j]
            d = eff.get((p, t))
            if d is not None:
                x = np.asarray(d["levels"], float)
                a.fill_between(x, np.asarray(d["lo"], float) * s, np.asarray(d["hi"], float) * s,
                              color=C["dlc"], alpha=0.20, lw=0)
                a.plot(x, np.asarray(d["median"], float) * s, "-o", color=C["dlc"], ms=2.0, lw=1.0)
            if i == 0:
                a.set_title(param_label(p), fontsize=7.5)
            if j == 0:
                a.set_ylabel(pretty_label(t), fontsize=7)
            a.tick_params(labelsize=6, length=2)
            a.yaxis.set_major_locator(mticker.MaxNLocator(3))
    for a, p in zip(ax[0], params):                       # each column shares its x axis
        x = np.unique(np.concatenate([eff[p, t]["levels"] for t in targets if (p, t) in eff]))
        if p in logp and x[0] > 0:
            shown = x[[0, len(x) // 2, -1]]
            a.set_xscale("log")
            a.set_xticks(shown, [f"{v:g}" for v in shown])
            a.xaxis.set_minor_locator(mticker.NullLocator())
        else:
            a.xaxis.set_major_locator(mticker.MaxNLocator(3))
    fig.suptitle("Main effects: median observable vs each parameter level (model-free, bootstrap "
                "band)", fontsize=9.5)
    return [save(fig, out / "main_effects.pdf")]


FIGURES = [importance_matrix, direction_matrix, importance_composition, parameter_influence,
           forest_trust, main_effects]
