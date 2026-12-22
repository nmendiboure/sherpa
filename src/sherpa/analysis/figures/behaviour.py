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


# --------------------------------------------------------------------------- #
# ordering (shared, so no two figures disagree about rows or columns)
# --------------------------------------------------------------------------- #

def order_params(imp: pd.DataFrame) -> list[str]:
    """Parameters by total influence over the trusted metrics. Ordering by influence rather
    than by YAML order turns the matrix from a lookup table into a ranking read left to right."""
    t = imp[imp["trusted"]] if bool(imp["trusted"].any()) else imp
    tot = t.groupby("param")["rf_importance"].sum().sort_values(ascending=False)
    return list(tot.index) + [p for p in dict.fromkeys(imp["param"]) if p not in tot.index]


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #

def _heatmap(M: np.ndarray, rows: list[str], columns: list[str], cmap, norm, label: str):
    """A matrix, rows = metrics. Returns (figure, axes)."""
    # cell height follows the number of columns, so that a batch with few parameters is not
    # stretched into a thin ribbon
    height = min(5.2, max(3.10, TEXT_WIDTH * len(rows) / len(columns) + 1.05))
    fig, ax, cax = new_figure(TEXT_WIDTH, height, colorbar=True)
    im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(len(columns)), columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8.5)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color=C["grid"], lw=0.6)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=3, width=0.8, color="black")
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("black")
    colorbar(fig, im, ax, cax, label)
    return fig, ax


def importance_matrix(D: Mapping, out: Path) -> list[Path]:
    """How much each parameter moves each metric: permutation importance, on a PowerNorm(gamma<1).
    Each row sums to 1 and one driver takes 0.5-0.9, so a linear ramp would put every other
    parameter in the bottom tenth of the scale.

    Rows below the trust gate are hatched: a forest that cannot predict a metric cannot rank its
    drivers. The R^2 values themselves are in forest_trust.pdf."""
    imp = D.get("imp")
    if imp is None or not len(imp):
        return []
    params, targets = D["params"], D["targets"]
    M = imp.pivot(index="metric", columns="param", values="rf_importance")
    M = M.reindex(index=targets, columns=params).to_numpy(float)
    norm = mcolors.PowerNorm(gamma=0.5, vmin=0.0, vmax=float(np.nanmax(M)) or 1.0)
    fig, ax = _heatmap(M, _labels(D, targets), [param_label(p) for p in params], CMAP_IMP, norm,
                       "Normalised permutation importance")
    trusted = imp.groupby("metric")["trusted"].first().reindex(targets)
    for i in np.flatnonzero(~trusted.to_numpy(bool)):
        ax.add_patch(plt.Rectangle((-0.5, i - 0.5), len(params), 1, fill=False, hatch="////",
                                   edgecolor="0.55", lw=0))
    return [save(fig, out / "importance_matrix.pdf")]


def _labels(D: Mapping, targets) -> list[str]:
    return [D["metrics"][t].label for t in targets]


def _effect_text(effect: float, unit: str) -> str:
    """×1.32, +8.4, −0.05: at least one digit that is not 0."""
    if unit == "factor":
        return f"×{effect:.2f}"
    digits = 0 if abs(effect) >= 9.5 else 1 if abs(effect) >= 0.95 or unit == "% points" else 2
    return f"{effect:+.{digits}f}".replace("-", "−")


def _clear_effects(table: pd.DataFrame) -> pd.Series:
    """The effect of each change, in standard deviations of its metric: what the colours show. 0 when
    the 95 % interval holds "no change"."""
    none = np.where(table["unit"] == "factor", 1.0, 0.0)
    return table["in_sd"].where((table["low"] > none) | (table["high"] < none), 0.0)


def _effect_norm(effects: pd.Series) -> mcolors.FuncNorm:
    """On a square-root scale, or one strong effect would leave the others white."""
    cap = float(effects.abs().max()) or 1.0
    return mcolors.FuncNorm((lambda v: np.sign(v) * np.sqrt(np.abs(v)), lambda v: v * np.abs(v)), -cap, cap)


EFFECT_LABEL = "Effect of doubling / SD of the metric"


def doubling(D: Mapping, out: Path) -> list[Path]:
    """What doubling each parameter does to each metric, written in its unit. The colour compares the
    metrics: the effect over the spread of the metric in the batch. An effect that cannot be told from
    0 is left blank."""
    table = D.get("doubling")
    if table is None or not len(table):
        return []
    targets = [t for t in D["targets"] if t in set(table["metric"])]
    changes = [c for p in D["params"]
               for c in table.loc[table["param"] == p, ["param", "change"]].drop_duplicates().itertuples(index=False)]
    effects = _clear_effects(table)
    norm = _effect_norm(effects)
    rows = table.assign(shown=effects).set_index(["metric", "param", "change"])
    cells = [[rows.loc[(t, *c)] for c in changes] for t in targets]

    units = [line[0]["unit"] for line in cells]
    names = [label if u == "factor" else f"{label} ({u})" for label, u in zip(_labels(D, targets), units)]
    fig, ax = _heatmap(np.array([[r["shown"] for r in line] for line in cells]), names,
                       [f"{param_label(p)}  {change}" for p, change in changes], "RdBu_r", norm, EFFECT_LABEL)
    for i, line in enumerate(cells):
        for j, cell in enumerate(line):
            if cell["shown"]:
                ax.text(j, i, _effect_text(cell["effect"], units[i]), ha="center", va="center", fontsize=7,
                        color="white" if abs(cell["shown"]) > 0.4 * norm.vmax else "0.1")
    return [save(fig, out / "doubling.pdf")]


def importance_composition(D, out, *, label_min: float = 0.11) -> list[Path]:
    """One stacked bar per metric: the width of a segment is how much the parameter matters, its colour
    which way it acts, as in doubling.pdf (for a category, its strongest change). Reads across a row
    where the matrices read down a column."""
    imp, table = D.get("imp"), D.get("doubling")
    if imp is None or not len(imp) or table is None or not len(table):
        return []
    targets = D["targets"]
    effects = _clear_effects(table)
    norm = _effect_norm(effects)
    strongest = effects.groupby([table["metric"], table["param"]]).agg(lambda e: e.loc[e.abs().idxmax()])
    cmap = matplotlib.colormaps["RdBu_r"]
    fig, ax, cax = new_figure(TEXT_WIDTH, 3.20, colorbar=True)
    trusted = imp.groupby("metric")["trusted"].first()
    for i, t in enumerate(targets):
        left = 0.0
        for _, r in imp[imp["metric"] == t].sort_values("rf_importance", ascending=False).iterrows():
            w = float(r["rf_importance"])
            if w <= 0:
                continue
            effect = strongest.get((t, r["param"]), 0.0)
            ax.barh(i, w, left=left, height=0.74, color=cmap(norm(effect)), edgecolor="0.8", lw=0.5)
            name = param_label(r["param"])
            # name it only if it FITS: a spilled label costs more than the one it saves
            if w >= label_min and w >= 0.014 * label_len(name):
                ax.text(left + w / 2, i, name, ha="center", va="center", fontsize=7.5, clip_on=True,
                        color="white" if abs(effect) > 0.4 * norm.vmax else "0.15")
            left += w
        if not bool(trusted.loc[t]):
            ax.add_patch(plt.Rectangle((0, i - 0.37), left, 0.74, fill=False, hatch="////",
                                       edgecolor="0.35", lw=0))
    ax.set_yticks(range(len(targets)))
    ax.set_yticklabels(_labels(D, targets), fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of permutation importance", fontsize=9)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    colorbar(fig, matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax, cax, EFFECT_LABEL)
    return [save(fig, out / "importance_composition.pdf")]


def parameter_influence(D, out) -> list[Path]:
    """Total influence per parameter over the trusted metrics: which knobs do anything."""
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
    """Cross-validated R^2 per metric against the trust gate. This is what licenses the
    importance matrix: its hatched rows are the grey bars here."""
    imp = D.get("imp")
    if imp is None or not len(imp):
        return []
    targets = D["targets"]
    r2 = imp.groupby("metric")["cv_r2"].first().reindex(targets)
    fig, ax, _ = new_figure(3.30, 2.90)
    ax.barh(range(len(r2)), r2.to_numpy(float), height=0.74,
            color=[C["dlc"] if v >= gate else C["free"] for v in r2])
    ax.axvline(gate, color=C["dle"], lw=1.2, ls="--")
    ax.set_yticks(range(len(r2)))
    ax.set_yticklabels(_labels(D, targets), fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("cross-validated $R^2$", fontsize=9)
    n_sims = imp.groupby("metric")["n_sims"].first().reindex(targets)
    for i, n in enumerate(n_sims):
        ax.text(1.02, i, f"{n}", va="center", fontsize=7.5, color="0.35")
    ax.text(1.02, -0.9, "sets", va="center", fontsize=7.5, color="0.35")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    tidy(ax, grid_axis="x")
    return [save(fig, out / "forest_trust.pdf")]


def main_effects(D, out) -> list[Path]:
    """Grid of model-free marginal curves, rows = metrics, columns = parameters: every pair the design
    can show, side by side, rather than a curated top-k. Under an independent QMC design the marginal
    IS the main effect, so nothing here is fitted and nothing has to be trusted for it to be read.
    A row shares its axis: a flat curve is a parameter that does nothing to the metric."""
    eff, params, targets = D.get("effects"), D.get("params"), D.get("targets")
    if not eff or not params or not targets:
        return []
    apply_style()
    fig, axes = plt.subplots(len(targets), len(params), figsize=(1.35 * len(params), 1.25 * len(targets)),
                             squeeze=False, sharex="col", sharey="row", layout="constrained")
    for row, t in zip(axes, targets):
        for a, p in zip(row, params):
            d = eff[p, t]
            a.fill_between(d["levels"], d["lo"], d["hi"], color=C["dlc"], alpha=0.20, lw=0)
            a.plot(d["levels"], d["median"], "-o", color=C["dlc"], ms=2.0, lw=1.0)
            a.tick_params(labelsize=7, length=2)
        metric = D["metrics"][t]
        row[0].set_ylabel(f"{metric.label}\n({metric.unit})", fontsize=7.5)
        _few_ticks(row[0], "y", [eff[p, t]["median"] for p in params], metric.log)
    for a, p in zip(axes[0], params):
        a.set_title(param_label(p), fontsize=9)
        _few_ticks(a, "x", [eff[p, t]["levels"] for t in targets], p in log_params())
    fig.suptitle("Median of each metric at each value of a parameter, with its 90 % bootstrap interval",
                 fontsize=10)
    return [save(fig, out / "main_effects.pdf")]


def _few_ticks(ax, which: str, values: list, log: bool) -> None:
    """Three written values; on a log axis matplotlib would write one or none."""
    axis, v = getattr(ax, f"{which}axis"), np.unique(np.concatenate(values))
    v = v[np.isfinite(v)]
    if log and len(v) and v[0] > 0:
        ax.set(**{f"{which}scale": "log"})
        shown = v[[0, len(v) // 2, -1]]
        axis.set_ticks(shown, [f"{x:.3g}" for x in shown])
        axis.set_minor_locator(mticker.NullLocator())
    else:
        axis.set_major_locator(mticker.MaxNLocator(3))


FIGURES = [importance_matrix, doubling, importance_composition, parameter_influence,
           forest_trust, main_effects]
