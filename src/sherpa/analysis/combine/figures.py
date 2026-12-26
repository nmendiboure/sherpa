"""The figures of `sherpa combine`: the best parameter sets of each construct drawn on all of them, and the
density of the accepted ones."""

import dataclasses
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from sherpa.analysis.combine.load import tags
from sherpa.analysis.figures.calibration import CURVE_LABELS, exp_x, few_decimals
from sherpa.analysis.figures.style import (
    AXIS_PRIOR_POS,
    C,
    apply_style,
    param_label,
    save,
    series_colours,
    set_label,
    shade,
    tidy,
)
from sherpa.analysis.io.batch import Batch
from sherpa.analysis.io.calibration import Calibration
from sherpa.analysis.io.loader import load_simulation
from sherpa.analysis.observables import CURVES, log
from sherpa.analysis.pipeline.config import AnalysisConfig
from sherpa.analysis.pipeline.scorer import make_scorer
from sherpa.analysis.scale import UnitScale

RANKED, OTHERS = "#C1272D", C["dlc"]        # the construct whose best sets are drawn; the other ones
NOT_ACCEPTED = (0, (3, 2))


# ---------------------------------------------------------------------
# The best sets of a construct, on every construct
# ---------------------------------------------------------------------
@dataclasses.dataclass
class Panel:
    construct: str
    observable: str                     # dlc or dle
    measured: pd.DataFrame
    simulated: dict[str, np.ndarray]    # uid -> its curve, as it was scored

    @property
    def tag(self) -> str:
        return f"{self.construct}.{self.observable}"


def _panels(c: Calibration, batch: Batch, uids: Sequence[str]) -> list[Panel]:
    """One per curve of the construct, for the experiments that are still on the disk."""
    paths = {o: c.record["experiments"][o]["path"] for o in c.observables if o in CURVES}
    for o, path in paths.items():
        if not Path(path).is_file():
            log("WARN", c.label, f"{path} not found: {o} not drawn")
    found = {o: path for o, path in paths.items() if Path(path).is_file()}
    if not found:
        return []
    scorer = make_scorer(AnalysisConfig(batch_dir=c.batch, experiments=found, **c.settings), batch, [c.donor])
    sims = {uid: load_simulation(batch.folders[uid], batch.filament, [c.donor], scorer.fields) for uid in uids}
    return [Panel(c.label, o, scorer.curves[o],
                  {uid: scorer.smoothed(o, scorer.raw(sim, o, c.donor)) for uid, sim in sims.items()}) for o in found]


def top_on_construct_curves(constructs: Sequence[Calibration], batches: dict[str, Batch],
                            best: dict[str, pd.DataFrame], out: Path, *, same_y: bool) -> list[Path]:
    """One figure per construct: its best sets (red), and the same sets on the other constructs (blue). Shows
    what fitting this one costs to the others. The darker, the better; dashed: not accepted there."""
    uids = list(dict.fromkeys(uid for table in best.values() for uid in table["uid"]))
    panels = {(p.observable, p.construct): p for c in constructs for p in _panels(c, batches[c.label], uids)}
    if not panels:
        return []
    return [_best_sets_figure(label, table, panels, out, same_y) for label, table in best.items()]


def _best_sets_figure(label: str, best: pd.DataFrame, panels: dict, out: Path, same_y: bool) -> Path:
    rows = [o for o in CURVES if any(o == observable for observable, _ in panels)]
    columns = list(dict.fromkeys(construct for _, construct in panels))
    red, blue = (series_colours(colour, len(best))[::-1] for colour in (RANKED, OTHERS))
    apply_style()
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(2.75 * len(columns), 2.7 * len(rows) + 0.75),
                             squeeze=False, sharey="row" if same_y else False, layout="constrained")
    for i, o in enumerate(rows):
        for j, construct in enumerate(columns):
            ax, panel = axes[i, j], panels.get((o, construct))
            if panel is None:
                ax.axis("off")
                continue
            ranked = construct == label
            _draw_panel(ax, panel, best, red if ranked else blue, ranked)
            if same_y and j > 0:
                ax.set_ylabel("")
    others = ", ".join(c for c in columns if c != label)
    n, line = len(best), lambda label, **style: plt.Line2D([], [], label=label, **{"lw": 1.4, **style})
    fig.legend(handles=[line(f"#1 on {label} ({best['uid'].iloc[0][:8]})", color=red[0]),
                        line(f"#{n} on {label}", color=red[-1]),
                        line(f"same $\\theta$ on {others}", color=blue[0]),
                        line("accepted on that observable", color="0.4", lw=1.1),
                        line("not accepted", color="0.4", lw=1.1, ls=NOT_ACCEPTED),
                        line("WT", color=C["exp"], marker="o", ms=3.8)],
               loc="outside lower center", ncol=2 if len(columns) <= 2 else 3, fontsize=7.5, frameon=False)
    fig.suptitle(f"top {n} $\\theta$ on {label} alone (red), the same $\\theta$ on {others} (blue)", fontsize=10)
    return save(fig, out / f"top{n}_on_{label}_curves.pdf")


def _draw_panel(ax, panel: Panel, best: pd.DataFrame, colours: list, ranked: bool) -> None:
    x, xlabel, end = exp_x(panel.measured)
    accepted = best[f"in_{panel.tag}"]
    for uid, colour, ok in reversed(list(zip(best["uid"], colours, accepted))):       # the best on top
        curve = panel.simulated[uid]
        ax.plot(np.linspace(0, end, len(curve)), curve, color=colour, lw=0.8, ls="-" if ok else NOT_ACCEPTED, zorder=2)
    mean, sd = panel.measured["mean"], panel.measured["sd"].fillna(0.0)
    ax.errorbar(x, mean, yerr=sd, color=C["exp"], lw=1.3, marker="o", ms=3.2, capsize=2.0, elinewidth=0.9, zorder=5)
    ax.set_title(set_label(panel.tag) + ("  (ranked here)" if ranked else ""), fontsize=9.5,
                 fontweight="bold" if ranked else "normal")
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.set_ylabel(CURVE_LABELS[panel.observable], fontsize=8.5)
    ax.set_xlim(0, end * 1.03)
    if (mean + sd).max() < 0.1:
        few_decimals(ax.yaxis)
    tidy(ax, grid_axis="y")


# ---------------------------------------------------------------------
# Where the accepted sets are
# ---------------------------------------------------------------------
CONSTRUCT_COLOURS = ["#7B3294", "#008837", "#E69F00", "#56B4E9", "#A6611A", "#CC79A7"]
DASHES = {"dlc": "-", "dle": (0, (2.4, 1.2)), "4c2h": (0, (0.8, 1.2)), "4c4h": (0, (3, 1, 1, 1))}
TESTED = "#DADADA"
GRID = np.linspace(0.0, 1.0, 201)


@dataclasses.dataclass
class Ridge:
    """One row of a panel: the density of one group of accepted sets."""
    name: str
    construct: str              # or "all"
    colour: str
    filled: bool
    dash: object = "-"


def _ridges(constructs: Sequence[Calibration], each_observable: bool) -> list[Ridge]:
    ridges = []
    for i, c in enumerate(constructs):
        colour, alone = CONSTRUCT_COLOURS[i % len(CONSTRUCT_COLOURS)], len(c.observables) == 1
        if each_observable or alone:
            ridges += [Ridge(t, c.label, colour, alone, DASHES[o]) for o, t in zip(c.observables, tags(c))]
        if not alone:
            ridges.append(Ridge(c.label, c.label, colour, True))
    return [*ridges, Ridge("all", "all", C["exp"], True)]


def _density(u: np.ndarray) -> np.ndarray:
    """Gaussian kernel on [0, 1] (Silverman's width, 0.04 at least), mirrored at both ends: without it the
    density would fall there."""
    width = max(0.04, 1.06 * np.std(u) * len(u) ** -0.2)
    mirrored = np.concatenate([u, -u, 2.0 - u])
    kernels = np.exp(-0.5 * ((GRID[:, None] - mirrored) / width) ** 2)
    return kernels.sum(axis=1) / (len(u) * width * np.sqrt(2 * np.pi))


def accepted_densities(constructs: Sequence[Calibration], accepted: dict[str, pd.DataFrame],
                       posterior: pd.DataFrame | None, design: pd.DataFrame, scale: UnitScale,
                       out: Path) -> list[Path]:
    """Per parameter, where the sets accepted by each construct are, over those tested (grey): a curve that
    follows the grey leaves the parameter free. A name in black: constrained by `posterior`, that of the
    strictest group. The second figure also has each experiment alone."""
    if posterior is None:
        return []
    return [_density_figure(constructs, accepted, posterior, design, scale, each, out / f"{name}.pdf")
            for name, each in (("accepted_density_by_construct", False), ("accepted_density_by_observable", True))]


def _density_figure(constructs, accepted, posterior, design, scale, each_observable: bool, path: Path) -> Path:
    ridges = _ridges(constructs, each_observable)
    y, baselines = 0.0, []
    for i, r in enumerate(ridges):
        y += 1.0 if i == 0 or r.construct == ridges[i - 1].construct else 1.35
        baselines.append(y)
    constrained = posterior.sort_values("z").set_index("param")["constrained"]
    ncols = min(4, len(constrained))
    nrows = -(-len(constrained) // ncols)
    apply_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.6 * ncols, (0.42 + 0.2 * len(ridges)) * nrows), squeeze=False,
                             sharex=True, sharey=True, layout="constrained")
    axes = axes.ravel()
    for ax, (p, is_constrained) in zip(axes, constrained.items()):
        _draw_ridges(ax, p, ridges, baselines, accepted, design, scale)
        ax.set_title(param_label(p), fontsize=9, color=C["exp"] if is_constrained else C["neutral"])
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0.0, 0.5, 1.0], ["0", "0.5", "1"])
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylim(baselines[-1] + 0.15, 0.0)
    axes[0].set_yticks(baselines, [f"{set_label(r.name)}  ({len(accepted[r.name])})" for r in ridges], fontsize=7.5)
    for ax in axes[len(constrained):]:
        ax.axis("off")
    fig.supxlabel(AXIS_PRIOR_POS, fontsize=9)

    handles = {r.construct: Patch(facecolor=shade(r.colour, 0.45), edgecolor=r.colour, lw=1.2, label=r.construct)
               for r in ridges}
    if each_observable:
        handles |= {o: plt.Line2D([], [], color="0.35", lw=1.2, ls=DASHES[o], label=f"{set_label(o)} alone")
                    for c in constructs for o in c.observables}
    fig.legend(handles=[*handles.values(), Patch(color=TESTED, lw=0, label="every tested $\\theta$")],
               loc="outside upper center", ncol=6 if each_observable else 4, fontsize=8, frameon=False)
    return save(fig, path)


def _draw_ridges(ax, param: str, ridges, baselines, accepted, design, scale) -> None:
    """Every density has the same area, and one height scale per panel."""
    tested = _density(scale(param, design[param]))
    densities = [_density(scale(param, accepted[r.name][param])) if len(accepted[r.name]) else None for r in ridges]
    height = 0.88 / max(d.max() for d in (tested, *densities) if d is not None)
    for r, y, density in zip(ridges, baselines, densities):
        ax.axhline(y, color="0.55", lw=0.5, zorder=2)
        if density is None:
            ax.text(0.5, y - 0.12, "none accepted", ha="center", va="bottom", fontsize=6.5, color=C["neutral"],
                    style="italic")
            continue
        ax.fill_between(GRID, y, y - height * tested, color=TESTED, lw=0, zorder=1)
        if r.filled:
            ax.fill_between(GRID, y, y - height * density, color=shade(r.colour, 0.45), lw=0, zorder=2)
        ax.plot(GRID, y - height * density, color=r.colour, lw=1.5 if r.filled else 1.2, ls=r.dash, zorder=3)
