"""The figures of `sherpa compare`. The numbers come from metrics.py.

A batch is a tone, light for the first one, dark for the last. The colour tells what is drawn: an
experiment has its own (figures/style.py), the parameters are grey, their combinations are red."""

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse, Patch, Rectangle

from sherpa.analysis.compare.load import ALL
from sherpa.analysis.compare.metrics import best_scores
from sherpa.analysis.figures.style import (
    TEXT_WIDTH,
    C,
    apply_style,
    channel_colour,
    new_figure,
    param_label,
    save,
    series_colours,
    set_label,
    shade,
    tidy,
)

PCA_COLOUR = "#C1272D"
DASHED = (0, (4, 2))


def _batch_legend(ax, scans, colour, **kwargs):
    handles = [Patch(color=tone, label=s.label) for s, tone in zip(scans, series_colours(colour, len(scans)))]
    return ax.legend(handles=handles, handlelength=1.0, **{"fontsize": 8, "labelspacing": 0.25, **kwargs})


def _legend_above(ax, scans, colour):
    return _batch_legend(ax, scans, colour, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=len(scans),
                         columnspacing=0.9)


def _log_ticks(axis, every_unit: bool = False) -> None:
    """1, 2, 3, 5 per decade, written as plain numbers."""
    axis.set_major_locator(mticker.LogLocator(base=10, subs=range(1, 10) if every_unit else (1, 2, 3, 5), numticks=15))
    axis.set_minor_locator(mticker.NullLocator())
    axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))


def _param_rows(ax, params) -> None:
    """One row per parameter, the first at the top."""
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels([param_label(p) for p in params], fontsize=8.5)
    ax.set_ylim(len(params) - 0.5, -0.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def _offsets(n: int, step: float) -> np.ndarray:
    """Positions of n batches around the tick they share."""
    return (np.arange(n) - (n - 1) / 2) * step


# ---------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------
def _swarm_offsets(values: np.ndarray, n_bins: int = 40) -> np.ndarray:
    """Horizontal positions in [-1, 1]: the points of a same height side by side, so that the width of the
    cloud shows how many they are."""
    t = np.log10(values)
    if t.max() == t.min():
        return np.linspace(-1, 1, len(t)) if len(t) > 1 else np.zeros(1)
    b = np.minimum(((t - t.min()) / (t.max() - t.min()) * n_bins).astype(int), n_bins - 1)
    counts, x = np.bincount(b), np.zeros(len(t))
    for k in np.flatnonzero(counts > 1):
        width = counts[k] / counts.max()
        x[b == k] = np.linspace(-width, width, counts[k])
    return x


def _swarm(ax, x: float, values, colour, *, half_width: float, bar: float, max_points: int, rng) -> None:
    """A column: 80 % of the values (bar behind), the points, the median. Beyond max_points, only a random
    part of the points is drawn."""
    q10, q50, q90 = np.quantile(values, [0.10, 0.50, 0.90])
    ax.plot([x, x], [q10, q90], color=shade(colour, 0.40), lw=bar, solid_capstyle="butt", zorder=1)
    if len(values) > max_points:
        values = values[np.sort(rng.choice(len(values), max_points, replace=False))]
    ax.scatter(x + half_width * _swarm_offsets(values), values, s=1.8, color=colour, lw=0, alpha=0.85, zorder=2)
    ax.plot([x - 1.15 * half_width, x + 1.15 * half_width], [q50, q50], color=C["exp"], lw=1.5, zorder=3,
            solid_capstyle="butt")


def chi2_top_p_swarm(scans, observables: Sequence[str], cfg, out: Path) -> Path:
    """The best p % of each batch. 1 is the acceptance threshold of each experiment."""
    rng = np.random.default_rng(cfg.seed)
    n = len(scans)
    starts = np.arange(len(observables)) * (n + 0.4)
    fig, ax, _ = new_figure(5.30, 2.35)
    ax.axhline(1.0, color=C["exp"], lw=1.1, ls=DASHED, zorder=4)
    lowest, highest = 1.0, 1.0
    for x, o in zip(starts, observables):
        for i, (s, tone) in enumerate(zip(scans, series_colours(channel_colour(o), n))):
            values = best_scores(s, o, cfg.p_point) / s.thresholds[o]
            lowest, highest = min(lowest, values[0]), max(highest, values[-1])
            _swarm(ax, x + i, values, tone, half_width=0.38, bar=5.0, max_points=cfg.swarm_max_points, rng=rng)
        ax.annotate(set_label(o), xy=(x + (n - 1) / 2, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, color=channel_colour(o),
                    fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(lowest * 0.82, highest * 1.25)
    ax.set_xticks([x + i for x in starts for i in range(n)])
    ax.set_xticklabels([s.label for _ in observables for s in scans], fontsize=7.5)
    ax.set_xlim(-0.9, starts[-1] + n - 0.1)
    ax.set_ylabel(f"$\\chi^2$ of the best {cfg.p_point:g}%\n($\\chi^2_{{95\\%}}$ units)", fontsize=8.5)
    _log_ticks(ax.yaxis)
    ax.tick_params(axis="x", length=0)
    tidy(ax, grid_axis="y")
    return save(fig, out / "chi2_top_p_swarm.pdf")


def joint_chi2_top_p(scans, cfg, out: Path) -> Path:
    """The same on the sum of the scores."""
    rng = np.random.default_rng(cfg.seed)
    fig, ax, _ = new_figure(2.90, 2.55)
    ax.axhline(1.0, color=C["exp"], lw=1.1, ls=DASHED, zorder=4)
    for i, (s, tone) in enumerate(zip(scans, series_colours(C["exp"], len(scans)))):
        _swarm(ax, i, best_scores(s, ALL, cfg.p_point) / s.thresholds[ALL], tone, half_width=0.30, bar=7.0,
               max_points=cfg.swarm_max_points, rng=rng)
    ax.set_yscale("log")
    ax.set_xticks(range(len(scans)))
    ax.set_xticklabels([s.label for s in scans], fontsize=8.5)
    ax.set_xlim(-0.6, len(scans) - 0.4)
    ax.set_ylabel(f"summed $\\chi^2$ of the best {cfg.p_point:g}%\n($\\chi^2_{{95\\%}}$ units)", fontsize=8.5)
    _log_ticks(ax.yaxis, every_unit=True)
    ax.tick_params(axis="x", length=0)
    tidy(ax, grid_axis="y")
    return save(fig, out / "joint_chi2_top_p.pdf")


def chi2_distribution_full_design(scans, observables: Sequence[str], out: Path) -> Path:
    """Share of each batch below a given score. It crosses the dashed line at the share accepted."""
    apply_style()
    fig, axes = plt.subplots(1, len(observables), figsize=(TEXT_WIDTH, 2.05), layout="constrained", squeeze=False)
    axes = axes[0]
    for ax, o in zip(axes, observables):
        for s, tone in zip(scans, series_colours(channel_colour(o), len(scans))):
            d = np.sort(s.scores.loc[np.isfinite(s.scores[f"d_{o}"]), f"d_{o}"])
            ax.plot(d, np.arange(1, len(d) + 1) / len(d), color=tone, lw=1.3, label=s.label)
        ax.axvline(scans[0].thresholds[o], color=C["exp"], lw=1.0, ls=DASHED)
        ax.set_xscale("log")
        low, high = ax.get_xlim()
        if high < 100 * low:
            _log_ticks(ax.xaxis)
        ax.set_title(set_label(o), fontsize=9, color=channel_colour(o))
        ax.set_xlabel("$\\chi^2$ to WT", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        tidy(ax, grid_axis="y")
    axes[0].set_ylabel("share of the design below", fontsize=8.5)
    axes[0].legend(loc="lower right", fontsize=7.5, handlelength=1.2)
    return save(fig, out / "chi2_distribution_full_design.pdf")


def acceptance_yield(scans, observables: Sequence[str], acceptance: pd.DataFrame, out: Path) -> Path:
    """Share of each batch accepted by each experiment, and by all of them at once (grey)."""
    percent = 100 * acceptance.set_index(["set", "batch"])["frac_accept"]
    sets = [*observables, *([ALL] if len(observables) > 1 else [])]
    width = 0.8 / len(scans)
    fig, ax, _ = new_figure(3.40, 2.55)
    for k, name in enumerate(sets):
        tones = series_colours(channel_colour(name), len(scans))
        for s, tone, dx in zip(scans, tones, _offsets(len(scans), width)):
            bar = ax.bar(k + dx, percent[name, s.label], width=0.92 * width, color=tone, zorder=2)
        ax.bar_label(bar, fmt="%.0f%%", padding=2, fontsize=7, color="0.25")        # the last batch only
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([set_label(name) for name in sets], fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("share of the design accepted (%)", fontsize=8.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(sets) - 0.4)
    _batch_legend(ax, scans, C["neutral"], loc="upper left")
    tidy(ax, grid_axis="y")
    return save(fig, out / "acceptance_yield.pdf")


# ---------------------------------------------------------------------
# Each parameter
# ---------------------------------------------------------------------
def constraint_chain(scans, chain: pd.DataFrame, params: Sequence[str], path: Path) -> Path:
    """Per parameter and batch: what the yaml leaves of the uncertainty of the first design (open circle),
    then the data (dot). 1 = as free as at the start."""
    remaining = chain.set_index(["param", "batch", "stage"])["remaining"]
    stage = next(name for name in chain["stage"].unique() if name != "prior")
    fig, ax, _ = new_figure(3.55, max(2.8, 0.28 * len(params) + 1.0))
    for k, p in enumerate(params):
        path_x, path_y = [], []
        for s, tone, dy in zip(scans, series_colours(C["exp"], len(scans)), _offsets(len(scans), 1 / (len(scans) + 1))):
            prior, data, y = remaining[p, s.label, "prior"], remaining[p, s.label, stage], k + dy
            ax.plot([prior], [y], "o", ms=5.2, mfc="white", mec=tone, mew=1.1, zorder=4)
            if np.isfinite(data):
                ax.plot([data, prior], [y, y], color=tone, lw=2.0, solid_capstyle="butt", zorder=2)
                ax.plot([data], [y], "o", ms=2.6, color=tone, mec="white", mew=0.35, zorder=5)
                path_x.append(data)
                path_y.append(y)
        ax.plot(path_x, path_y, "-", color="0.75", lw=0.8, zorder=1)
    ax.axvline(1.0, color="0.55", lw=1.0, ls=DASHED, zorder=0)
    ax.set_xlim(-0.04, 1.10)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(f"uncertainty left, relative to {scans[0].label}'s prior", fontsize=8.5)
    _param_rows(ax, params)
    ax.add_artist(ax.legend(
        handles=[plt.Line2D([], [], ls="none", marker="o", mfc="white", mec=C["exp"], mew=1.1, ms=5.2, label="prior"),
                 plt.Line2D([], [], ls="none", marker="o", mfc=C["exp"], mec="white", ms=2.6, label=stage)],
        loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8, handlelength=1.0, columnspacing=0.9))
    _legend_above(ax, scans, C["exp"])
    tidy(ax, grid_axis="x")
    return save(fig, path)


def prior_narrowing(scans, chain: pd.DataFrame, params: Sequence[str], out: Path) -> Path:
    """The range of each parameter in each yaml: 80 % of the values, and the median. A diamond is a
    parameter that is fixed."""
    prior = chain[chain["stage"] == "prior"].set_index(["param", "batch"])
    fig, ax, _ = new_figure(3.55, max(2.8, 0.28 * len(params) + 1.0))
    for k, p in enumerate(params):
        for s, tone, dy in zip(scans, series_colours(C["dlc"], len(scans)), _offsets(len(scans), 1 / (len(scans) + 1))):
            r, y = prior.loc[(p, s.label)], k + dy
            if r["u_span"] < 0.01:
                ax.plot([r["u_median"]], [y], "D", ms=3.2, color=tone, mec="white", mew=0.4, zorder=3)
            else:
                ax.plot([r["u_q10"], r["u_q90"]], [y, y], color=tone, lw=3.2, solid_capstyle="butt", zorder=2)
                ax.plot([r["u_median"]], [y], "|", color="white", ms=4, mew=1.0, zorder=3)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("position in the common range\n(normalized for each parameter)", fontsize=8.5)
    _param_rows(ax, params)
    _legend_above(ax, scans, C["dlc"])
    tidy(ax, grid_axis="x")
    return save(fig, out / "prior_narrowing.pdf")


def constraint_by_acceptance_set(scans, chains: dict[str, pd.DataFrame], params: Sequence[str], out: Path) -> Path:
    """What the data of each experiment remove inside each batch: what its yaml leaves, minus what its
    accepted sets leave."""
    names = [name for name in chains if name != "4c2h+4c4h"]        # close to each 4C alone, and no room for it
    apply_style()
    fig, axes = plt.subplots(1, len(names), figsize=(TEXT_WIDTH, max(2.8, 0.24 * len(params) + 1.1)), sharex=True,
                             sharey=True, layout="constrained", squeeze=False,
                             width_ratios=[1.16] + [1.0] * (len(names) - 1))   # the first one has the labels
    axes, width = axes[0], 0.8 / len(scans)
    for ax, name in zip(axes, names):
        remaining = chains[name].pivot(index="param", columns=["batch", "stage"], values="remaining").loc[params]
        for s, tone, dy in zip(scans, series_colours(C["exp"], len(scans)), _offsets(len(scans), width)):
            removed = (remaining[s.label, "prior"] - remaining[s.label, "posterior"]).clip(lower=0.0)
            ax.barh(np.arange(len(params)) + dy, removed, height=0.9 * width, color=tone, zorder=2)
        ax.set_title(set_label(name), fontsize=8.5)
        ax.tick_params(labelsize=7)
        _param_rows(ax, params)
        tidy(ax, grid_axis="x")
    axes[0].set_xlim(0, None)
    axes[0].xaxis.set_major_locator(mticker.MaxNLocator(3))
    _batch_legend(axes[0], scans, C["exp"], loc="lower left", bbox_to_anchor=(0.0, 1.10), ncol=len(scans),
                  columnspacing=0.9)
    fig.supxlabel("uncertainty removed by the data inside the batch", fontsize=8.5)
    return save(fig, out / "constraint_by_acceptance_set.pdf")


# ---------------------------------------------------------------------
# The parameters together
# ---------------------------------------------------------------------
def pca_spectrum_chain(scans, spectrum: pd.DataFrame, stage: str, path: Path) -> Path:
    """What each batch leaves of the variance of the first design, along its own principal directions. The
    shaded area is what the last batch removed. When the batches do not vary the same number of
    parameters, the directions are placed from 0 to 1."""
    curves = dict(list(spectrum[spectrum["stage"] == stage].groupby("batch")))
    same_width = len({len(t) for t in curves.values()}) == 1
    fig, ax, _ = new_figure(3.45, 2.55)
    ax.axhline(1.0, color="0.55", lw=1.0, ls=DASHED, zorder=1)
    for i, (s, tone) in enumerate(zip(scans, series_colours(PCA_COLOUR, len(scans)))):
        if s.label in curves:
            t = curves[s.label]
            x, y = t["direction" if same_width else "norm_rank"], t["ratio"]
            ax.plot(x, y, "-o", color=tone, lw=1.6, ms=3.6, mec="white", mew=0.45, zorder=3 + i,
                    label=s.label if same_width else f"{s.label} ({len(t)}p)")
    ax.fill_between(x, np.minimum(y, 1.0), 1.0, color=PCA_COLOUR, alpha=0.06, lw=0, zorder=0)
    ratios = pd.concat([t["ratio"] for t in curves.values()])
    ax.set_yscale("log")
    ax.set_ylim(ratios.min() * 0.72, max(1.0, ratios.max()) * 1.55)
    if same_width:
        ax.set_xlim(0.6, len(x) + 0.4)
        ax.set_xticks(range(1, len(x) + 1))
        ax.set_xlabel("eigen-direction   (1 = stiffest)", fontsize=8.5)
    else:
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("normalised rank   (0 = stiffest, 1 = sloppiest)", fontsize=8.5)
    ax.set_ylabel(f"variance left, relative\nto {scans[0].label}'s design", fontsize=8.5)
    ax.set_title("each batch's design" if stage == "prior" else f"each batch's {stage}", fontsize=8.5, color="0.30")
    _log_ticks(ax.yaxis)
    ax.legend(loc="upper left" if same_width and stage != "prior" else "lower right", fontsize=8, handlelength=1.3,
              labelspacing=0.25, ncol=2, columnspacing=1.0)
    tidy(ax, grid_axis="y")
    return save(fig, path)


def pca_free_directions(scans, summary: pd.DataFrame, stage: str, out: Path) -> Path:
    """The number of directions still free in each design (pale) and in its best fits (dark); or their
    share, when the batches do not vary the same number of parameters."""
    table = summary.set_index(["stage", "batch"])
    widths = table["n_params"]
    same_width = widths.nunique() == 1
    values = table["d_free" if same_width else "frac_free"]
    full = widths.iloc[0] if same_width else 1.0
    number = "%.1f" if same_width else "%.2f"
    pale = shade(PCA_COLOUR, 0.30)
    fig, ax, _ = new_figure(2.55, 2.35)
    for i, (s, tone) in enumerate(zip(scans, series_colours(PCA_COLOUR, len(scans)))):
        if ("prior", s.label) in values:
            bar = ax.bar(i, values["prior", s.label], width=0.80, color=pale, zorder=2)
            ax.bar_label(bar, fmt=number, padding=4, fontsize=8, color=shade(PCA_COLOUR, 0.85))
        if (stage, s.label) in values:
            bar = ax.bar(i, values[stage, s.label], width=0.40, color=tone, zorder=3)
            ax.bar_label(bar, fmt=number, padding=2, fontsize=8, zorder=4, color="0.25")
    ax.axhline(full, color="0.55", lw=1.0, ls=DASHED, zorder=1)
    ax.set_xticks(range(len(scans)))
    ax.set_xticklabels([s.label if same_width else f"{s.label}\nof {widths['prior', s.label]}" for s in scans],
                       fontsize=8.5)
    ax.set_xlim(-0.7, len(scans) - 0.3)
    ax.set_ylim(0, full * 1.22)
    ax.set_ylabel(f"free directions (of {full})" if same_width else "mean fraction of reference\nvariance remaining",
                  fontsize=8.5)
    ax.tick_params(axis="x", length=0)
    ax.legend(handles=[Patch(color=pale, label="design"), Patch(color=PCA_COLOUR, label=stage)], loc="upper right",
              fontsize=8, handlelength=1.0, labelspacing=0.25, borderpad=0.1)
    tidy(ax, grid_axis="y")
    return save(fig, out / "pca_free_directions.pdf")


def pca_stiff_plane_chain(scans, plane: pd.DataFrame, cfg, out: Path) -> Path:
    """The best fits of each batch along the two directions that the last one constrains most. The origin is
    the mean of the first design. Ellipse: two standard deviations; the points of the first and last batches."""
    rng = np.random.default_rng(cfg.seed)
    fig, ax, _ = new_figure(3.20, 2.75)
    for i, (s, tone) in enumerate(zip(scans, series_colours(PCA_COLOUR, len(scans)))):
        xy = plane.loc[plane["batch"] == s.label, ["d1", "d2"]].to_numpy()
        if len(xy) < 3:
            continue
        if s in (scans[0], scans[-1]):
            shown = xy[rng.permutation(len(xy))[:cfg.swarm_max_points]]
            ax.scatter(shown[:, 0], shown[:, 1], s=2.2, color=tone, lw=0, alpha=0.55, zorder=2 + i)
        variances, vectors = np.linalg.eigh(np.cov(xy, rowvar=False))
        width, height = 4.0 * np.sqrt(np.clip(variances[::-1], 0.0, None))
        ax.add_patch(Ellipse(xy.mean(axis=0), width, height, angle=np.degrees(np.arctan2(*vectors[::-1, 1])),
                             fill=False, edgecolor=tone, lw=1.5, zorder=6 + i, label=s.label))
    ax.axhline(0.0, color="0.82", lw=0.8, zorder=0)
    ax.axvline(0.0, color="0.82", lw=0.8, zorder=0)
    limit = 1.12 * np.abs(np.quantile(plane[["d1", "d2"]], [0.002, 0.998], axis=0)).max()
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"stiffest direction of {scans[-1].label}", fontsize=8.5)
    ax.set_ylabel(f"2nd stiffest direction of {scans[-1].label}", fontsize=8.5)
    ax.legend(loc="best", fontsize=8, handlelength=1.3, labelspacing=0.25)
    tidy(ax)
    return save(fig, out / "pca_stiff_plane_chain.pdf")


def pca_loadings_chain(scans, loadings: pd.DataFrame, stage: str, out: Path) -> Path:
    """The weight of each parameter in the two most constrained directions of each batch. Hatched: the
    direction is not identified, its weights mean nothing. Grey: a parameter that is fixed. When the
    batches do not vary the same number of parameters, each row is divided by its largest weight."""
    table = loadings[(loadings["stage"] == stage) & (loadings["direction"] <= 2)]
    labels = [s.label for s in scans if s.label in set(table["batch"])]
    params = list(dict.fromkeys(table["param"]))
    weights = table.pivot(index=["direction", "batch"], columns="param", values="loading")[params]
    identified = table.groupby(["direction", "batch"])["identified"].first()
    scaled = bool(weights.isna().any(axis=None))
    if scaled:
        weights = weights.div(weights.abs().max(axis=1), axis=0)
    limit = float(weights.abs().max(axis=None))
    colours = plt.get_cmap("RdBu_r").with_extremes(bad="0.86")
    apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(0.62 * TEXT_WIDTH, 0.68 * len(labels) + 1.25), layout="constrained",
                             sharex=True)
    for direction, ax in enumerate(axes, start=1):
        image = ax.imshow(weights.loc[direction].loc[labels], cmap=colours, vmin=-limit, vmax=limit, aspect="auto")
        for i, label in enumerate(labels):
            if not identified[direction, label]:
                ax.add_patch(Rectangle((-0.5, i - 0.5), len(params), 1, fill=False, hatch="////",
                                       edgecolor="0.45", lw=0))
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_ylabel(f"direction {direction}", fontsize=8.5)
        ax.tick_params(length=0)
    axes[1].set_xticks(range(len(params)))
    axes[1].set_xticklabels([param_label(p) for p in params], fontsize=8, rotation=45, ha="right")
    notes = [] if identified.all() else ["hatched = eigenvector not identified, loadings not readable"]
    notes += ["grey = fixed in that batch"] if scaled else []
    axes[1].set_xlabel(" · ".join(notes), fontsize=8)
    bar = fig.colorbar(image, ax=axes, fraction=0.030, pad=0.015)
    bar.set_label("signed loading, row-scaled" if scaled else "signed loading", fontsize=8.5)
    bar.ax.tick_params(labelsize=8)
    bar.outline.set_visible(False)
    return save(fig, out / "pca_loadings_chain.pdf")


def narrowing_budget(scans, budget: pd.DataFrame, out: Path) -> Path:
    """The volume that each batch removed from the first design, over all its parameters: by fixing some, by
    narrowing ranges, by the data. At the end of a bar, the mean narrowing per parameter."""
    parts = {"log10_decree_frozen": ("frozen out", shade(C["exp"], 0.22)),
             "log10_decree_range": ("range narrowed", shade(C["exp"], 0.48)),
             "log10_data": ("removed by the data", PCA_COLOUR)}
    fig, ax, _ = new_figure(4.15, max(1.9, 0.46 * len(budget) + 1.15))
    longest = 0.0
    for i, r in budget.reset_index(drop=True).iterrows():
        end = 0.0
        for column, (_, colour) in parts.items():
            ax.barh(i, -r[column], left=end, height=0.62, color=colour, zorder=2)
            end -= r[column]
        longest = max(longest, end)
        ax.annotate(f"×{r['shrink_per_param']:.2f} / param", xy=(end, i), xytext=(5, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7.5, color="0.30")
        if r["n_frozen"]:
            ax.annotate(f"{r['n_frozen']}/{r['d_ref']} frozen", xy=(0, i), xytext=(4, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=7, color="0.35", zorder=3)
    ax.set_yticks(range(len(budget)))
    ax.set_yticklabels(budget["batch"], fontsize=8.5)
    ax.set_ylim(len(budget) - 0.5, -0.5)
    ax.set_xlim(0, longest * 1.30)
    ax.set_xlabel(f"decades of joint volume removed from {scans[0].label}'s design\n"
                  f"(all {budget['d_ref'].iloc[0]} of its parameters)", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(color=colour, label=label) for label, colour in parts.values()], loc="lower left",
              bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=7.5, handlelength=1.0, columnspacing=0.9)
    tidy(ax, grid_axis="x")
    return save(fig, out / "narrowing_budget.pdf")
