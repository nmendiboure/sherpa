from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from sherpa.analysis.compare.load import JOINT
from sherpa.analysis.compare.metrics import top_p_values
from sherpa.analysis.figures.style import (C, TEXT_WIDTH, channel_colour, new_figure, param_label,
                                           save, series_colours, series_shades, set_label, shade,
                                           tidy)

# The one hue the batch series is allowed to spend, and only on the PCA figures (see the module
# docstring). A carmine, deliberately NOT the palette's vermillion: that one is DLE, and on the
# assembled figure a panel in DLE's colour reads as a panel about DLE. Change this one string to
# move the whole set to another hue -- C["dlc"] blue and C["4c2h"] green are equally legible, and
# equally in collision with an observable, so the choice is which collision you prefer.
PCA_HUE = "#C1272D"


def _shades(views) -> List[float]:
    return series_shades(len(views))


def _tone(colour, shades, i):
    """Member i of a batch series in `colour`: the shared light-to-dark ladder (series_colours),
    which also drifts in hue so neighbouring batches stay apart. `shades` only sets its length."""
    return series_colours(colour, len(shades))[i]


def _batch_legend(ax, views, shades, *, base=None, **kw):
    """The one legend a standalone figure needs when its columns are not already the batches."""
    base = C["neutral"] if base is None else base
    return ax.legend(handles=[mpatches.Patch(color=_tone(base, shades, i)) for i in range(len(shades))],
                     labels=[v.label for v in views], fontsize=8, handlelength=1.0,
                     labelspacing=0.25, **kw)


def _plain_log_ticks(axis) -> None:
    """Plain numbers on a log axis, majors AND minors. Over the range these figures live on
    (about a decade of chi^2 ratios) matplotlib labels the minor ticks too, and left alone it
    prints `6 x 10^-1` next to `1`, which is two notations for one axis."""
    fmt = mticker.FuncFormatter(lambda v, _: f"{v:g}")
    axis.set_major_formatter(fmt)
    axis.set_minor_formatter(fmt)


def _decade_ticks(axis, *, dense: bool = False) -> None:
    """1-2-3-5 per decade, or every unit when `dense`. The default locator labels every minor
    tick over the ~1.5 decades the four observables span, which is ten labels stacked on a 2 cm
    axis; over the half-decade the summed chi^2 spans it leaves only two."""
    subs = tuple(float(s) for s in range(1, 10)) if dense else (1.0, 2.0, 3.0, 5.0)
    axis.set_major_locator(mticker.LogLocator(base=10, subs=subs, numticks=15))
    axis.set_minor_locator(mticker.NullLocator())
    _plain_log_ticks(axis)


def swarm_offsets(values: np.ndarray, *, log: bool, n_bins: int = 40) -> np.ndarray:
    """Beeswarm x-offsets in [-1, 1]: values are binned along y and spread symmetrically inside
    their bin, the fullest bin spanning the full width. A histogram drawn as points, so the shape
    of the top-p% (one tight cluster? a long tail?) is visible where a box plot would show two
    numbers -- and every point is still an individual simulation.

    Deterministic, so re-running the figure cannot reshuffle the cloud and invite a reader to see
    a change that is only jitter."""
    v = np.asarray(values, float)
    if v.size == 0:
        return v
    t = np.log10(np.clip(v, 1e-12, None)) if log else v
    lo, hi = float(t.min()), float(t.max())
    b = (np.zeros(t.size, int) if hi <= lo
         else np.clip(((t - lo) / (hi - lo) * n_bins).astype(int), 0, n_bins - 1))
    counts = np.bincount(b, minlength=n_bins)
    dense = float(counts.max())
    off = np.zeros(t.size)
    for k in np.flatnonzero(counts):
        idx = np.flatnonzero(b == k)
        span = counts[k] / dense
        off[idx] = np.linspace(-span, span, idx.size) if idx.size > 1 else 0.0
    return off


def _swarm_column(ax, x0: float, vals: np.ndarray, colour, *, half_width: float, rng,
                  max_points: int, block_lw: float = 5.0) -> bool:
    """One column of a top-p% swarm: the q10-q90 block behind, the points, the median bar.

    The block and the bar are computed on the FULL slice and the points are a uniform seeded
    sample of it, so sub-sampling changes the ink and never a statistic. Returns whether it
    sub-sampled."""
    q10, q50, q90 = np.quantile(vals, [0.10, 0.50, 0.90])
    ax.plot([x0, x0], [q10, q90], color=shade(colour, 0.40), lw=block_lw,
            solid_capstyle="butt", zorder=1)
    cut = vals.size > int(max_points)
    draw = vals[np.sort(rng.choice(vals.size, int(max_points), replace=False))] if cut else vals
    # Vector, not rasterized: cfg.swarm_max_points already bounds a column to a few hundred
    # markers, so keeping them as real paths costs little and stays sharp at any zoom -- unlike
    # the thousands-of-points background scatters in the single-batch acceptance figures, which
    # rasterize on purpose to keep the file small.
    ax.scatter(x0 + half_width * swarm_offsets(draw, log=True), draw, s=1.8, color=colour, lw=0,
               alpha=0.85, zorder=2)
    ax.plot([x0 - half_width * 1.15, x0 + half_width * 1.15], [q50, q50], color=C["exp"], lw=1.5,
            zorder=3, solid_capstyle="butt")
    return cut


# --------------------------------------------------------------------------- #
# precision
# --------------------------------------------------------------------------- #

def chi2_top_p_swarm(views, channels: Sequence[str], cfg, out: Path) -> List[Path]:
    """Every top-p% fit of every batch, in units of its observable's own acceptance threshold.

    Dividing by chi2_{n,0.95} is what puts four unrelated chi^2 scales (a 6-timepoint curve, a
    4-timepoint curve, two 16-chromosome profiles) on one axis: 1.0 means "at the edge of what
    this observable can still accept" for all four. It rescales, it does not re-weight -- the
    ranking inside a column is exactly the ranking the fit stage wrote.
    """
    rng = np.random.default_rng(int(cfg.seed))
    shades = _shades(views)
    # A narrow gap: the four groups are already separated by their bold coloured header and by
    # the batch tick labels underneath, so the whitespace between them was carrying no
    # information -- just page space a panel figure cannot spare.
    gap, seen = 0.4, []
    width = len(views) + gap
    fig, ax, _ = new_figure(5.30, 2.35)
    ax.axhline(1.0, color=C["exp"], lw=1.1, ls=(0, (4, 2)), zorder=4)
    for ci, ch in enumerate(channels):
        col = channel_colour(ch)
        for bi, v in enumerate(views):
            vals = top_p_values(v, ch, cfg.p_point) / float(v.thresholds[ch])
            seen += [float(vals.min()), float(vals.max())]
            _swarm_column(ax, ci * width + bi, vals, _tone(col, shades, bi), half_width=0.38,
                          rng=rng, max_points=cfg.swarm_max_points)
    ax.set_yscale("log")
    # Limits from the data plus the acceptance line, not from matplotlib's padding: on a log axis
    # an auto range rounds out to the next decade and leaves a third of the panel empty under the
    # cloud, which reads as room the fits could still fall into.
    ax.set_ylim(min(seen) * 0.82, max(1.0, max(seen)) * 1.25)
    ax.set_xticks([ci * width + bi for ci in range(len(channels)) for bi in range(len(views))])
    ax.set_xticklabels([v.label for _ in channels for v in views], fontsize=7.5)
    ax.set_xlim(-0.9, (len(channels) - 1) * width + len(views) - 1 + 0.9)
    for ci, ch in enumerate(channels):
        ax.annotate(set_label(ch), xy=(ci * width + (len(views) - 1) / 2, 1.0),
                    xycoords=("data", "axes fraction"), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9,
                    color=channel_colour(ch), fontweight="bold")
    ax.set_ylabel(f"$\\chi^2$ of the best {cfg.p_point:g}%" + "\n($\\chi^2_{95\\%}$ units)",
                  fontsize=8.5)
    _decade_ticks(ax.yaxis)
    ax.tick_params(axis="x", length=0)
    tidy(ax, grid_axis="y")
    return [save(fig, Path(out) / "chi2_top_p_swarm.pdf")]


def joint_chi2_top_p(views, cfg, out: Path) -> List[Path]:
    """The same top-p% question on the SUMMED chi^2 over all four observables -- one number per
    simulation, one column per batch.

    Kept as its own figure and not folded into the swarm: 4C 2h and 4C 4h are the same assay at
    two times, so their degrees of freedom over-count and this threshold is permissive. It is the
    right figure to show a single quantity converging, and the wrong one to claim acceptance
    from.
    """
    if not all(f"d_{JOINT}" in v.scores.columns and JOINT in v.thresholds for v in views):
        return []
    rng = np.random.default_rng(int(cfg.seed))
    shades = _shades(views)
    fig, ax, _ = new_figure(2.90, 2.55)
    ax.axhline(1.0, color=C["exp"], lw=1.1, ls=(0, (4, 2)), zorder=4)
    for bi, v in enumerate(views):
        vals = top_p_values(v, JOINT, cfg.p_point) / float(v.thresholds[JOINT])
        _swarm_column(ax, bi, vals, _tone(C["exp"], shades, bi), half_width=0.30, rng=rng,
                      max_points=cfg.swarm_max_points, block_lw=7.0)
    ax.set_yscale("log")
    ax.set_xticks(range(len(views)))
    ax.set_xticklabels([v.label for v in views], fontsize=8.5)
    ax.set_xlim(-0.6, len(views) - 0.4)
    ax.set_ylabel(f"summed $\\chi^2$ of the best {cfg.p_point:g}%" + "\n($\\chi^2_{95\\%}$ units)",
                  fontsize=8.5)
    _decade_ticks(ax.yaxis, dense=True)   # the summed chi^2 spans half a decade, not one and a half
    ax.tick_params(axis="x", length=0)
    tidy(ax, grid_axis="y")
    return [save(fig, Path(out) / "joint_chi2_top_p.pdf")]


def chi2_distribution_full_design(views, channels: Sequence[str], out: Path) -> List[Path]:
    """The WHOLE design, not its best p%: the cumulative share of each batch below a given chi^2.
    A top-p% figure could be produced by a batch that got luckier in its tail; this shows whether
    the entire population moved. The dashed line is the acceptance threshold, so where a curve
    crosses it is the accepted share read off a curve."""
    fig, axes = plt.subplots(1, len(channels), figsize=(TEXT_WIDTH, 2.05), layout="constrained")
    axes = np.atleast_1d(axes)
    shades = _shades(views)
    for ax, ch in zip(axes, channels):
        col = channel_colour(ch)
        for bi, v in enumerate(views):
            d = np.sort(v.scores[f"d_{ch}"].to_numpy(float))
            d = d[np.isfinite(d)]
            ax.plot(d, np.arange(1, d.size + 1) / d.size, color=_tone(col, shades, bi), lw=1.3,
                    label=v.label)
        ax.axvline(views[0].thresholds[ch], color=C["exp"], lw=1.0, ls=(0, (4, 2)))
        ax.set_xscale("log")
        ax.set_title(set_label(ch), fontsize=9, color=col)
        ax.set_xlabel("$\\chi^2$ to WT", fontsize=8.5)
        ax.tick_params(labelsize=7.5)
        tidy(ax, grid_axis="y")
    axes[0].set_ylabel("share of the design below", fontsize=8.5)
    axes[0].legend(loc="lower right", fontsize=7.5, handlelength=1.2)
    return [save(fig, Path(out) / "chi2_distribution_full_design.pdf")]


# --------------------------------------------------------------------------- #
# yield
# --------------------------------------------------------------------------- #

def acceptance_yield(views, channels: Sequence[str], acc: pd.DataFrame, out: Path) -> List[Path]:
    """The share of each design below the acceptance threshold, per observable and for all of
    them at once.

    The counted version of the convergence, and the part a shrinking best-of cannot show: a batch
    could tighten its best 5% while still wasting 95% of its budget. The last group is the
    CONJUNCTION -- every observable accepted at once -- and it is grey because it belongs to no
    single observable.
    """
    if not len(acc):
        return []
    sets = list(channels) + ([JOINT] if JOINT in set(acc["set"]) else [])
    shades = _shades(views)
    w = 0.8 / len(views)
    fig, ax, _ = new_figure(3.40, 2.55)
    for si, s in enumerate(sets):
        base = channel_colour(s, C["neutral"]) if s in channels else C["neutral"]
        for bi, v in enumerate(views):
            sub = acc[(acc["batch"] == v.label) & (acc["set"] == s)]
            if not len(sub):
                continue
            frac = 100.0 * float(sub["frac_accept"].iloc[0])
            x = si + (bi - (len(views) - 1) / 2) * w
            ax.bar(x, frac, width=w * 0.92, color=_tone(base, shades, bi), zorder=2)
            if bi == len(views) - 1:            # only the last of a group, or the labels collide
                ax.annotate(f"{frac:.0f}%", xy=(x, frac), xytext=(0, 2),
                            textcoords="offset points", ha="center", va="bottom", fontsize=7,
                            color="0.25")
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([set_label(s) if s != JOINT else "all four" for s in sets],
                       fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("share of the design accepted (%)", fontsize=8.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(sets) - 0.4)
    _batch_legend(ax, views, shades, loc="upper left")
    tidy(ax, grid_axis="y")
    return [save(fig, Path(out) / "acceptance_yield.pdf")]


# --------------------------------------------------------------------------- #
# constraint
# --------------------------------------------------------------------------- #

def constraint_chain(views, chain: pd.DataFrame, params: Sequence[str], out: Path, *,
                     name: str = "constraint_chain", posterior_stage: str = "posterior",
                     posterior_legend: str = "posterior") -> List[Path]:
    """Per parameter, per batch: a segment from what the batch's PRIOR still covers of the
    REFERENCE design's uncertainty (open marker) down to what its second stage leaves (filled
    marker). The reference design is simply the first batch given on the command line -- the one
    nothing had yet been learned from, labelled `views[0].label` (B1 by default) -- and it is the
    fixed yardstick every later batch, prior and posterior alike, is measured against.

    The two ends are two different mechanisms and the figure refuses to merge them. The open end
    moving left from one batch to the next is the modeller narrowing the YAML -- a parameter
    frozen to a single value lands on 0 because the chain decided so. The LENGTH of a segment is
    what the second stage removed on top of that, inside that batch.

    The axis is entropy relative to the reference design AT THE SAME SAMPLE SIZE, so 1.0 is "as
    free as before anything was learned" for every parameter whatever its grid, and the arithmetic
    that makes a small sample look constrained purely because it is small is divided out.

    By default the second stage is the batch's chi2_95%-accepted set (`entropy_chain`'s default).
    Pass `posterior_stage`/`posterior_legend` to draw a `chain` built with a different one instead
    (metrics.entropy_chain(..., posterior_sample=..., posterior_label=...) -- e.g. metrics.top_p_sample,
    which measures constraint at a FIXED selectivity instead of the chi2_95% line: that line's own
    selectivity drifts as a design narrows (1% of a first batch, 30%+ once earlier batches have
    already centred it), so late in a campaign it can stop discriminating a parameter the best
    fits still clearly prefer -- see the docstring of top_p_sample.
    """
    # A higher floor than elsewhere: these are 2 pt segments, not filled bars, and the palest of
    # three greys disappears at that width.
    shades = series_shades(len(views), floor=0.52)
    step = 1.0 / (len(views) + 1)
    # Grey-to-black, not one of the palette's hues: this figure is about PARAMETERS, and every
    # saturated colour in the set already means an observable.
    base = C["exp"]
    fig, ax, _ = new_figure(3.55, max(2.8, 0.28 * len(params) + 1.0))
    for pi, p in enumerate(params):
        posts = []                          # (x, y) of this row's posterior dots, batch order
        for bi, v in enumerate(views):
            y = pi + (bi - (len(views) - 1) / 2) * step
            g = chain[(chain["batch"] == v.label) & (chain["param"] == p)].set_index("stage")
            pri = float(g.loc["prior", "remaining"]) if "prior" in g.index else np.nan
            post = (float(g.loc[posterior_stage, "remaining"])
                   if posterior_stage in g.index else np.nan)
            col = _tone(base, shades, bi)
            if np.isfinite(pri):
                ax.plot([post if np.isfinite(post) else pri, pri], [y, y], color=col, lw=2.0,
                        solid_capstyle="butt", zorder=2)
                # The prior ring is drawn LARGER than the posterior dot, and stays on top of it
                # in z-order too: a batch whose data adds nothing beyond its own (already
                # narrowed) prior has posterior == prior, and a same-size marker there would
                # paint over the ring and erase the "no further shrinkage" reading entirely --
                # exactly the parameters (r_off1, r_on, r_dloop, tau_open, r_off2, r_jump2 in the
                # last link of this chain) where that erasure would hide the finding, not just
                # the marker.
                ax.plot([pri], [y], "o", ms=5.2, mfc="white", mec=col, mew=1.1, zorder=4)
            if np.isfinite(post):
                ax.plot([post], [y], "o", ms=2.6, color=col, mec="white", mew=0.35, zorder=5)
                posts.append((post, y))
        if len(posts) > 1:
            # The B1->B2->B3 trajectory itself, not just three isolated dots to compare by eye:
            # thin and behind everything, a path to follow rather than a shade to decode.
            xs, ys = zip(*posts)
            ax.plot(xs, ys, "-", color="0.75", lw=0.8, zorder=1)
    ax.axvline(1.0, color="0.55", lw=1.0, ls=(0, (4, 2)), zorder=0)
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels([param_label(p) for p in params], fontsize=8.5)
    ax.set_ylim(len(params) - 0.5, -0.5)
    ax.set_xlim(-0.04, 1.10)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(f"uncertainty left, relative to {views[0].label}'s prior", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    marks = ax.legend(handles=[plt.Line2D([], [], ls="none", marker="o", mfc="white", mec=base,
                                          mew=1.1, ms=5.2),
                               plt.Line2D([], [], ls="none", marker="o", mfc=base, mec="white",
                                          ms=2.6)],
                      labels=["prior", posterior_legend], loc="lower right",
                      bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8, handlelength=1.0,
                      columnspacing=0.9)
    ax.add_artist(marks)
    _batch_legend(ax, views, shades, base=base, loc="lower left", bbox_to_anchor=(0.0, 1.01),
                  ncol=len(views), columnspacing=0.9)
    tidy(ax, grid_axis="x")
    return [save(fig, Path(out) / f"{name}.pdf")]


def prior_narrowing(views, chain: pd.DataFrame, params: Sequence[str], out: Path) -> List[Path]:
    """The YAML chain made explicit: the q10-q90 span each batch's DESIGN covers of the common
    frame, per parameter. constraint_chain reads this as one number (an entropy); this is the
    interval itself, so a range that narrowed and MOVED is distinguishable from one that only
    narrowed -- the two look the same in any single scalar."""
    shades = _shades(views)
    fig, ax, _ = new_figure(3.55, max(2.8, 0.28 * len(params) + 1.0))
    step = 1.0 / (len(views) + 1)
    for pi, p in enumerate(params):
        for bi, v in enumerate(views):
            g = chain[(chain["batch"] == v.label) & (chain["param"] == p)
                      & (chain["stage"] == "prior")]
            if not len(g):
                continue
            r = g.iloc[0]
            y = pi + (bi - (len(views) - 1) / 2) * step
            c = _tone(C["dlc"], shades, bi)
            if float(r["u_span"]) < 0.01:
                # A parameter the batch FROZE has a zero-width range, and a zero-width bar is an
                # invisible one: the strongest decision the chain made would be the only thing
                # the figure does not draw. It gets a marker instead.
                ax.plot([r["u_median"]], [y], "D", ms=3.2, color=c, mec="white", mew=0.4, zorder=3)
                continue
            ax.plot([r["u_q10"], r["u_q90"]], [y, y], color=c, lw=3.2, solid_capstyle="butt",
                    zorder=2)
            ax.plot([r["u_median"]], [y], "|", color="white", ms=4, mew=1.0, zorder=3)
    ax.set_yticks(range(len(params)))
    ax.set_yticklabels([param_label(p) for p in params], fontsize=8.5)
    ax.set_ylim(len(params) - 0.5, -0.5)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("position in the common range\n(normalized for each parameter)", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _batch_legend(ax, views, shades, base=C["dlc"], loc="lower left", bbox_to_anchor=(0.0, 1.01),
                  ncol=len(views), columnspacing=0.9)
    tidy(ax, grid_axis="x")
    return [save(fig, Path(out) / "prior_narrowing.pdf")]


def constraint_by_acceptance_set(views, chains: Dict[str, pd.DataFrame], params: Sequence[str],
                                 out: Path) -> List[Path]:
    """Which OBSERVABLE carries a parameter's constraint, at each link of the chain. Which one it
    is changes with the acceptance set (that is what the single-batch constraint_map shows), so
    this says whether the campaign's shrinkage rests on one experiment or on all of them
    agreeing -- and a constraint carried by one alone is the fragile kind.

    The bar is what the DATA removed inside the batch: the batch's prior `remaining` minus its
    posterior's, not the posterior's own level. Absolute level would credit this figure with
    every narrowing the modeller had already made in the YAML -- a parameter frozen in a previous
    batch would show a full bar in every set at once, which is precisely the thing this figure
    exists to distinguish.
    """
    if not chains:
        return []
    tags = list(chains)
    # The first column carries the parameter labels inside its own share of the width, so without
    # a wider ratio its AXES comes out narrower than the others -- and with a shared x axis that
    # makes the same bar length mean two different numbers across the row, which is the one thing
    # this figure must not do.
    fig, axes = plt.subplots(1, len(tags), figsize=(TEXT_WIDTH, max(2.8, 0.24 * len(params) + 1.1)),
                             layout="constrained", sharey=True, sharex=True,
                             gridspec_kw={"width_ratios": [1.16] + [1.0] * (len(tags) - 1)})
    axes = np.atleast_1d(axes)
    shades = _shades(views)
    w = 0.8 / len(views)
    for ax, tag in zip(axes, tags):
        ch = chains[tag]
        for pi, p in enumerate(params):
            for bi, v in enumerate(views):
                g = ch[(ch["batch"] == v.label) & (ch["param"] == p)].set_index("stage")
                if not {"prior", "posterior"} <= set(g.index):
                    continue
                gain = float(g.loc["prior", "remaining"]) - float(g.loc["posterior", "remaining"])
                if not np.isfinite(gain):
                    continue
                ax.barh(pi + (bi - (len(views) - 1) / 2) * w, max(gain, 0.0), height=w * 0.9,
                        color=_tone(C["exp"], shades, bi), zorder=2)
        ax.set_title(set_label(tag), fontsize=8.5)
        ax.tick_params(labelsize=7)
        tidy(ax, grid_axis="x")
    axes[0].set_xlim(0, None)
    axes[0].xaxis.set_major_locator(mticker.MaxNLocator(3))
    axes[0].set_yticks(range(len(params)))
    axes[0].set_yticklabels([param_label(p) for p in params], fontsize=8)
    axes[0].set_ylim(len(params) - 0.5, -0.5)
    _batch_legend(axes[0], views, shades, base=C["exp"], loc="lower left",
                  bbox_to_anchor=(0.0, 1.10), ncol=len(views), columnspacing=0.9)
    for ax in axes:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.supxlabel("uncertainty removed by the data inside the batch", fontsize=8.5)
    return [save(fig, Path(out) / "constraint_by_acceptance_set.pdf")]


# --------------------------------------------------------------------------- #
# constraint, read jointly: the PCA of each link
# --------------------------------------------------------------------------- #

def _pca_stage(spec: pd.DataFrame, stage: str) -> pd.DataFrame:
    return spec[spec["stage"] == stage] if len(spec) else spec


def pca_spectrum_chain(views, spec: pd.DataFrame, out: Path, *, stage: str = "posterior",
                       title: Optional[str] = None, legend_loc: Optional[str] = None,
                       x_norm: bool = False, name: str = "pca_spectrum_chain") -> List[Path]:
    """One curve per batch: what is left of the REFERENCE design's spread along each principal
    direction of that link, stiffest first.

    Not interchangeable with constraint_chain, which projects onto each parameter AXIS instead of
    onto the ensemble's own directions. A posterior shaped like a thin tilted sheet -- every
    parameter still spread over most of its range, only one COMBINATION pinned -- is a flat row in
    constraint_chain and a collapsed left end here. That's the actual shape a sloppy model's
    posterior takes, and why a campaign can look like it learned nothing parameter by parameter
    while having removed most of its starting volume.

    The axis is variance relative to what the reference design scores along its own k-th direction
    at the same sample size (same finite-sample correction as constraint_chain, and it matters more
    here: an empirical covariance from n rows in d dimensions splays its eigenvalues by ~sqrt(d/n)
    even on an isotropic cloud, so without it the batch with fewest accepted sims would look
    stiffest). A curve at 1.0 is a direction as free as the original design; the shaded band is
    what the campaign removed by its last link.

    Drawn on the top-p% stage by default, or `prior` -- the same two-stage split as
    constraint_chain, except it can't be a segment here since a prior direction and a posterior
    direction are different directions with no line between them. The reference batch's own prior
    curve is flat at 1.0 by construction and is drawn anyway, so the reference is visible.

    `x_norm` puts rank on [0, 1] instead of 1..d. The integer index is the truer axis whenever
    every link has the same width -- direction 3 IS direction 3, the same count of the same space
    -- and it stays the default there. It stops being true the moment the links differ: a link
    measured on nine parameters and one measured on seven have no third direction in common, and
    an integer axis would silently pair them. When the table itself says the widths differ this
    switches over on its own; `x_norm=True` forces it.
    """
    sub = _pca_stage(spec, stage)
    if not len(sub):
        return []
    # Not an option the caller has to remember to pass: a mixed-width spectrum drawn on an integer
    # axis is wrong, and the table knows which it is.
    widths = sorted({int(k) for k in sub["n_params"].unique()})
    x_norm = bool(x_norm or len(widths) > 1)
    cols = series_colours(PCA_HUE, len(views))
    fig, ax, _ = new_figure(3.45, 2.55)
    ax.axhline(1.0, color="0.55", lw=1.0, ls=(0, (4, 2)), zorder=1)
    curves, seen = {}, []
    for bi, v in enumerate(views):
        g = sub[sub["batch"] == v.label].sort_values("direction")
        if not len(g):
            continue
        xcol = "norm_rank" if (x_norm and "norm_rank" in g.columns) else "direction"
        x, y = g[xcol].to_numpy(float), g["ratio"].to_numpy(float)
        curves[v.label] = (x, y)
        seen += [float(np.nanmin(y)), float(np.nanmax(y))]
        # The width goes in the legend entry whenever it is not the same for every link: the
        # curves are then three different counts of three different spaces, and the reader has to
        # be told which is which before comparing their shapes.
        lab = v.label if len(widths) == 1 else f"{v.label} ({int(g['n_params'].iloc[0])}p)"
        ax.plot(x, y, "-o", color=cols[bi], lw=1.6, ms=3.6, mec="white", mew=0.45,
                zorder=3 + bi, label=lab)
    if not curves:
        return []
    # Filled from the reference line down to the LAST link only. Shading every batch would stack
    # four translucent bands into a gradient that says nothing; one band answers the question the
    # figure is for -- how much of the original design is gone by the end of the chain.
    xl, yl = curves[list(curves)[-1]]
    ax.fill_between(xl, np.clip(yl, None, 1.0), 1.0, color=PCA_HUE, alpha=0.06, lw=0, zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(min(seen) * 0.72, max(1.0, max(seen)) * 1.55)
    if x_norm:
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("normalised rank   (0 = stiffest, 1 = sloppiest)", fontsize=8.5)
    else:
        ax.set_xlim(0.6, max(len(x) for x, _ in curves.values()) + 0.4)
        ax.set_xticks(sorted({int(k) for x, _ in curves.values() for k in x}))
        ax.set_xlabel("eigen-direction   (1 = stiffest)", fontsize=8.5)
    # The SAME label on the prior version of this figure, deliberately: the two plot one quantity
    # against one reference, and that is what makes them superposable. What differs between them is
    # the CLOUD measured, so that is what the title names and the axis does not.
    ax.set_ylabel(f"variance left, relative\nto {views[0].label}'s design", fontsize=8.5)
    ax.set_title(title if title is not None
                 else ("each batch's design" if stage == "prior" else f"each batch's {stage}"),
                 fontsize=8.5, color="0.30")
    _decade_ticks(ax.yaxis)
    # Upper left is free where the curves climb out of a low first direction. On the prior stage
    # the reference batch is flat at 1 and runs straight through that corner, so the caller moves
    # the legend rather than the figure quietly overprinting its own control curve.
    # Upper left is free where the curves climb out of a low stiff end -- but only on the integer
    # axis, where they climb across the whole panel. Normalised, they reach 1 well before the
    # right edge and the free corner moves to the bottom right.
    ax.legend(loc=legend_loc or ("lower right" if (stage == "prior" or x_norm) else "upper left"),
              fontsize=8, handlelength=1.3, labelspacing=0.25, ncol=2, columnspacing=1.0)
    tidy(ax, grid_axis="y")
    return [save(fig, Path(out) / f"{name}.pdf")]


def pca_free_directions(views, spec: pd.DataFrame, out: Path, *, stage: str = "posterior",
                        prior_stage: Optional[str] = "prior",
                        name: str = "pca_free_directions") -> List[Path]:
    """The spectrum as ONE number per batch: how many directions' WORTH of the reference design's
    freedom each link still has, for the batch's DESIGN and for its best fits, on one axis.

    Sum of the per-direction ratios pca_spectrum_chain draws, each clipped at 1: runs from d (a
    link that learned nothing) down to 0 (a point). A sum rather than a count under some cut,
    because a cut is a number nobody can defend -- halving four directions and pinning two flat are
    different findings that any threshold would either tie or miss.

    Two bars per batch, pale wide = the design the modeller drew, dark narrow = what's left once
    the data spoke, on a shared centre -- the whole prior/posterior split of the campaign in one
    panel.

    Drawn as a bar inside a bar, not a stack, on purpose: a stack would read as
    `design = posterior + what the data removed`, but the two ends are sums over two DIFFERENT
    eigenbases, so their difference is a before-and-after, not a partition. (The exact
    decomposition is the volume one, `log10_volume`, a determinant with no basis dependence.) Two
    bars state before and after and claim nothing about how the gap splits.

    Pass `prior_stage=None` for the posterior alone, which is what this figure drew before.

    When the links do NOT all have the same width -- a chain that froze parameters gradually, so
    that its middle links are measured on more of them -- a count of directions is no longer one
    axis: the same bar height means "3 of 9" at one link and "3 of 7" at the next. The figure then
    plots the SHARE instead (d_free / d, the full-freedom line at 1) and prints the count it came
    from on each bar, so nothing is lost and nothing is silently compared.
    """
    sub = _pca_stage(spec, stage)
    if not len(sub):
        return []
    pri = _pca_stage(spec, prior_stage) if prior_stage else pd.DataFrame()
    cols = series_colours(PCA_HUE, len(views))
    widths = sorted({int(k) for k in sub["n_params"].unique()})
    frac = len(widths) > 1
    col_free = "frac_free" if frac else "d_free"
    d = 1.0 if frac else float(widths[0])
    fig, ax, _ = new_figure(2.55 if len(pri) else 2.10, 2.35)
    drawn = 0
    for bi, v in enumerate(views):
        g = sub[sub["batch"] == v.label]
        if not len(g):
            continue
        gp = pri[pri["batch"] == v.label] if len(pri) else pri
        if len(gp):
            fp = float(gp[col_free].iloc[0])
            # One tint of the hue for every design bar, not a tint of each batch's own shade.
            # Tinting an already-pale shade compounds the two and the first batch's bar comes out
            # as a ghost; and the design bars are one category, so reading them as one colour with
            # the chain order carried by the dark bars in front is the clearer split.
            ax.bar(bi, fp, width=0.80, color=shade(PCA_HUE, 0.30), zorder=2)
            ax.annotate(f"{fp:.2f}" if frac else f"{fp:.1f}", xy=(bi, fp), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8,
                        color=shade(PCA_HUE, 0.85))
        f = float(g[col_free].iloc[0])
        ax.bar(bi, f, width=0.40, color=cols[bi], zorder=3)
        # White on the bar it labels, except where that bar is too pale to carry it. The series
        # runs light to dark, so the first link's own colour cannot hold white text.
        lum = 0.2126 * cols[bi][0] + 0.7152 * cols[bi][1] + 0.0722 * cols[bi][2]
        ax.annotate(f"{f:.2f}" if frac else f"{f:.1f}", xy=(bi, f), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8, zorder=4,
                    color=("0.25" if lum > 0.55 else "white") if len(pri) else "0.25")
        if frac:
            # The width the share was taken over, under the tick: without it a bar at 0.22 could
            # be 2 of 9 or 1.5 of 7, and the difference is the whole point of a gradual chain.
            ax.annotate(f"of {int(g['n_params'].iloc[0])}", xy=(bi, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -20), textcoords="offset points", ha="center", va="top",
                        fontsize=7, color="0.45")
        drawn += 1
    if not drawn:
        return []
    # The full-freedom line is the reference the bars are read against, and it is d exactly: the
    # reference design's own prior scores 1 on every one of its d directions by construction.
    ax.axhline(d, color="0.55", lw=1.0, ls=(0, (4, 2)), zorder=1)
    ax.set_xticks(range(len(views)))
    ax.set_xticklabels([v.label for v in views], fontsize=8.5)
    ax.set_xlim(-0.7, len(views) - 0.3)
    ax.set_ylim(0, d * 1.22)
    ax.set_ylabel("mean fraction of reference\nvariance remaining" if frac
                  else f"free directions (of {int(d)})", fontsize=8.5)
    ax.tick_params(axis="x", length=0)
    if len(pri):
        base = cols[-1]
        ax.legend(handles=[mpatches.Patch(color=shade(PCA_HUE, 0.30)), mpatches.Patch(color=base)],
                  labels=["design", "best 5%"], loc="upper right", fontsize=8, handlelength=1.0,
                  labelspacing=0.25, borderpad=0.1)
    tidy(ax, grid_axis="y")
    return [save(fig, Path(out) / f"{name}.pdf")]


def pca_stiff_plane_chain(views, plane: pd.DataFrame, cfg, out: Path, *,
                          name: str = "pca_stiff_plane_chain") -> List[Path]:
    """Every link's best fits in ONE fixed plane -- the two directions the LAST link pins hardest.

    What a spectrum cannot show: the campaign narrowed the allowed region AND moved it, and a
    variance has no way to tell those apart. Here the ellipse's size is the narrowing and the
    distance of its centre from the origin is the move, both against the design the campaign
    started from (the origin IS the reference design's mean).

    Every batch gets a 2-sigma ellipse; only the first and the last also get their points, because
    four overlapping clouds are one grey cloud and the pair that carries the comparison is the one
    the reader is asked to make.
    """
    if not len(plane):
        return []
    rng = np.random.default_rng(int(cfg.seed))
    cols = series_colours(PCA_HUE, len(views))
    ends = {views[0].label, views[-1].label}
    fig, ax, _ = new_figure(3.20, 2.75)
    for bi, v in enumerate(views):
        g = plane[plane["batch"] == v.label]
        if len(g) < 3:
            continue
        xy = g[["d1", "d2"]].to_numpy(float)
        col = cols[bi]
        if v.label in ends:
            draw = xy[rng.choice(xy.shape[0], int(cfg.swarm_max_points), replace=False)] \
                if xy.shape[0] > int(cfg.swarm_max_points) else xy
            ax.scatter(draw[:, 0], draw[:, 1], s=2.2, color=col, lw=0, alpha=0.55, zorder=2 + bi)
        w, V = np.linalg.eigh(np.cov(xy, rowvar=False))
        w = np.clip(w, 0.0, None)
        ax.add_patch(mpatches.Ellipse(xy.mean(axis=0), *(2 * 2.0 * np.sqrt(w[::-1])),
                                      angle=float(np.degrees(np.arctan2(V[1, -1], V[0, -1]))),
                                      fill=False, edgecolor=col, lw=1.5, zorder=6 + bi,
                                      label=v.label))
    ax.axhline(0.0, color="0.82", lw=0.8, zorder=0)
    ax.axvline(0.0, color="0.82", lw=0.8, zorder=0)
    # Square, equal-aspect, and centred on the ORIGIN rather than on the ink: the two axes are the
    # same unit-cube distance, so an aspect that stretched one would turn a round posterior into an
    # elongated one -- and the origin is the reference design's mean, i.e. the thing every offset
    # is an offset FROM, so it belongs at the centre and not wherever the clouds leave it.
    r = 1.12 * float(np.nanmax(np.abs(np.quantile(plane[["d1", "d2"]].to_numpy(float),
                                                  [0.002, 0.998], axis=0))))
    ax.set_xlim(-r, r)
    ax.set_ylim(-r, r)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"stiffest direction of {views[-1].label}", fontsize=8.5)
    ax.set_ylabel(f"2nd stiffest direction of {views[-1].label}", fontsize=8.5)
    ax.legend(loc="best", fontsize=8, handlelength=1.3, labelspacing=0.25)
    tidy(ax)
    return [save(fig, Path(out) / f"{name}.pdf")]


def pca_loadings_chain(views, loads: pd.DataFrame, out: Path, *, stage: str = "posterior",
                       n_directions: int = 2, params: Optional[Sequence[str]] = None,
                       name: str = "pca_loadings_chain") -> List[Path]:
    """WHICH combination each link pinned: the signed loadings of the stiffest directions, one row
    per batch.

    The spectrum says how much freedom is left and says nothing about what it is left in. A row
    that keeps its pattern down the chain is a combination every link agrees on; a row that
    changes is a campaign still deciding what it is measuring.

    Rows whose eigenvector is NOT IDENTIFIED are hatched and must not be read. An eigenvalue can
    be pinned down precisely while its eigenvector rotates freely -- that is what happens whenever
    two directions have nearly tied variances -- and the loadings printed for such a direction are
    one arbitrary choice among infinitely many. Bootstrapped, they come back no closer to
    themselves than two random directions would.

    A cell left BLANK is a parameter that link had already frozen: it has no loading because it is
    not in that link's space at all. Blank and not zero -- zero is a real loading, a parameter the
    direction genuinely does not use, and a chain that froze parameters gradually would otherwise
    read as though its last links had measured them and found nothing.

    When the links do not all have the same width, each row is scaled by its own largest loading
    and the colour stops meaning a magnitude. It has to: an eigenvector is a UNIT vector, so its
    components shrink as 1/sqrt(d) with the size of the space it lives in, and a 17-parameter link
    drawn on the same scale as a 7-parameter one fades to white for arithmetic reasons alone. What
    survives the scaling is what the figure is for -- which parameters a direction is made of, and
    with which signs relative to each other.
    """
    if not len(loads):
        return []
    sub = loads[loads["stage"] == stage]
    dirs = [k for k in range(1, int(n_directions) + 1) if k in set(sub["direction"])]
    if not len(sub) or not dirs:
        return []
    if params is None:
        # The FIRST link's set, not the last's: under a gradual chain the last link has the fewest
        # parameters, and taking its list would drop from the figure every column the earlier links
        # were still measuring. Ordered by the first link, which is the reference design's order.
        seen_p: List[str] = []
        for lab in [v.label for v in views]:
            for q in sub[(sub["batch"] == lab) & (sub["direction"] == dirs[0])]["param"]:
                if q not in seen_p:
                    seen_p.append(q)
        params = seen_p
    labels = [v.label for v in views if v.label in set(sub["batch"])]
    # Scaled on the directions DRAWN, not on every direction in the table: the sloppy end usually
    # holds a direction that is almost one parameter on its own, and letting its loading of ~1 set
    # the scale would flatten the contrast of the two columns actually shown.
    widths = sub.groupby(["batch", "direction"])["param"].size()
    row_scaled = int(widths.min()) != int(widths.max())
    m = 1.0 if row_scaled else (
        float(np.nanmax(np.abs(sub[sub["direction"].isin(dirs)]["loading"].to_numpy(float)))) or 1.0)
    fig, axes = plt.subplots(len(dirs), 1, figsize=(TEXT_WIDTH * 0.62,
                                                    0.34 * len(labels) * len(dirs) + 1.25),
                             layout="constrained", sharex=True, squeeze=False)
    axes = [a for row in axes for a in row]
    im, any_hatch = None, False
    for ax, k in zip(axes, dirs):
        M = np.full((len(labels), len(params)), np.nan)
        ident = np.ones(len(labels), bool)
        for bi, lab in enumerate(labels):
            g = sub[(sub["batch"] == lab) & (sub["direction"] == k)].set_index("param")
            if not len(g):
                continue
            row = g.reindex(params)["loading"].to_numpy(float)
            if row_scaled:
                peak = float(np.nanmax(np.abs(row))) if np.isfinite(row).any() else 0.0
                row = row / peak if peak > 0 else row
            M[bi] = row
            ident[bi] = bool(g["identified"].iloc[0])
        cmap = plt.get_cmap("RdBu_r").copy()
        # Darker than the palest blue/red the map itself produces, so a frozen cell cannot be
        # mistaken for a loading that happens to be near zero.
        cmap.set_bad("0.86")
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-m, vmax=m, aspect="auto")
        for bi, ok in enumerate(ident):
            if not ok:
                any_hatch = True
                ax.add_patch(plt.Rectangle((-0.5, bi - 0.5), len(params), 1, fill=False,
                                           hatch="////", edgecolor="0.45", lw=0))
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_ylabel(f"direction {k}", fontsize=8.5)
        ax.tick_params(length=0)
    axes[-1].set_xticks(range(len(params)))
    axes[-1].set_xticklabels([param_label(p) for p in params], fontsize=8, rotation=45, ha="right")
    # printed only when the convention IS used, so the figure never explains one it does not
    notes = ([] if not any_hatch else ["hatched = eigenvector not identified, loadings not readable"])
    if np.isnan(M).any():
        notes.append("blank = frozen in that batch")
    if notes:
        axes[-1].set_xlabel(" · ".join(notes), fontsize=8)
    cb = fig.colorbar(im, ax=axes, fraction=0.030, pad=0.015)
    cb.set_label("signed loading, row-scaled" if row_scaled else "signed loading", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    return [save(fig, Path(out) / f"{name}.pdf")]


# --------------------------------------------------------------------------- #
# the budget: who removed what, in one currency, over one reference space
# --------------------------------------------------------------------------- #

def narrowing_budget(views, budget: pd.DataFrame, out: Path, *,
                     name: str = "narrowing_budget") -> List[Path]:
    """Every link's distance from the reference design, in decades of joint volume, split into
    what was DECIDED and what was MEASURED.

    The figure the reviewer's question is actually about. "You froze nine parameters out of
    seventeen between X0 and X1" is a fair objection precisely because every other figure here is
    silent on it: `pca_spectrum_chain` and `pca_free_directions` are computed on the parameters
    that survive to the end of the chain, so a parameter removed by decree simply is not in them,
    and the campaign's apparent convergence is measured in a space the decree chose. Here nothing
    is dropped. The bar spans the whole of the reference design's parameter set, and the three
    segments say how the distance from it was covered:

      frozen        parameters this link removed from the problem, each priced at the finest
                    narrowing the reference design could have RESOLVED (metrics.frozen_floor) --
                    a floor, and the palest segment, because it is asserted and not measured
      narrowed      the YAML ranges of the parameters the link kept: also the modeller's decision,
                    but a graded one the data of the previous link paid for
      data          what this batch's own best fits removed on top of its own design

    So a chain that bought its convergence at the YAML and a chain that earned it at the data have
    bars of similar length and opposite composition, which no single scalar shows. The number at
    the right of each bar is the same total divided by the number of reference parameters and
    read back as a length: the geometric-mean narrowing PER PARAMETER. It is intensive, so it is
    also the number that compares two chains that did not keep the same parameters.
    """
    if not len(budget):
        return []
    labels = [v.label for v in views if v.label in set(budget["batch"])]
    if not labels:
        return []
    # Two greys and the hue: decree reads as the module's parameter colour (C["exp"], the same
    # near-black the constraint figures spend on decisions about parameters), data as the joint
    # hue every PCA figure already uses. The reader never has to be told which is which twice.
    segs = [("log10_decree_frozen", "frozen out", shade(C["exp"], 0.22)),
            ("log10_decree_range", "range narrowed", shade(C["exp"], 0.48)),
            ("log10_data", "removed by the data", PCA_HUE)]
    fig, ax, _ = new_figure(4.15, max(1.9, 0.46 * len(labels) + 1.15))
    totals = []
    for yi, lab in enumerate(labels):
        r = budget[budget["batch"] == lab].iloc[0]
        left = 0.0
        for col, _, colour in segs:
            # decades REMOVED: the table stores them as the (negative) log10 volume ratio, and a
            # bar that grows to the right as the campaign narrows is the only way round that reads
            # without a caption. A term that came out positive (a link whose best fits spread
            # wider than its own design) is drawn to the LEFT of where it started rather than
            # silently clipped -- it would be a real warning about that link.
            w = -float(r[col])
            ax.barh(yi, w, left=left, height=0.62, color=colour, zorder=2)
            left += w
        totals.append(left)
        ax.annotate(f"×{float(r['shrink_per_param']):.2f} / param", xy=(left, yi), xytext=(5, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=7.5,
                    color="0.30")
        nf, dref = int(r["n_frozen"]), int(r["d_ref"])
        if nf:
            # Dark on the pale segment, not white: that segment is the palest ink in the module
            # (it has to be -- it is the one quantity here that is asserted rather than measured),
            # and white on it is invisible. The count belongs inside the bar it counts.
            ax.annotate(f"{nf}/{dref} frozen", xy=(0, yi), xytext=(4, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=7,
                        color="0.35", zorder=3)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(0, max(totals) * 1.30)
    ax.set_xlabel(f"decades of joint volume removed from {views[0].label}'s design\n"
                  f"(all {int(budget['d_ref'].iloc[0])} of its parameters)", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[mpatches.Patch(color=c) for _, _, c in segs],
              labels=[lab for _, lab, _ in segs], loc="lower left", bbox_to_anchor=(0.0, 1.01),
              ncol=3, fontsize=7.5, handlelength=1.0, columnspacing=0.9)
    tidy(ax, grid_axis="x")
    return [save(fig, Path(out) / f"{name}.pdf")]
