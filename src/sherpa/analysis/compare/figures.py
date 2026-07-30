"""The cross-batch figures. NO maths: every drawer receives the tidy tables metrics.py built.

Seven figures, each a STANDALONE file at its own size, each answering one question, all in one
folder. No composed sheet and no panel letters: the arrangement is done by hand afterwards, so a
figure that knows where it sits is a figure that goes stale the first time the layout changes.
The same rule as analysis/figures -- one figure, one file, and the file name says what is in it.

Nothing on a figure explains how to read it. The axis labels name the quantity and the legend
names the series; everything else (what p% means, what the dashed line is, why a marker is a
diamond) belongs in the caption, which is written by hand. A figure that has to carry its own
methods note is a figure with two readers in mind and serves neither.

    chi2_top_p_swarm                the top-p% chi^2 per observable and batch, one axis
    acceptance_yield                the share of each design that is acceptable
    constraint_chain                what is left of X0's uncertainty, per parameter and link
    joint_chi2_top_p                the same top-p%, on the summed chi^2 over all four
    chi2_distribution_full_design   the whole design, not its best p%
    prior_narrowing                 the ranges the YAML chain actually drew from
    constraint_by_acceptance_set    which observable carries each parameter's constraint
    pinned_evolution_<param>        one parameter's ABC posterior, batch after batch, native units

Colour is the OBSERVABLE and nothing else -- DLC blue, DLE vermillion, 4C 2h green, 4C 4h pink,
exactly as in the single-batch figures -- and the batch is how dark that colour is, palest first.
Figures about parameters rather than observables are grey-to-black, so a parameter row can never
be misread as belonging to a channel.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from sherpa.analysis.compare.load import JOINT
from sherpa.analysis.compare.metrics import top_p_values
from sherpa.analysis.figures.style import (C, TEXT_WIDTH, channel_colour, new_figure, param_label,
                                           save, series_shades, set_label, shade, slug, tidy)


def _shades(views) -> List[float]:
    return series_shades(len(views))


def _batch_legend(ax, views, shades, *, base=None, **kw):
    """The one legend a standalone figure needs when its columns are not already the batches."""
    base = C["neutral"] if base is None else base
    return ax.legend(handles=[mpatches.Patch(color=shade(base, s)) for s in shades],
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
    ranking inside a column is exactly the ranking the calibrate stage wrote.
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
            _swarm_column(ax, ci * width + bi, vals, shade(col, shades[bi]), half_width=0.38,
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
        _swarm_column(ax, bi, vals, shade(C["exp"], shades[bi]), half_width=0.30, rng=rng,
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
            ax.plot(d, np.arange(1, d.size + 1) / d.size, color=shade(col, shades[bi]), lw=1.3,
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
            ax.bar(x, frac, width=w * 0.92, color=shade(base, shades[bi]), zorder=2)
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
    """Per parameter, per batch: a segment from what the batch's PRIOR still covers of X0's
    uncertainty (open marker) down to what its second stage leaves (filled marker).

    The two ends are two different mechanisms and the figure refuses to merge them. The open end
    moving left from one batch to the next is the modeller narrowing the YAML -- a parameter
    frozen to a single value lands on 0 because the chain decided so. The LENGTH of a segment is
    what the second stage removed on top of that, inside that batch.

    The axis is entropy relative to X0's own design AT THE SAME SAMPLE SIZE, so 1.0 is "as free
    as before anything was learned" for every parameter whatever its grid, and the arithmetic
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
            col = shade(base, shades[bi])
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
    ax.set_xlabel("uncertainty left, relative to X0", fontsize=8.5)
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
            c = shade(C["dlc"], shades[bi])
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
    ax.set_xlabel("position in the common range", fontsize=8.5)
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
                        color=shade(C["exp"], shades[bi]), zorder=2)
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
# one parameter, every batch, native units
# --------------------------------------------------------------------------- #

def pinned_evolution(views, param: str, cfg, out: Path) -> List[Path]:
    """One parameter's ABC posterior, batch after batch, on ITS OWN axis (native units, log where
    it was sampled in log) -- the single-batch pinned_<param>.pdf extended across the chain.

    constraint_chain answers "how much narrower" in the abstract, on a shared entropy scale built
    for comparing every parameter at once; this answers the same question for ONE parameter in the
    units a reader actually recognises, which is what makes a claimed convergence checkable by eye
    instead of taken on the abstract axis's word -- and what shows a batch that only widened its
    net (r_jump1_max, the campaign re-opening a boundary) rather than narrowed it.

    The grey band is the UNION of every batch's own design range for this parameter, not X0's
    alone: a later batch can and did explore past the first one's edge, and clipping to X0 would
    hide exactly that. Posteriors are drawn as outlines, not filled bars -- three overlapping
    fills would read as one muddy blob; three outlines, palest first, read as a sequence.
    """
    import sherpa.utils as utils
    logp = set(getattr(utils, "LOG_PARAMS", set()))
    use_log = param in logp
    vals_all = np.concatenate([v.design[param].to_numpy(float) for v in views
                               if param in v.design.columns])
    lo, hi = float(vals_all.min()), float(vals_all.max())
    if hi <= lo:
        return []                           # frozen in every batch: no range to draw
    bins = (np.logspace(np.log10(lo), np.log10(hi), 21) if use_log
           else np.linspace(lo, hi, 21))
    shades = _shades(views)
    fig, ax, _ = new_figure(3.30, 2.55)
    ax.axvspan(lo, hi, color=C["muted"], alpha=0.30, zorder=0)
    ax.plot([], [], color=C["muted"], lw=6, alpha=0.5, label="tested, every batch")
    drawn = False
    for bi, v in enumerate(views):
        acc = v.accepted.get(cfg.posterior_set)
        if acc is None or param not in acc.columns or not len(acc):
            continue
        pv = acc[param].to_numpy(float)
        h, edges = np.histogram(pv, bins=bins, weights=np.full(pv.size, 1.0 / pv.size))
        ax.stairs(h, edges, color=shade(C["abc"], shades[bi]), lw=1.7, baseline=None,
                  zorder=3 + bi, label=v.label)
        drawn = True
    if not drawn:
        return []
    if use_log:
        ax.set_xscale("log")
    ax.set_xlabel(param_label(param), fontsize=9)
    ax.set_ylabel("share of accepted $\\theta$", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(loc="upper left", fontsize=8, handlelength=1.4)
    tidy(ax, grid_axis="y")
    return [save(fig, Path(out) / f"pinned_evolution_{slug(param)}.pdf")]
