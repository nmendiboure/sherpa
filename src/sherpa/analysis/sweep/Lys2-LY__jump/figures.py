from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm

from sherpa.analysis.figures import style as S

# The reading of every axis, said once, SHORT. A label that needs two lines is a label the
# caption should carry instead. Elapsed time is always in hours and always starts at the cut,
# so an axis says "time (h)" and nothing more; the rates keep the unit the YAML commits to.
#
# Every ratio names its DENOMINATOR, because none of them is obvious: "trans contacts" is a
# share of contacts, "time away" a share of the filament's life, "fidelity" a share of the
# D-loops made.
#
# The dwell time in trans is 1/kjump2 BY CONSTRUCTION -- kjump2 is the return rate, so the
# sojourn is exponential with that mean. `dwell_min` is the same quantity estimated off the
# traces, and it is the one a figure must NOT use: the run stops at recombination, so the
# excursion in progress is truncated, and the bias depends on how fast the cell recombined
# -- i.e. on kjump1. At kjump2 = 0.001 the measured mean still swings 90-156 min across the
# kjump1 column. A colour built on it re-encodes part of the x axis. Figures take the exact
# 1/kjump2 (`dwell_nominal`); `dwell_min` stays in the table as a diagnostic.
LABELS = {
    "r_jump1_max": "$k_\\mathrm{jump1,max}$  (min$^{-1}$)",
    "r_jump2": "$k_\\mathrm{jump2}$  (min$^{-1}$)",
    "tau_open": "$\\tau_\\mathrm{open}$  (min)",
    # numerator AND denominator, because "fraction" alone left the reader guessing what the
    # whole was: it is the cell's lifetime UP TO recombination, not the 8 h window (loader).
    "f_away": "time away / lifetime",
    "trans_contact_frac": "trans contacts  (fraction)",
    "n_cycles": "jump cycles per cell",
    "moves_per_h": "moves per hour",
    "dwell_nominal": "dwell in trans  $1/k_\\mathrm{jump2}$  (min)",
    "dwell_min": "measured dwell  (min)",
    "cycle_min": "jump cycle  (min)",
    "away_min": "time away  (min)",
    "fidelity": "D-loop fidelity",
    "het_per_cell": "heterologous D-loops per cell",
}
TIME_AXIS = "time  (h)"
Y_CELLS = "fraction of cells"
# The recombination endpoint, worded IDENTICALLY on the three panels that carry it as a y
# axis and on the outcome map -- a reader comparing them has to see the same quantity.
Y_RECOMB = "recombined with LYS2"
# t1/2 is conditional: the median among the cells that ever get there (`loader._thalf`), so
# it reads as a speed and not as a disguised yield. The axis has to say so, or a flat curve
# at a 0.15 plateau looks like a fast one.
T_HALF = "$t_{1/2}$  (h, among successes)"
CMAP = "viridis"

# --- page geometry ---------------------------------------------------------------------
# A4 with 25 mm margins all round is a 160 x 247 mm text block. Nothing is drawn wider than
# that, so a figure goes into the manuscript at 1:1 and its 8 pt labels really are 8 pt on
# the page -- the old 3-panel sheet was 217 mm wide and had to be shrunk to fit, which took
# every label with it.
#
# PANEL is the side of ONE panel, forced square with `set_box_aspect`. Square because these
# panels are read against each other: a map, a scatter and a set of curves that share a
# footprint compare directly, and nothing looks more important for being wider. Three
# figures of this height stack inside the 247 mm.
PAGE_W = S.TEXT_WIDTH       # 6.30 in = 160 mm
PANEL = 1.75                # in -- a full-width sheet takes 3 of them, a half-width one 1
_CBAR, _LAB, _TTL = 0.62, 0.45, 1.15    # room a colourbar / a y label / title+x label need

# The three knobs of the telegraph. Whatever a figure does not sweep, it is drawn at ONE
# value of -- and that value sits on no axis, so it has to be written on the figure. Order
# frozen here so no two panels list the same pair in a different order.
KNOBS = ("r_jump1_max", "tau_open", "r_jump2")


def _lab(k):
    return LABELS.get(k, k)


def _sym(k):
    """The symbol alone, no unit and no second line -- for running text inside a title."""
    return LABELS.get(k, k).split("  ")[0].splitlines()[0]


def _val(p, v):
    """"symbol = value unit", how a held knob is written everywhere in this module.

    The unit comes along: a knob that is SWEPT carries its unit on the axis or the colourbar,
    a knob that is HELD carries it nowhere, and that is exactly the case this covers.
    """
    sym, _, unit = _lab(p).partition("  ")
    return f"{sym} = {float(v):g} {unit.strip().strip('()')}".rstrip()


def fixed_label(fixed):
    """The knobs a figure holds fixed, values included -- "tau_open = 180 min" and not the
    word "reference", which says where the slice came from instead of what it is."""
    fixed = fixed or {}
    return ",   ".join(_val(p, fixed[p]) for p in KNOBS
                       if p in fixed and fixed[p] is not None)


def _stamp(main, fixed, *, fig=None, ax=None, size=10):
    """Title, plus a second line naming every knob the figure is conditional on.

    A panel drawn at one slice of the grid used to say nothing about WHICH slice: the value
    is on no axis, the file name carries only the grid, and the reference kjump1_max is
    picked from the data (`main.analyse_grid`), so two batches produce the same file name
    and a different picture. The line is part of the title so constrained_layout reserves
    room for it -- a free-floating fig.text lands on the panels.
    """
    fx = fixed_label(fixed)
    text = f"{main}\n{fx}" if fx else main
    if ax is not None:
        ax.set_title(text, fontsize=size)
    else:
        fig.suptitle(text, fontsize=size)


def grid_label(y, fixed=None):
    """A grid named by the pair it sweeps, for a legend that mixes several of them -- with
    the knob each grid holds fixed, since that is what tells the two of them apart."""
    lab = f"{_sym('r_jump1_max')} $\\times$ {_sym(y)}"
    fx = fixed_label(fixed)
    return f"{lab}   ({fx})" if fx else lab


def _out(outdir, stem, spec, fmt):
    """<name>__<grid>.<fmt> -- the grid tag is the second knob, so the two grids of a study
    land in ONE analysis/ dir and the same panel of each sorts side by side.

    A figure that belongs to the STUDY rather than to one grid sets spec["tag"] = None and
    gets no suffix: drawing it per grid would write the same figure twice.
    """
    tag = spec.get("tag", spec["y"])
    return Path(outdir) / (f"{stem}__{tag}.{fmt}" if tag else f"{stem}.{fmt}")


def _fit(fig):
    """Take the band of empty page out from under the suptitle.

    `set_box_aspect` fixes the SHAPE of a panel, not its size: when the text block caps the
    width, the panels come out smaller than the height allowed for them and constrained
    layout centres them in what is left, which opens a gap between the suptitle and the
    panels. Below the panels the same slack is exterior and savefig's tight bbox crops it;
    above them it is INTERIOR and survives into the file. So it is measured -- suptitle
    bottom minus the top of the tallest panel, decorations included -- and taken out of the
    figure height. One extra draw, and only where a panel was squared.
    """
    squared = [ax for ax in fig.axes
               if ax.get_label() != "<colorbar>" and ax.get_box_aspect() is not None]
    if not squared or fig._suptitle is None:
        return
    inv = fig.dpi_scale_trans.inverted()
    # Constrained layout CENTRES the panels in what is left, so one pass takes out the half
    # of the slack that sits on top and re-centres the rest. Four passes leave under a
    # millimetre of it, and the loop stops as soon as there is nothing to take.
    for _ in range(4):
        fig.canvas.draw()
        top = max(ax.get_tightbbox().transformed(inv).y1 for ax in squared)
        gap = fig._suptitle.get_tightbbox().transformed(inv).y0 - top
        if gap <= 0.02:
            return
        w, h = fig.get_size_inches()
        fig.set_size_inches(w, h - gap)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _fit(fig)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------------------
# grid drawing
# ---------------------------------------------------------------------------------------
def _edges(centers, log):
    """Cell boundaries around sorted grid centres, so a log-spaced grid draws true to scale."""
    c = np.asarray(centers, float)
    if c.size == 1:
        w = c[0] * 0.5 if log else 0.5
        return np.array([c[0] - w, c[0] + w])
    t = np.log10(c) if log else c
    mids = 0.5 * (t[:-1] + t[1:])
    e = np.concatenate([[t[0] - (mids[0] - t[0])], mids, [t[-1] + (t[-1] - mids[-1])]])
    return 10 ** e if log else e


def _pivot(df, x, y, metric):
    g = df[[x, y, metric]].apply(pd.to_numeric, errors="coerce").dropna(subset=[x, y])
    piv = g.pivot_table(index=y, columns=x, values=metric, aggfunc="median")
    piv = piv.sort_index().sort_index(axis=1)
    return piv.columns.values.astype(float), piv.index.values.astype(float), piv.values


def _heat(ax, df, spec, metric, *, vmin=None, vmax=None, cmap=CMAP, title="", log_c=False):
    x, y = spec["x"], spec["y"]
    xs, ys, Z = _pivot(df, x, y, metric)
    if log_c:
        pos = Z[np.isfinite(Z) & (Z > 0)]
        norm = LogNorm(vmin if vmin else float(pos.min()), vmax if vmax else float(pos.max()))
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
    pc = ax.pcolormesh(_edges(xs, spec["log_x"]), _edges(ys, spec["log_y"]), Z,
                       cmap=cmap, norm=norm, shading="flat")
    ax.set_xscale("log" if spec["log_x"] else "linear")
    ax.set_yscale("log" if spec["log_y"] else "linear")
    ax.set_xlabel(_lab(x))
    ax.set_ylabel(_lab(y))
    ax.set_title(title, fontsize=9)
    return pc


def _square(axes):
    """Square the axes BOX, not the data: the panels of a sheet then have one footprint
    whatever their units, and a log axis does not stretch its panel.

    Sizes are set generously and the aspect does the rest -- constrained_layout shrinks the
    axes until they are square and savefig's tight bbox (style sheet) trims the slack, so
    the saved figure is exactly as tall as its content."""
    for ax in np.atleast_1d(axes).ravel():
        ax.set_box_aspect(1)


def _sheet(n, *, cbars=None, side=PANEL, **kw):
    """n square panels in a row, never wider than the text block.

    `cbars` is how many colourbars the row carries -- one per panel by default, 1 when they
    share a scale, 0 when there is none. `side` widens a panel that has to hold a legend.
    """
    S.apply_style()
    cbars = n if cbars is None else cbars
    w = min(PAGE_W, n * (side + 0.22) + _LAB + cbars * _CBAR)
    fig, axes = plt.subplots(1, n, figsize=(w, side + _TTL), layout="constrained",
                             squeeze=False, **kw)
    _square(axes)
    return fig, list(axes[0])


def _ladder(levels, colour="#0072B2"):
    """Light-to-dark colours along an ordered series: order survives greyscale.

    Clipped because series_colours interpolates in float and its endpoint can land a
    hair below 0, which matplotlib rejects outright.
    """
    return [tuple(float(np.clip(v, 0.0, 1.0)) for v in rgb)
            for rgb in S.series_colours(colour, len(levels))]


# =======================================================================================
# exposure_map -- what the knobs actually do: the exposure the filament ends up getting
# =======================================================================================
def fig_exposure(df, spec, outdir, fmt):
    """The dose layer, before any outcome: how much of its life the filament spends away
    from the DSB bin, what that does to the trans contact fraction a 4C would measure, and
    how often it jumps.

    The trans contact fraction never starts at 0: a filament sitting ON the DSB bin still
    makes trans contacts through the polymer's own contact map (~0.34 here). That floor is
    the baseline any experimental trans ratio has to be read against -- the SIGNAL of
    relocation is the rise above it, not the value itself.
    """
    fig, axes = _sheet(3)
    floor = float(np.nanmin(df["trans_contact_frac"]))
    # The title names the quantity, the colourbar names its DENOMINATOR -- "fraction" alone
    # is the one thing a reader cannot reconstruct, and repeating the title there wastes the
    # only line that could carry it.
    # The colourbar has more room than an axis, so it carries the denominator in full -- the
    # x axes elsewhere have to make do with "time away / lifetime".
    panels = [("f_away", "Time away from the DSB", "fraction of filament lifetime",
               dict(vmin=0.0)),
              # "floor", not "immobile:" -- the long form ran past the panel edge
              ("trans_contact_frac", f"Trans contacts  (floor {floor:.2f})",
               "fraction of contacts", dict(vmin=floor)),
              ("moves_per_h", "Move rate", "moves per hour", dict(log_c=True))]
    for ax, (m, ttl, cbl, kw) in zip(axes, panels):
        pc = _heat(ax, df, spec, m, title=ttl, **kw)
        cb = fig.colorbar(pc, ax=ax, fraction=0.05, pad=0.03)
        cb.set_label(cbl, fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
    for ax in axes[1:]:
        ax.set_ylabel("")
    _stamp("Exposure", spec.get("fixed"), fig=fig)
    return _save(fig, _out(outdir, "exposure_map", spec, fmt))


# =======================================================================================
# finding_ecdf -- travel turns a chance encounter into a certainty
# =======================================================================================
def fig_ecdf(curves, spec, outdir, fmt, *, dt_s=1.0):
    """First-passage ECDFs along a ladder of kjump1_max at the reference level of the second
    knob. Two panels: reaching LYS2 at all, and recombining with it.

    An ECDF says both things at once and does not need a summary statistic to be believed:
    the PLATEAU is the fraction of cells that ever get there, the SLOPE is how fast. The
    immobile curve is the honest baseline -- the filament does find LYS2 without travelling
    (the polymer brings it into contact now and then), it just almost never does so in time.
    """
    fig, axes = _sheet(2, cbars=1, sharey=True)
    levels = sorted(curves)
    cols = _ladder(levels)
    t = None
    for (ax, ev, ttl) in ((axes[0], "t_1st_association", "reaching LYS2"),
                          (axes[1], "t_recombination", "recombining with LYS2")):
        for lv, c in zip(levels, cols):
            y = curves[lv].get(ev)
            if y is None:
                continue
            t = np.arange(y.size) * (dt_s / 3600.0)
            ax.plot(t, y, lw=1.2, color=c)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(TIME_AXIS)
        ax.set_title(ttl, fontsize=9)
        ax.grid(alpha=0.15)
    axes[0].set_ylabel(Y_CELLS)
    # the ladder gets a colourbar, not 20 legend entries
    lv = np.array(levels, float)
    sm = plt.cm.ScalarMappable(norm=LogNorm(lv.min(), lv.max()),
                               cmap=matplotlib.colors.LinearSegmentedColormap.from_list("l", cols))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label(_lab(spec["x"]), fontsize=8)
    _stamp("First passage", spec.get("fixed"), fig=fig)
    return _save(fig, _out(outdir, "finding_ecdf", spec, fmt))


# =======================================================================================
# outcome_maps -- the three outcomes, on one colour scale
# =======================================================================================
def fig_outcomes(df, spec, outdir, fmt):
    """Find / nucleate / recombine on LYS2, over the grid, all pinned to [0, 1] so the panels
    are comparable at a glance: finding saturates over most of the map while recombination
    keeps a ridge, and the gap between the two panels is the share of the cells that got there
    and still did not finish -- a loss counted over cells, not over visits."""
    fig, axes = _sheet(3, cbars=1)          # one scale for the three, pinned to [0, 1]
    # Past tense: each map is a STATE at the end of the run, not a rate. And the third panel
    # is worded exactly like Y_RECOMB, which is the y axis of three other figures.
    panels = [("P__t_1st_association", "reached LYS2"),
              ("P__t_1st_dloop", "D-loop on LYS2"),
              ("P__t_recombination", Y_RECOMB)]
    pc = None
    for ax, (m, ttl) in zip(axes, panels):
        pc = _heat(ax, df, spec, m, vmin=0.0, vmax=1.0, title=ttl)
    for ax in axes[1:]:
        ax.set_ylabel("")
    cb = fig.colorbar(pc, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label(Y_CELLS, fontsize=8)
    _stamp("Yield", spec.get("fixed"), fig=fig)
    return _save(fig, _out(outdir, "outcome_maps", spec, fmt))


# =======================================================================================
# cost_of_travel -- what mobility costs
# =======================================================================================
def fig_cost(df, spec, outdir, fmt):
    """Two costs the outcome maps hide.

    LEFT, of the cells that found LYS2 at all, the share that made a D-loop there. Both terms
    are plateaus of a first-passage ECDF, i.e. counts of CELLS, so this is one set over another
    and not the conversion of a single visit -- a cell counts once whether it touched LYS2 once
    or two thousand times. What it does expose is a filament that touches everything and dwells
    nowhere: it keeps a plateau of 1 on the finding map while this one collapses.

    RIGHT, fidelity: the genome is a decoy landscape, and every trans jump offers the
    filament ~2400 bins of non-donor sequence. The fraction of D-loops that are homologous
    is the search's signal-to-noise, and it is a mobility readout in its own right.
    """
    d = df.copy()
    d["conv_dloop_given_find"] = np.where(
        d["P__t_1st_association"] > 0.02,
        d["P__t_1st_dloop"] / d["P__t_1st_association"].replace(0, np.nan), np.nan)
    fig, axes = _sheet(2)
    # Title = the name, colourbar = the ratio spelled out, both naming CELLS: the earlier pair
    # ("D-loop per encounter" / "P(D-loop | reached LYS2)") read as a per-visit conversion,
    # which is not what either term counts.
    pc = _heat(axes[0], d, spec, "conv_dloop_given_find", vmin=0.0, vmax=1.0, cmap="magma",
               title="D-loop among cells that reached LYS2")
    cb = fig.colorbar(pc, ax=axes[0], fraction=0.05, pad=0.03)
    cb.set_label("cells with a D-loop on LYS2 / cells reaching LYS2", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    pc = _heat(axes[1], d, spec, "fidelity", vmin=0.0, vmax=1.0, cmap="magma",
               title="D-loop fidelity")
    cb = fig.colorbar(pc, ax=axes[1], fraction=0.05, pad=0.03)
    cb.set_label("homologous / all D-loops", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    axes[1].set_ylabel("")
    _stamp("Efficiency and fidelity", spec.get("fixed"), fig=fig)
    return _save(fig, _out(outdir, "cost_of_travel", spec, fmt))


# =======================================================================================
# speed
# =======================================================================================
def fig_speed(df, spec, outdir, fmt):
    """t1/2 = median time to the event AMONG the cells that reach it, so it is a speed and
    not a disguised yield. Search dominates the budget: the gap between the two panels is
    the post-contact chemistry, and it barely moves while the search time falls 10-fold."""
    fig, axes = _sheet(2, cbars=1, sharey=True)
    x, y = spec["x"], spec["y"]
    cols = ["th__t_1st_association", "th__t_recombination"]
    d = df[[x, y] + cols + ["P__t_1st_association", "P__t_recombination"]].apply(
        pd.to_numeric, errors="coerce")
    # a median over the handful of cells that made it is noise, not a speed: drop t1/2
    # wherever fewer than 5% of cells ever reach the event.
    for tcol, pcol in zip(cols, ("P__t_1st_association", "P__t_recombination")):
        d.loc[d[pcol] < 0.05, tcol] = np.nan
        d[tcol] = d[tcol] / 60.0            # the table keeps minutes; every axis reads hours

    all_levels = np.sort(d[y].dropna().unique())
    keep = all_levels[np.unique(np.round(np.linspace(0, all_levels.size - 1,
                                                     min(9, all_levels.size))).astype(int))]
    norm = (LogNorm(all_levels.min(), all_levels.max()) if spec["log_y"]
            else Normalize(all_levels.min(), all_levels.max()))
    cmap = plt.get_cmap(CMAP)
    # same wording as the two panels of `finding_ecdf`: one figure gives the whole curve, the
    # other its half-time, and a reader should not have to check that they are the same event
    for ax, m, ttl in ((axes[0], cols[0], "reaching LYS2"),
                       (axes[1], cols[1], "recombining with LYS2")):
        for lv in keep:
            s = d[d[y] == lv].groupby(x)[m].median().sort_index()
            ax.plot(s.index, s.values, "-", lw=1.1, color=cmap(norm(lv)))
        ax.set_xscale("log")
        ax.set_xlabel(_lab(x))
        ax.set_title(ttl, fontsize=9)
        ax.grid(alpha=0.15)
    axes[0].set_ylabel(T_HALF)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, fraction=0.03, pad=0.02)
    cb.set_label(_lab(y), fontsize=8)
    _stamp("Speed of the search", spec.get("fixed"), fig=fig)
    return _save(fig, _out(outdir, "speed", spec, fmt))


# =======================================================================================
# exposure_collapse / isoexposure_dwell -- is exposure the whole story?
# =======================================================================================
def fig_collapse(frames, outdir, fmt):
    """Every sim of both batches: yield against the exposure it actually got, coloured by the
    GRAIN of that exposure -- the dwell time in trans, 1/kjump2.

    If total exposure were the whole story, both clouds would fall on a single curve. The
    tau_open grid does; the kjump2 grid fans out, ordered by the length of each jump. The
    mechanism is at the FINDING step, not at nucleation: `search_steps` shows that
    nucleation-given-contact collapses on the trans share alone, while at a fixed share
    stretching each jump 1000-fold makes reaching LYS2 steadily worse. The same minutes away
    spent as a few long visits sample fewer distinct destinations, and each jump1 is one
    uniform draw among ~2400 bins.

    `frames` = [(label, df, colour_key, log_colour, fixed), ...] -- one entry per batch.
    `fixed` is that batch's held knob: the two panels are the same axes at two different
    third parameters, so each one has to name its own.
    """
    fig, axes = _sheet(len(frames), sharey=True)
    for ax, (label, d, ckey, log_c, fixed) in zip(axes, frames):
        c = pd.to_numeric(d[ckey], errors="coerce").to_numpy(float)
        ok = np.isfinite(c) & (c > 0 if log_c else True)
        norm = LogNorm(np.nanmin(c[ok]), np.nanmax(c[ok])) if log_c else \
            Normalize(np.nanmin(c[ok]), np.nanmax(c[ok]))
        sc = ax.scatter(d["f_away"][ok], d["P__t_recombination"][ok], c=c[ok], s=11,
                        cmap=CMAP, norm=norm, linewidths=0, alpha=0.9)
        ax.set_xlabel(_lab("f_away"))
        _stamp(label, fixed, ax=ax, size=9)
        ax.grid(alpha=0.15)
        cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.03)
        cb.set_label(_lab(ckey), fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
    axes[0].set_ylabel(Y_RECOMB)
    fig.suptitle("Yield vs exposure", fontsize=10)
    return _save(fig, Path(outdir) / f"exposure_collapse.{fmt}")


def fig_isoexposure(df, spec, outdir, fmt, *, offsets=(-3, 0, 3)):
    """The controlled version of `exposure_collapse`, for the kjump1/kjump2 grid only: hold the ratio
    kjump1/kjump2 -- and with it the steady-state exposure kjump1/(kjump1+kjump2) -- fixed,
    and sweep both rates together over three orders of magnitude.

    Both knobs are swept on the SAME 23 geometric levels, so a constant offset in level
    index is a constant ratio: one clean series per diagonal, one point per kjump2, no
    binning. Along such a line the filament spends the same fraction of its life away from
    the DSB, in jumps that differ 1000-fold in length -- anything that still moves is a
    jump-length effect and nothing else. It decays: long jumps waste the exposure on few
    destinations. Read it as a statement about FINDING the donor, not about holding on to
    it once found -- `search_steps` separates the two and puts this effect on the first.

    x is 1/kjump2, the same definition `exposure_collapse` colours by, so the two panels can
    be read against each other. Not `dwell_min`: see the note above LABELS.
    """
    x, y = spec["x"], spec["y"]
    d = df[[x, y, "P__t_recombination", "P__t_1st_association", "f_away"]].apply(
        pd.to_numeric, errors="coerce").dropna()
    lv = np.array(sorted(set(d[x]) & set(d[y])), float)
    if lv.size < 8:
        return None
    ix = {v: i for i, v in enumerate(lv)}

    # side, not PANEL: the legend spells out a ratio AND an exposure per line
    fig, (ax,) = _sheet(1, cbars=0, side=2.45)
    cols = _ladder(range(len(offsets)), S.C["dlc"])
    on_diag = np.array([ix.get(a, -99) - ix.get(b, 99) for a, b in zip(d[x], d[y])])
    for off, c in zip(offsets, cols):
        sel = d[on_diag == off].sort_values(y)
        if len(sel) < 4:
            continue
        ax.plot(1.0 / sel[y], sel["P__t_recombination"], "-o", ms=3, lw=1.2, color=c,
                label=f"$k_\\mathrm{{jump1}}/k_\\mathrm{{jump2}} \\approx$ "
                      f"{(sel[x] / sel[y]).median():.2g}"
                      f"   ($f_\\mathrm{{away}} \\approx$ {sel['f_away'].median():.2f})")
    ax.set_xscale("log")
    ax.set_xlabel("dwell time in trans  $1/k_\\mathrm{jump2}$  (min)")
    ax.set_ylabel(Y_RECOMB)
    _stamp("Yield at fixed exposure", spec.get("fixed"), ax=ax, size=9)
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.15)
    return _save(fig, _out(outdir, "isoexposure_dwell", spec, fmt))


# =======================================================================================
# yield_speed -- the fastest end of a kjump2 sweep is not its highest-yield end
# =======================================================================================
def fig_yield_speed(df, spec, outdir, fmt, *, x_levels=None):
    """t1/2 to recombine against final yield, one point per kjump2 level, at a handful of
    kjump1_max references. The two do not move together: the fastest point of a curve (low
    kjump2, few long jumps) is not its highest-yield point -- that sits further along, at a
    slower kjump2. `isoexposure_dwell` gives the mechanism (fewer independent draws); this
    panel is the trade-off itself, in the two numbers a reader would compare.
    """
    x, y = spec["x"], spec["y"]
    d = df[[x, y, "P__t_recombination", "th__t_recombination"]].apply(
        pd.to_numeric, errors="coerce")

    if x_levels is None:
        xs = np.sort(d[x].dropna().unique())
        idx = np.unique(np.round(np.linspace(0, xs.size - 1, min(4, xs.size))).astype(int))
        x_levels = list(xs[idx])
    all_y = np.sort(d[y].dropna().unique())
    cnorm = LogNorm(all_y.min(), all_y.max())
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("l", _ladder(all_y, S.C["dlc"]))
    marks = ["o", "^", "s", "D", "P", "X"]

    fig, (ax,) = _sheet(1, cbars=0, side=2.45)      # room for the reference-level legend
    for lv, mk in zip(x_levels, marks):
        sub = d[np.isclose(d[x], lv)].sort_values(y)
        sub = sub[sub["P__t_recombination"] > 0.05]
        if len(sub) < 3:
            continue
        t_h = sub["th__t_recombination"].to_numpy() / 60.0
        p = sub["P__t_recombination"].to_numpy()
        ax.plot(t_h, p, "-", lw=0.9, color="0.8", zorder=1)
        ax.scatter(t_h, p, c=sub[y], norm=cnorm, cmap=cmap, marker=mk, s=20,
                  linewidths=0.3, edgecolors="white", zorder=3)
        i_best = int(np.argmax(p))
        ax.scatter([t_h[i_best]], [p[i_best]], marker=mk, s=80, facecolors="none",
                  edgecolors=S.C["dle"], linewidths=1.2, zorder=4)

    # T_HALF spells the conditioning out on `speed`, whose whole subject it is; here the axis
    # name is longer and the full form runs 0.2 in past the panel, so the caption carries it
    ax.set_xlabel("$t_{1/2}$ to recombine  (h)")
    ax.set_ylabel(Y_RECOMB)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.15)
    handles = [plt.Line2D([], [], ls="", marker=mk, color="0.35", ms=5, label=_val(x, lv))
              for lv, mk in zip(x_levels, marks)]
    handles.append(plt.Line2D([], [], ls="", marker="o", ms=7, markerfacecolor="none",
                              markeredgecolor=S.C["dle"], markeredgewidth=1.2,
                              label="best yield"))
    ax.legend(handles=handles, fontsize=6.5, loc="lower left", framealpha=0.85,
             frameon=True, edgecolor="0.85")
    sm = plt.cm.ScalarMappable(norm=cnorm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label(_lab(y), fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    _stamp("Yield vs speed", spec.get("fixed"), ax=ax, size=9)
    return _save(fig, _out(outdir, "yield_speed", spec, fmt))


# =======================================================================================
# trans_timecourse / genome_4c -- the spatial signature, resolved in time
# =======================================================================================
def fig_trans_timecourse(series, spec, outdir, fmt, *, capture_min, hours_4c=()):
    """Trans contact fraction against time, one curve per level of the second knob, at a
    fixed kjump1_max. This is the confinement OPENING, watched directly: with a long
    tau_open the curve stays on its confined floor for hours before it lifts.

    It is also the one panel that is measurable as drawn -- a 4C time-course gives exactly
    this quantity, and the capture hours are marked for that reason.

    `series` = {level: contacts[n_captures x n_bins]}; the trans mask comes from bins_meta.
    """
    fig, (ax,) = _sheet(1, cbars=0, side=2.45)      # room for the two-column ladder legend
    levels = sorted(series)
    for lv, c in zip(levels, _ladder(levels)):
        tr = series[lv]
        t = (np.arange(tr.size) + 1) * capture_min / 60.0
        ax.plot(t, tr, lw=1.2, color=c, label=f"{lv:g}")
    for h in hours_4c:
        ax.axvline(h, color="0.85", lw=0.8, ls=":", zorder=0)
    ax.set_xlabel(TIME_AXIS)
    ax.set_ylabel(_lab("trans_contact_frac"))
    _stamp("Trans contacts vs time", spec.get("fixed"), ax=ax, size=9)
    ax.legend(fontsize=6.5, ncol=2, title=_lab(spec["y"]).splitlines()[0], title_fontsize=7,
              loc="lower right")
    ax.grid(alpha=0.15)
    return _save(fig, _out(outdir, "trans_timecourse", spec, fmt))


def fig_genome_4c(profiles, layout, spec, outdir, fmt):
    """4C profile along the genome for a ladder of kjump1_max: patchy and cis-locked at the
    bottom, flat and genome-wide at the top. The donor bin is marked, so the panel also
    shows that reaching LYS2 is a by-product of surveying everything -- there is no
    targeting, only coverage.

    `profiles` = {level: profile[n_bins]} (already summed over capture times).
    """
    # The one figure that is NOT square and cannot be: x is the whole genome, and squeezing
    # 12 000 bins into a 45 mm panel turns the profile into a smear. Full text-block width,
    # short rows -- what is read here is the flatness of a row, not its height.
    S.apply_style()
    levels = sorted(profiles)
    fig, axes = plt.subplots(len(levels), 1, figsize=(PAGE_W, 0.85 * len(levels) + 0.6),
                             sharex=True, sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    ker = np.ones(5) / 5.0
    for ax, lv, c in zip(axes, levels, _ladder(levels)):
        p = profiles[lv]
        p = np.convolve(p / p.sum(), ker, mode="same")
        ax.fill_between(np.arange(p.size), p, step="mid", color=c, lw=0)
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1e-2)
        ax.text(0.995, 0.82, f"{_lab(spec['x']).split('  ')[0]} = {lv:g}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.5)
        for b in layout["bounds"][1:-1]:
            ax.axvline(b, color="0.9", lw=0.4, zorder=0)
        for di in layout["donor_idx"]:
            ax.axvline(di, color=S.C["dle"], lw=0.8, zorder=1)
        ax.tick_params(labelsize=7)
    axes[-1].set_xticks(layout["mids"])
    axes[-1].set_xticklabels(layout["order"], fontsize=6)
    axes[-1].set_xlabel("chromosome")
    axes[len(axes) // 2].set_ylabel("fraction of contacts")
    _stamp("Genome contact profile", spec.get("fixed"), ax=axes[0], size=9)
    return _save(fig, _out(outdir, "genome_4c", spec, fmt))


# =======================================================================================
# search_steps -- the two steps of the search, each against the variable that governs it
# =======================================================================================
def fig_search_steps(frames, outdir, fmt):
    """Both grids on one pair of axes, with colour used as the TEST of each collapse.

    The three mobility summaries are not independent: trans share = time per jump / cycle,
    exactly. So the question is not which one is "right" but which one, if any, absorbs the
    whole effect at each step. Each panel therefore plots a step against its candidate
    variable and colours by the OTHER one -- ordered colour inside the cloud means the
    candidate is not enough, scrambled colour means it is.

    LEFT, reaching LYS2 against the JUMP RATE, coloured by trans share. The colour stays
    ordered, so the jump rate alone does not set finding: no single summary does (residual
    p90-p10 within bins is 0.21 to 0.25 whichever of the three is used). Both terms are
    real and they are the two ways a filament meets a donor -- each jump1 is a fresh uniform
    draw among ~2400 bins, and every minute spent at the bin it landed on is another chance
    to contact LYS2 from nearby. Hence the fans: at a fixed jump rate the outcome still
    climbs with the share.

    RIGHT, the share of the cells that found LYS2 which made a D-loop there (the same set-over-
    set ratio as cost_of_travel's left panel, per cell and not per visit), against the TRANS
    SHARE, coloured by jump rate. The
    colour scrambles along the cloud and the two grids superpose to within 0.02 over the
    full range (residual 0.105, against 0.37 for the jump rate or the cycle). Nucleation is
    set by how much of its life the filament spends in trans and by nothing else here. This
    is the panel that licenses pooling the two batches at all, and it is why the batches are
    drawn with their own markers rather than merged silently.

    `frames` = [(grid label, table), ...].
    """
    fig, axes = _sheet(2, sharey=True)
    marks = ["o", "^"]

    prepared = []
    for (name, df), mk in zip(frames, marks):
        d = df.copy()
        d["jumps_h"] = pd.to_numeric(d["moves_per_h"], errors="coerce") / 2.0
        d["conv"] = (pd.to_numeric(d["P__t_1st_dloop"], errors="coerce")
                     / pd.to_numeric(d["P__t_1st_association"], errors="coerce")
                     .where(d["P__t_1st_association"] > 0.02)).clip(0, 1)
        prepared.append((name, mk, d.dropna(subset=["jumps_h", "f_away", "conv"])
                         .query("jumps_h > 0")))

    pooled = pd.concat([d for _, _, d in prepared], ignore_index=True)   # colour ranges only
    n_share = Normalize(pooled["f_away"].min(), pooled["f_away"].max())
    n_rate = LogNorm(pooled["jumps_h"].min(), pooled["jumps_h"].max())
    for name, mk, d in prepared:
        axes[0].scatter(d["jumps_h"], d["P__t_1st_association"], c=d["f_away"], norm=n_share,
                        cmap=CMAP, s=10, marker=mk, linewidths=0, alpha=0.85, label=name)
        axes[1].scatter(d["f_away"], d["conv"], c=d["jumps_h"], norm=n_rate,
                        cmap=CMAP, s=10, marker=mk, linewidths=0, alpha=0.85, label=name)

    for ax, cvar, cnorm in ((axes[0], "f_away", n_share), (axes[1], "jumps_h", n_rate)):
        sm = plt.cm.ScalarMappable(norm=cnorm, cmap=CMAP)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, fraction=0.05, pad=0.03)
        cb.set_label(_lab(cvar) if cvar != "jumps_h" else "trans jumps per hour", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.15)

    axes[0].set_xscale("log")
    axes[0].set_xlabel("trans jumps per hour")
    axes[0].set_ylabel(Y_CELLS)
    axes[0].set_title("reached LYS2", fontsize=9)
    # grey handles: the markers separate the grids, the colour carries the third variable
    handles = [plt.Line2D([], [], ls="", marker=mk, color="0.35", ms=4, label=name)
               for name, mk, _ in prepared]
    axes[0].legend(handles=handles, fontsize=6.5, loc="upper left", framealpha=0.8,
                   frameon=True, edgecolor="0.85")
    axes[1].set_xlabel(_lab("f_away"))
    # same quantity as the left panel of `cost_of_travel`, so the same name
    axes[1].set_title("D-loop among cells that reached LYS2", fontsize=9)
    return _save(fig, Path(outdir) / f"search_steps.{fmt}")
