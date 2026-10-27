from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize

from sherpa.classic.analysis.figures import style as S
from sherpa.classic.analysis.sweep import common as C

# Every ratio names its denominator. "time away" is a share of the cell's lifetime up to
# D-loop extension, not of the 8 h window (loader). The dwell time in trans is 1/kjump2 by
# construction; the measured `dwell_min` is truncated by the stop at D-loop extension and is never
# drawn.
LABELS = {
    "f_away": "Fraction time\naway from DSB",
    "trans_contact_frac": "fraction of trans contacts",
    "moves_per_h": "moves per hour",
    "dwell_nominal": "Mean excursion duration  $1/k_\\mathrm{jump2}$ (min)",
    "dwell_short": "$1/k_\\mathrm{jump2}$ (min)",
    "jumps_h": "trans jumps per hour",
}

# the three knobs of the telegraph, in the order they are always listed
KNOBS = ("r_jump1_max", "tau_open", "r_jump2")


def _lab(k):
    return LABELS.get(k) or C.label(k)


def held_text(fixed):
    return C.held(fixed, KNOBS)


def grid_title(y):
    return f"$k_\\mathrm{{jump1}} \\times$ {C.symbol(y)} grid"


def _out(outdir, stem, spec, fmt):
    # <name>__<grid>.<fmt>; a study figure (spec["tag"] = None) gets no suffix
    tag = spec.get("tag", spec["y"])
    return Path(outdir) / (f"{stem}__{tag}.{fmt}" if tag else f"{stem}.{fmt}")


def _heat(ax, df, spec, metric, **kw):
    return C.heat(ax, df, spec["x"], spec["y"], metric, log_x=spec["log_x"], log_y=spec["log_y"], **kw)


# =======================================================================================
# exposure_map -- the dose: the exposure the filament ends up getting (Fig. 3B)
# =======================================================================================
def fig_exposure(df, spec, outdir, fmt):
    fig, axes = C.sheet(3)
    floor = float(np.nanmin(df["trans_contact_frac"]))
    # the trans fraction never starts at 0: the DSB bin already has trans contacts in the map
    panels = [("f_away", "Fraction of time\naway from DSB", "", dict(vmin=0.0)),
              ("trans_contact_frac", "Fraction of\ntrans contacts", "", dict(vmin=floor)),
              ("moves_per_h", "Move rate", LABELS["moves_per_h"], dict(log_c=True))]
    for ax, (m, ttl, cbl, kw) in zip(axes, panels):
        pc = _heat(ax, df, spec, m, title=ttl, **kw)
        C.cbar(fig, pc, ax, cbl)
        C.stamp(ax, held_text(spec.get("fixed")), on_dark=True)
    for ax in axes[1:]:
        ax.set_ylabel("")
    return C.save(fig, _out(outdir, "exposure_map", spec, fmt))


# =======================================================================================
# finding_ecdf -- first passage along a ladder of kjump1_max (Fig. 3D)
# =======================================================================================
def fig_ecdf(curves, spec, outdir, fmt, *, dt_s=1.0):
    fig, axes = C.sheet(2, cbars=1, sharey=True)
    levels = sorted(curves)
    for ax, ev, ttl in ((axes[0], "t_1st_association", C.REACH),
                        (axes[1], "t_recombination", C.EXTEND)):
        for lv, c in zip(levels, C.ladder(levels)):
            y = curves[lv].get(ev)
            if y is not None:
                ax.plot(np.arange(y.size) * (dt_s / 3600.0), y, lw=1.2, color=c)
        ax.set_ylim(0, 1.02)
        C.hour_ticks(ax)
        ax.set_xlabel(C.TIME)
        ax.set_title(ttl)
        ax.grid(alpha=0.15)
    axes[0].set_ylabel(C.CELLS)
    C.shared_cbar(fig, C.ladder_mappable(levels), axes, C.label(spec["x"]))
    return C.save(fig, _out(outdir, "finding_ecdf", spec, fmt))


# =======================================================================================
# outcome_maps -- encounter / D-loop / D-loop extension on LYS2, one [0, 1] scale (Fig. 3C)
# =======================================================================================
def fig_outcomes(df, spec, outdir, fmt):
    fig, axes = C.sheet(3, cbars=1)
    # Fig. 3C says "Reaching" where the ECDFs beside it say "Encountering"
    panels = [("P__t_1st_association", "Reaching LYS2"), ("P__t_1st_dloop", C.DLOOP),
              ("P__t_recombination", C.EXTEND)]
    for ax, (m, ttl) in zip(axes, panels):
        pc = _heat(ax, df, spec, m, vmin=0.0, vmax=1.0, title=ttl)
        C.stamp(ax, held_text(spec.get("fixed")), on_dark=True)
    for ax in axes[1:]:
        ax.set_ylabel("")
    C.shared_cbar(fig, pc, axes, C.CELLS)
    return C.save(fig, _out(outdir, "outcome_maps", spec, fmt))


# =======================================================================================
# cost_of_travel -- invasion quality: conversion of a reach into a D-loop, and fidelity
# (Fig. 3F: one column per grid, one row per quantity)
# =======================================================================================
def with_conv(df):
    d = df.copy()
    d["conv"] = np.where(d["P__t_1st_association"] > 0.02,
                         d["P__t_1st_dloop"] / d["P__t_1st_association"].replace(0, np.nan), np.nan)
    return d


def fig_cost(frames, outdir, fmt):
    """`frames` = [(spec, df), ...], one per grid."""
    rows = (("conv", "D-loop among cells reaching LYS2", C.CONV),
            ("fidelity", C.FIDELITY, C.HOM_FRAC))
    fig, axes = C.grid(len(frames), 2, cbars=1)
    for j, (spec, df) in enumerate(frames):
        d = with_conv(df)
        for i, (m, _ttl, _cbl) in enumerate(rows):
            ax = axes[i][j]
            pc = _heat(ax, d, spec, m, vmin=0.0, vmax=1.0, cmap="magma",
                       title=held_text(spec.get("fixed")).replace("\n", ",  ") if i == 0 else "")
            ax.title.set_fontweight("normal")
            if j:
                ax.set_ylabel("")
    for i, (_m, ttl, cbl) in enumerate(rows):
        axes[i][0].text(-0.62, 0.5, ttl, transform=axes[i][0].transAxes, rotation=90,
                        ha="center", va="center", fontsize=C.FS["title"], fontweight="bold")
        pc = axes[i][-1].collections[0]
        C.shared_cbar(fig, pc, axes[i], cbl)
    return C.save(fig, Path(outdir) / f"cost_of_travel.{fmt}")


# =======================================================================================
# speed -- t1/2 among the cells that reach the event (Fig. S3E, F)
# =======================================================================================
def fig_speed(df, spec, outdir, fmt, *, min_p=0.05):
    fig, axes = C.sheet(2, cbars=1, sharey=True)
    x, y = spec["x"], spec["y"]
    cols = ["th__t_1st_association", "th__t_recombination"]
    d = df[[x, y] + cols + ["P__t_1st_association", "P__t_recombination"]].apply(
        pd.to_numeric, errors="coerce")
    for tcol, pcol in zip(cols, ("P__t_1st_association", "P__t_recombination")):
        d.loc[d[pcol] < min_p, tcol] = np.nan     # a median over a handful of cells is noise
        d[tcol] = d[tcol] / 60.0

    all_levels = np.sort(d[y].dropna().unique())
    sm = C.cmap_mappable(all_levels, log=spec["log_y"])
    for ax, m, ttl in ((axes[0], cols[0], C.REACH), (axes[1], cols[1], C.EXTEND)):
        for lv in C.levels(all_levels, 9):
            s = d[d[y] == lv].groupby(x)[m].median().sort_index()
            ax.plot(s.index, s.values, "-", lw=1.1, color=sm.to_rgba(lv))
        ax.set_xscale("log")
        ax.set_xlabel(C.label(x))
        ax.set_title(ttl)
        ax.grid(alpha=0.15)
        C.stamp(ax, held_text(spec.get("fixed")))
    axes[0].set_ylabel(C.T_HALF)
    C.shared_cbar(fig, sm, axes, C.label(y))
    C.suptitle(fig, "Speed of the search")
    return C.save(fig, _out(outdir, "speed", spec, fmt))


# =======================================================================================
# exposure_collapse / isoexposure_dwell -- is exposure the whole story? (Fig. 3E, S3C)
# =======================================================================================
def fig_collapse(frames, outdir, fmt):
    """D-loop extension fraction against realised exposure, every sim of every grid, coloured by the
    grain of that exposure. `frames` = [(spec, df, colour_key, log_colour), ...]."""
    fig, axes = C.sheet(len(frames), sharey=True)
    for ax, (spec, d, ckey, log_c) in zip(axes, frames):
        c = pd.to_numeric(d[ckey], errors="coerce").to_numpy(float)
        ok = np.isfinite(c) & ((c > 0) if log_c else True)
        norm = (LogNorm if log_c else Normalize)(np.nanmin(c[ok]), np.nanmax(c[ok]))
        sc = ax.scatter(d["f_away"][ok], d["P__t_recombination"][ok], c=c[ok], s=11,
                        cmap=C.CMAP, norm=norm, linewidths=0, alpha=0.9)
        ax.set_xlabel(_lab("f_away"))
        ax.set_title(grid_title(spec["y"]))
        ax.title.set_fontweight("normal")
        ax.grid(alpha=0.15)
        C.cbar(fig, sc, ax, _lab("dwell_short" if ckey == "dwell_nominal" else ckey))
        C.stamp(ax, held_text(spec.get("fixed")), "lower right")
    axes[0].set_ylabel(C.CELLS)
    C.suptitle(fig, C.YIELD)
    return C.save(fig, Path(outdir) / f"exposure_collapse.{fmt}")


def iso_series(df, spec, offsets=(-3, 0, 3)):
    """The diagonals of the kjump1 x kjump2 grid: a constant offset in level index is a constant
    ratio r_s = kjump1,max / kjump2, hence a constant steady-state exposure. Returns
    [(offset, ratio, f_away, table sorted by kjump2)], or [] when the grid is not square."""
    x, y = spec["x"], spec["y"]
    d = df[[x, y, "P__t_recombination", "P__t_1st_association", "f_away"]].apply(
        pd.to_numeric, errors="coerce").dropna()
    lv = np.array(sorted(set(d[x]) & set(d[y])), float)
    if lv.size < 8:
        return []
    ix = {v: i for i, v in enumerate(lv)}
    on_diag = np.array([ix.get(a, -99) - ix.get(b, 99) for a, b in zip(d[x], d[y])])
    out = []
    for off in offsets:
        sel = d[on_diag == off].sort_values(y)
        if len(sel) >= 4:
            out.append((off, float((sel[x] / sel[y]).median()), float(sel["f_away"].median()), sel))
    return out


def fig_isoexposure(df, spec, outdir, fmt):
    series = iso_series(df, spec)
    if not series:
        return None
    fig, (ax,) = C.sheet(1, cbars=0, side=2.45)
    for (off, ratio, f_away, sel), c in zip(series, C.ladder(range(len(series)))):
        ax.plot(1.0 / sel[spec["y"]], sel["P__t_recombination"], "-o", ms=3, lw=1.2, color=c,
                label=f"$r_s \\approx$ {ratio:.2g}   ($f_\\mathrm{{away}} \\approx$ {f_away:.2f})")
    ax.set_xscale("log")
    ax.set_xlabel(_lab("dwell_nominal"))
    ax.set_ylabel(C.CELLS)
    ax.set_title(f"{C.YIELD}\nat fixed excursion ratio")
    C.stamp(ax, held_text(spec.get("fixed"))
            + f"\n$r_s = k_\\mathrm{{jump1,max}} / k_\\mathrm{{jump2}}$", "upper right")
    C.legend(ax, loc="lower left")
    ax.grid(alpha=0.15)
    return C.save(fig, _out(outdir, "isoexposure_dwell", spec, fmt))


# =======================================================================================
# yield_speed -- the fastest end of a kjump2 sweep is not its highest extension fraction (Fig. 3G)
# =======================================================================================
def yield_speed_series(df, spec, x_levels=None, min_p=0.05):
    """[(x level, table sorted by y with t_h and yield)], four kjump1_max references by default."""
    x, y = spec["x"], spec["y"]
    d = df[[x, y, "P__t_recombination", "th__t_recombination"]].apply(pd.to_numeric, errors="coerce")
    if x_levels is None:
        x_levels = C.levels(d[x].dropna().unique(), 4)
    out = []
    for lv in x_levels:
        sub = d[np.isclose(d[x], lv)].sort_values(y)
        sub = sub[sub["P__t_recombination"] > min_p].assign(t_h=lambda s: s["th__t_recombination"] / 60.0)
        if len(sub) >= 3:
            out.append((float(lv), sub))
    return out


def fig_yield_speed(df, spec, outdir, fmt):
    x, y = spec["x"], spec["y"]
    series = yield_speed_series(df, spec)
    all_y = np.sort(df[y].dropna().unique())
    sm = C.ladder_mappable(all_y)
    marks = ["o", "^", "s", "D", "P", "X"]

    fig, (ax,) = C.sheet(1, cbars=0, side=2.45)
    for (lv, sub), mk in zip(series, marks):
        t_h, p = sub["t_h"].to_numpy(), sub["P__t_recombination"].to_numpy()
        ax.plot(t_h, p, "-", lw=0.9, color="0.8", zorder=1)
        ax.scatter(t_h, p, c=sub[y], norm=sm.norm, cmap=sm.cmap, marker=mk, s=20,
                   linewidths=0.3, edgecolors="white", zorder=3)
        i = int(np.argmax(p))
        ax.scatter([t_h[i]], [p[i]], marker=mk, s=80, facecolors="none",
                   edgecolors=S.C["dle"], linewidths=1.2, zorder=4)
    ax.set_xlabel(C.T_EXT)
    ax.set_ylabel(C.YIELD)
    ax.set_ylim(0, 1.02)
    ax.set_title("D-loop extension fraction vs speed")
    C.subtitle(ax, held_text(spec.get("fixed")))
    ax.grid(alpha=0.15)
    handles = [plt.Line2D([], [], ls="", marker=mk, color="0.35", ms=5, label=C.value(x, lv))
               for (lv, _), mk in zip(series, marks)]
    handles.append(plt.Line2D([], [], ls="", marker="o", ms=7, markerfacecolor="none",
                              markeredgecolor=S.C["dle"], markeredgewidth=1.2,
                              label="best extension fraction"))
    C.legend(ax, handles=handles, loc="lower left", fontsize=6.5)
    C.cbar(fig, sm, ax, C.label(y))
    return C.save(fig, _out(outdir, "yield_speed", spec, fmt))


# =======================================================================================
# trans_timecourse / genome_4c -- the spatial signature, resolved in time (Fig. S3D)
# =======================================================================================
def fig_trans_timecourse(series, spec, outdir, fmt, *, capture_min, hours_4c=()):
    """`series` = {level of the second knob: trans fraction per capture}, at a fixed kjump1_max."""
    fig, (ax,) = C.sheet(1, cbars=0, side=2.45)
    levels = sorted(series)
    for lv, c in zip(levels, C.ladder(levels)):
        tr = series[lv]
        ax.plot((np.arange(tr.size) + 1) * capture_min / 60.0, tr, lw=1.2, color=c, label=f"{lv:g}")
    for h in hours_4c:
        ax.axvline(h, color="0.85", lw=0.8, ls=":", zorder=0)
    ax.set_xlabel(C.TIME)
    ax.set_ylabel(_lab("trans_contact_frac"))
    ax.set_title("Inter-chromosomal contact\nfraction over time")
    C.legend(ax, ncol=2, title=held_text(spec.get("fixed")) + "\n\n" + C.label(spec["y"]),
             loc="lower right", frameon=True, framealpha=0.85, edgecolor="none")
    ax.grid(alpha=0.15)
    return C.save(fig, _out(outdir, "trans_timecourse", spec, fmt))


def fig_genome_4c(profiles, layout, spec, outdir, fmt):
    """4C profile along the genome for a ladder of kjump1_max. Full text-block width: what is
    read is the flatness of a row, not its height."""
    C.apply()
    levels = sorted(profiles)
    fig, axes = plt.subplots(len(levels), 1, figsize=(C.PAGE_W, 0.85 * len(levels) + 0.6),
                             sharex=True, sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    ker = np.ones(5) / 5.0
    for ax, lv, c in zip(axes, levels, C.ladder(levels)):
        p = profiles[lv]
        p = np.convolve(p / p.sum(), ker, mode="same")
        ax.fill_between(np.arange(p.size), p, step="mid", color=c, lw=0)
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1e-2)
        C.stamp(ax, C.value(spec["x"], lv), "upper right")
        for b in layout["bounds"][1:-1]:
            ax.axvline(b, color="0.9", lw=0.4, zorder=0)
        for di in layout["donor_idx"]:
            ax.axvline(di, color=S.C["dle"], lw=0.8, zorder=1)
    axes[-1].set_xticks(layout["mids"])
    axes[-1].set_xticklabels(layout["order"], fontsize=6)
    axes[-1].set_xlabel("chromosome")
    axes[len(axes) // 2].set_ylabel("fraction of contacts")
    axes[0].set_title("Genome contact profile")
    C.subtitle(axes[0], held_text(spec.get("fixed")).replace("\n", ",  "))
    return C.save(fig, _out(outdir, "genome_4c", spec, fmt))


# =======================================================================================
# search_steps -- each step of the search against the variable that governs it
# =======================================================================================
def search_steps_tables(frames):
    """[(label, marker, table)] with the jump rate and the reach-to-D-loop conversion."""
    out = []
    for (name, df), mk in zip(frames, ["o", "^"]):
        d = with_conv(df)
        d["jumps_h"] = pd.to_numeric(d["moves_per_h"], errors="coerce") / 2.0
        d["conv"] = d["conv"].clip(0, 1)
        out.append((name, mk, d.dropna(subset=["jumps_h", "f_away", "conv"]).query("jumps_h > 0")))
    return out


def fig_search_steps(frames, outdir, fmt):
    """Both grids on one pair of axes; colour is the test of each collapse: ordered colour inside
    the cloud means the x variable is not enough. LEFT, reaching LYS2 against the jump rate,
    coloured by the trans share. RIGHT, the conversion against the trans share, coloured by the
    jump rate. `frames` = [(grid label, table), ...]."""
    fig, axes = C.sheet(2, sharey=True)
    prepared = search_steps_tables(frames)
    pooled = pd.concat([d for _, _, d in prepared], ignore_index=True)
    n_share = Normalize(pooled["f_away"].min(), pooled["f_away"].max())
    n_rate = LogNorm(pooled["jumps_h"].min(), pooled["jumps_h"].max())
    for name, mk, d in prepared:
        axes[0].scatter(d["jumps_h"], d["P__t_1st_association"], c=d["f_away"], norm=n_share,
                        cmap=C.CMAP, s=10, marker=mk, linewidths=0, alpha=0.85, label=name)
        axes[1].scatter(d["f_away"], d["conv"], c=d["jumps_h"], norm=n_rate,
                        cmap=C.CMAP, s=10, marker=mk, linewidths=0, alpha=0.85, label=name)
    for ax, cvar, cnorm in ((axes[0], "f_away", n_share), (axes[1], "jumps_h", n_rate)):
        sm = plt.cm.ScalarMappable(norm=cnorm, cmap=C.CMAP)
        sm.set_array([])
        C.cbar(fig, sm, ax, _lab(cvar).replace("\n", " "))
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.15)
    axes[0].set_xscale("log")
    axes[0].set_xlabel(_lab("jumps_h"))
    axes[0].set_ylabel(C.CELLS)
    axes[0].set_title(C.REACH)
    handles = [plt.Line2D([], [], ls="", marker=mk, color="0.35", ms=4, label=name)
               for name, mk, _ in prepared]
    C.legend(axes[0], handles=handles, loc="upper left", fontsize=6.5)
    axes[1].set_xlabel(_lab("f_away"))
    axes[1].set_title(C.CONV_TITLE)
    return C.save(fig, Path(outdir) / f"search_steps.{fmt}")
