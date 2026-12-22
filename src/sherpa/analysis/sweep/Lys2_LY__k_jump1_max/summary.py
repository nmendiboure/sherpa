"""The numbers the text quotes from the mobility study."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sherpa.analysis.sweep import common as C

import figures as FG

# One row per number a figure of the mobility study draws or the text quotes. Rows of one grid
# are prefixed by the knob that grid sweeps against kjump1_max (r_jump2__ or tau_open__); rows
# that pool the grids carry no prefix.


def _ends(df, x, y):
    lo = df.nsmallest(1, "f_away").iloc[0]
    hi = df.nlargest(1, "f_away").iloc[0]
    return lo, hi


def _speed_range(df, x, y, tcol, pcol, log_y, n_levels=9, min_p=0.05):
    # the t1/2 range fig_speed draws: masked as it does, along the same ladder of y
    d = df.copy()
    d.loc[d[pcol] < min_p, tcol] = np.nan
    lv = C.levels(np.sort(d[y].dropna().unique()), n_levels)
    v = pd.concat([d[d[y] == l].groupby(x)[tcol].median() for l in lv]).dropna()
    return (float(v.max()), float(v.min())) if len(v) else (np.nan, np.nan)


def grid_rows(sm, spec, df, n_cells):
    x, y = spec["x"], spec["y"]
    tag = f"{y}__"
    add = sm.add
    add(f"{tag}grid", f"{df[x].nunique()} x {df[y].nunique()} = {len(df)}", f"{x} x {y}")
    add(f"{tag}n_cells", n_cells, "parameters_space.tsv")
    for p, v in (spec.get("fixed") or {}).items():
        add(f"{tag}held_{p}", float(v), "the value the grid was simulated at")
    add(f"{tag}ref_slice", f"{x}={spec['ref_x']:g}, {y}={spec['ref_y']:g}",
        "the slice the ladders and time courses are drawn at")

    # --- exposure ------------------------------------------------------------------------
    add(f"{tag}f_away_min", df["f_away"].min(), "time away / lifetime, min over the grid")
    add(f"{tag}f_away_max", df["f_away"].max(), "same, max")
    add(f"{tag}inter_floor", df["inter_contact_frac"].min(), "inter-chromosomal contact fraction of an immobile filament")
    add(f"{tag}inter_max", df["inter_contact_frac"].max(), "inter-chromosomal contact fraction, max over the grid")
    add(f"{tag}moves_per_h_max", df["moves_per_h"].max(), "move rate, max over the grid")

    # --- outcomes ------------------------------------------------------------------------
    lo, hi = _ends(df, x, y)
    for col, name in (("P__t_1st_association", "reaching"), ("P__t_1st_dloop", "dloop"),
                      ("P__t_1st_dext", "dext")):
        add(f"{tag}{name}_immobile", lo[col], f"{col} at the least exposed point")
        add(f"{tag}{name}_mobile", hi[col], f"{col} at the most exposed point")
        add(f"{tag}{name}_min", df[col].min(), f"{col}.min()")
        add(f"{tag}{name}_max", df[col].max(), f"{col}.max()")
    add(f"{tag}dloop_fold", hi["P__t_1st_dloop"] / lo["P__t_1st_dloop"], "D-loop with LYS2, mobile / immobile")
    b = df.loc[df["P__t_1st_dext"].idxmax()]
    add(f"{tag}best_yield", b["P__t_1st_dext"], "max P__t_1st_dext")
    add(f"{tag}best_yield_at", f"{x}={b[x]:g}, {y}={b[y]:g}", "where the yield peaks")
    add(f"{tag}best_yield_thalf_h", b["th__t_1st_dext"], "t1/2 to extend there, hours")

    # --- invasion quality ----------------------------------------------------------------
    d = FG.with_conv(df)
    add(f"{tag}conv_min", d["conv"].min(), "cells with a D-loop / cells reaching LYS2, min")
    add(f"{tag}conv_max", d["conv"].max(), "same, max")
    fid = d.dropna(subset=["fidelity"])
    add(f"{tag}fidelity_confined", fid.nsmallest(10, "f_away")["fidelity"].median(),
        "median fidelity of the 10 least exposed points")
    add(f"{tag}fidelity_mobile", fid.nlargest(10, "f_away")["fidelity"].median(),
        "median fidelity of the 10 most exposed points")
    add(f"{tag}fidelity_max", fid["fidelity"].max(), "fidelity.max()")

    # --- speed ---------------------------------------------------------------------------
    for tcol, pcol, name in (("th__t_1st_association", "P__t_1st_association", "reaching"),
                             ("th__t_1st_dext", "P__t_1st_dext", "dext")):
        slow, fast = _speed_range(df, x, y, tcol, pcol, spec["log_y"])
        add(f"{tag}thalf_{name}_slowest_h", slow, f"max of the {tcol} ladder fig_speed draws")
        add(f"{tag}thalf_{name}_fastest_h", fast, "min of the same ladder")

    # --- the collapse --------------------------------------------------------------------
    add(f"{tag}yield_spread_by_exposure", C.spread(df, "f_away", "P__t_1st_dext"),
        "median p90-p10 of yield in 12 log bins of f_away (0 = one curve)")

    if y == "k_jump2":
        # --- iso-exposure diagonals -----------------------------------------------------
        for off, ratio, f_away, sel in FG.iso_series(df, spec):
            p = sel["P__t_1st_dext"]
            add(f"{tag}iso_{off:+d}_ratio", ratio, "median kjump1,max / kjump2 along the diagonal")
            add(f"{tag}iso_{off:+d}_f_away", f_away, "median time away / lifetime along it")
            add(f"{tag}iso_{off:+d}_yield_max", p.max(), "max yield along the diagonal")
            add(f"{tag}iso_{off:+d}_yield_min", p.min(), "min yield along the diagonal")
            add(f"{tag}iso_{off:+d}_yield_fold", p.max() / p.min(), "max / min")
        # --- yield vs speed --------------------------------------------------------------
        for lv, sub in FG.yield_speed_series(df, spec):
            i_best = sub["P__t_1st_dext"].idxmax()
            i_fast = sub["th__t_1st_dext"].idxmin()
            add(f"{tag}ys_{lv:g}_best_yield", sub.loc[i_best, "P__t_1st_dext"],
                f"best yield at {x}={lv:g}")
            add(f"{tag}ys_{lv:g}_best_yield_kjump2", sub.loc[i_best, y], "kjump2 of that point")
            add(f"{tag}ys_{lv:g}_best_yield_thalf_h", sub.loc[i_best, "th__t_1st_dext"], "t1/2 of that point, hours")
            add(f"{tag}ys_{lv:g}_fastest_thalf_h", sub.loc[i_fast, "th__t_1st_dext"], f"fastest t1/2 at {x}={lv:g}")
            add(f"{tag}ys_{lv:g}_fastest_kjump2", sub.loc[i_fast, y], "kjump2 of that point")
            add(f"{tag}ys_{lv:g}_fastest_yield", sub.loc[i_fast, "P__t_1st_dext"], "yield of that point")


def timecourse_rows(sm, spec, series, dump_every):
    tag = f"{spec['y']}__"
    for lv, tr in sorted(series.items()):
        tr = np.asarray(tr, float)
        ok = np.isfinite(tr)
        end = float(np.nanmean(tr[-max(1, int(30 * 60 / dump_every)):]))
        t90 = (np.flatnonzero(ok)[np.argmax(tr[ok] >= tr[ok][0] + 0.9 * (end - tr[ok][0]))]
               if ok.any() else np.nan)
        sm.add(f"{tag}inter_at_8h_{spec['y']}_{lv:g}", end,
               f"inter-chromosomal contact fraction over the last 30 min, {spec['y']}={lv:g}")
        sm.add(f"{tag}inter_t90_h_{spec['y']}_{lv:g}", float(t90 * dump_every / 3600),
               "time at which 90% of the rise is reached, hours")


def study_rows(sm, frames):
    """Rows pooling the grids: the search_steps residuals."""
    prepared = FG.search_steps_tables(frames)
    pooled = pd.concat([d for _, _, d in prepared], ignore_index=True)
    for by in ("jumps_h", "f_away"):
        sm.add(f"reaching_spread_by_{by}", C.spread(pooled, by, "P__t_1st_association"),
               f"median p90-p10 of P(reach LYS2) in 12 log bins of {by}, both grids pooled")
        sm.add(f"conv_spread_by_{by}", C.spread(pooled, by, "conv"),
               f"median p90-p10 of the reach-to-D-loop conversion in 12 log bins of {by}")
