#!/usr/bin/env python

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path

import numpy as np

# self-contained apart from the shared style sheet, matching the other sweep/ scripts
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader as L                                                     # noqa: E402
import figures as FG                                                   # noqa: E402


# =======================================================================================
# THE REFERENCE POINT OF THE STUDY -- edit here, and every figure that has to pin a knob
# pins it here. One place, so the ecdf, the 4C ladder and the time course are all slices
# through the SAME point of parameter space and can be read against each other.
#
# These are decisions, not measurements: nothing is picked from the results. A value that
# falls between two simulated levels is fine, it is snapped to the nearer one (and the snap
# is printed). Overridable per run with --ref-x / --ref-y.
# =======================================================================================
REF = {
    "r_jump1_max": 0.30,        # min^-1  -- ceiling of the resection-gated jump rate
    "tau_open":    180.0,       # min     -- half-opening time of the gate
    "r_jump2":     0.05,        # min^-1  -- return rate to the DSB bin
}

LOG_Y = {"tau_open": False, "r_jump2": True}


def _nearest(levels, value):
    levels = np.asarray(sorted(levels), float)
    return float(levels[int(np.argmin(np.abs(levels - float(value))))])


def _ref(dfp, param, override=None):
    """The level at which the figures pin `param`: REF, or the command line, snapped to a
    level the grid actually ran -- a slice that was never simulated has no sims to draw."""
    want = float(override) if override is not None else float(
        REF.get(param, np.median(dfp[param].unique())))
    got = _nearest(dfp[param].unique(), want)
    if not np.isclose(got, want):
        print(f"[jump]   {param}: reference {want:g} is not a simulated level, using {got:g}")
    return got


def _ladder(levels, n):
    """n levels spread evenly in log across the available ones, endpoints kept."""
    lv = np.asarray(sorted(levels), float)
    if lv.size <= n:
        return list(lv)
    idx = np.unique(np.round(np.linspace(0, lv.size - 1, n)).astype(int))
    return list(lv[idx])


def _uids_at(dfp, uid2tar, col, values, fixed_col, fixed_val):
    """{level: tar path} for one row (or column) of the grid."""
    out = {}
    sub = dfp[np.isclose(dfp[fixed_col].astype(float), float(fixed_val))]
    for v in values:
        hit = sub[np.isclose(sub[col].astype(float), float(v))]
        if len(hit) and hit["uid"].iloc[0] in uid2tar:
            out[float(v)] = uid2tar[hit["uid"].iloc[0]]
    return out


# ---------------------------------------------------------------------------------------
def analyse_grid(name, grid_dir, df, meta, outdir, *, fmt="pdf", heavy=True,
                 ref_x=None, ref_y=None):
    """Every per-grid figure of one grid, into the study's shared analysis dir."""
    dfp, uid2tar, fil, donor, n_cells, dt_s = L.resolve_batch(grid_dir)
    changing = L.changing_params(dfp)
    x = "r_jump1_max"
    ys = [c for c in changing if c != x]
    if x not in changing or len(ys) != 1:
        print(f"[jump] {name}: expected r_jump1_max + exactly one other varying param, "
              f"got {changing} -- skipped")
        return None
    y = ys[0]

    spec = {"x": x, "y": y, "log_x": True, "log_y": LOG_Y.get(y, True)}
    spec["ref_x"] = _ref(dfp, x, ref_x)
    spec["ref_y"] = _ref(dfp, y, ref_y)
    # The knob this grid does NOT sweep is on no axis either, but it is a FACT rather than a
    # choice -- it is whatever the sims were run at. Read from the plan, and only checked
    # against REF below. It travels with the spec so each figure can state it.
    spec["fixed"] = {p: float(dfp[p].iloc[0]) for p in FG.KNOBS
                     if p in dfp.columns and p not in changing}

    print(f"\n[jump] {name}: {len(df)}/{len(dfp)} sims · {x} x {y} · donor={donor} "
          f"· n_cells={n_cells} · reference slice {x}={spec['ref_x']:g}, {y}={spec['ref_y']:g}")
    for p, v in spec["fixed"].items():
        if p in REF and not np.isclose(v, REF[p]):
            print(f"[jump]   NOTE {p}: REF says {REF[p]:g}, this grid was SIMULATED at {v:g}"
                  f" -- the figures state {v:g}, which is what was run")
    # not used to place anything: printed so the reference above can be chosen knowing it
    best = df.groupby(x)["P__t_recombination"].median()
    print(f"[jump]   best median recombination {best.max():.2f} at {x}={best.idxmax():g}"
          f" (reference is {spec['ref_x']:g})")
    _report(df, spec)

    made = [FG.fig_exposure(df, spec, outdir, fmt),
            FG.fig_outcomes(df, spec, outdir, fmt),
            FG.fig_cost(df, spec, outdir, fmt),
            FG.fig_speed(df, spec, outdir, fmt)]

    if y == "r_jump2":
        made.append(FG.fig_isoexposure(df, spec, outdir, fmt))
        made.append(FG.fig_yield_speed(df, spec, outdir, fmt))

    # --- heavy panels: the spatiotemporal arrays, read for a slice only ------------------
    if heavy:
        made += _spatial(dfp, uid2tar, fil, spec, outdir, fmt)

    print(f"[jump] {name}: {len([m for m in made if m])} figures")
    return spec


def _spatial(dfp, uid2tar, fil, spec, outdir, fmt):
    """trans_timecourse: the per-sim contact array is ~5 MB, so only one slice is read.

    This one IS per grid -- the curves are levels of the second knob, and tau_open and
    kjump2 write very different shapes.
    """
    x, y = spec["x"], spec["y"]
    tars = _uids_at(dfp, uid2tar, y, _ladder(dfp[y].unique(), 6), x, spec["ref_x"])
    # the curves are the y ladder, so x is pinned here as well and joins the knobs the panel
    # is conditional on -- without this the figure never says at which kjump1_max it is drawn
    spec = dict(spec, fixed={**spec.get("fixed", {}), x: spec["ref_x"]})
    series, layout = {}, None
    for lv, tp in tars.items():
        contacts, meta = L.load_timecourse(None, tp, fil)
        layout = layout or L.chrom_layout(meta)
        tot = contacts.sum(axis=1)
        trans = contacts[:, layout["chroms"] != layout["dsb_chrom"]].sum(axis=1)
        series[lv] = np.where(tot > 0, trans / np.maximum(tot, 1), np.nan)
    if not series:
        return []
    capture_min = (float(dfp["capture_every_min"].iloc[0])
                   if "capture_every_min" in dfp.columns else 2.0)
    return [FG.fig_trans_timecourse(series, spec, outdir, fmt, capture_min=capture_min,
                                    hours_4c=(2, 4, 6, 8))]


def _study_figures(name, grid_dir, outdir, *, fmt="pdf", heavy=True, ref_y=None):
    """finding_ecdf and genome_4c, drawn ONCE for the whole study.

    Both are ladders along kjump1_max at the reference slice of the second knob -- and that
    slice is the same point of parameter space in every grid (tau_open = 180 min AND
    kjump2 = 0.05 /min), down to the same uids and bit-identical outputs. Drawing them per
    grid produced two copies of one figure, so they are study figures, not grid figures.
    """
    dfp, uid2tar, fil, donor, _n_cells, dt_s = L.resolve_batch(grid_dir)
    x = "r_jump1_max"
    y = next(c for c in L.changing_params(dfp) if c != x)
    ref = _ref(dfp, y, ref_y)
    row = dfp[np.isclose(dfp[y].astype(float), ref)]
    # x is the ladder; everything else the telegraph owns is held, ref included
    fixed = {p: float(row[p].iloc[0]) for p in FG.KNOBS if p in row.columns and p != x}
    spec = {"x": x, "y": y, "log_x": True, "log_y": LOG_Y.get(y, True), "ref_y": ref,
            "tag": None, "fixed": fixed}
    print(f"\n[jump] study figures from {name}, slice {FG.fixed_label(fixed)} ({len(row)} sims)")

    made = []
    tars = _uids_at(dfp, uid2tar, x, _ladder(dfp[x].unique(), 8), y, ref)
    curves = {}
    for lv, tp in tars.items():
        blobs = L._read_members(tp, (f"{fil}_ecdf_aggr.npz",))
        with np.load(io.BytesIO(blobs[f"{fil}_ecdf_aggr.npz"])) as z:
            curves[lv] = {ev: np.asarray(z[f"{donor}_{ev}"], float)
                          for ev in ("t_1st_association", "t_recombination")
                          if f"{donor}_{ev}" in z.files}
    if curves:
        made.append(FG.fig_ecdf(curves, spec, outdir, fmt, dt_s=dt_s))

    if heavy:
        tars = _uids_at(dfp, uid2tar, x, _ladder(dfp[x].unique(), 5), y, ref)
        profiles = {lv: L.load_4c(None, tp, fil).sum(axis=0) for lv, tp in tars.items()}
        if profiles:
            layout = L.chrom_layout(L.load_bins_meta(next(iter(tars.values()))))
            made.append(FG.fig_genome_4c(profiles, layout, spec, outdir, fmt))
    return made


# ---------------------------------------------------------------------------------------
def _report(df, spec):
    """The numbers that belong in the text rather than in a panel."""
    x, y = spec["x"], spec["y"]
    lo = df.nsmallest(1, "f_away").iloc[0]
    hi = df.nlargest(1, "f_away").iloc[0]
    print(f"[jump]   immobile end ({x}={lo[x]:g}, {y}={lo[y]:g}): {lo['f_away']:.3f} of its life "
          f"away, trans contacts {lo['trans_contact_frac']:.2f} -> "
          f"finds LYS2 {lo['P__t_1st_association']:.2f}, recombines {lo['P__t_recombination']:.2f}")
    print(f"[jump]   mobile end  ({x}={hi[x]:g}, {y}={hi[y]:g}): {hi['f_away']:.3f} away, "
          f"trans contacts {hi['trans_contact_frac']:.2f} -> "
          f"finds {hi['P__t_1st_association']:.2f}, recombines {hi['P__t_recombination']:.2f}")

    b = df.loc[df["P__t_recombination"].idxmax()]
    print(f"[jump]   best recombination {b['P__t_recombination']:.3f} at {x}={b[x]:g}, "
          f"{y}={b[y]:g} (cycles {b['n_cycles']:.0f} of {b['dwell_min']:.1f} min in trans, "
          f"t1/2 = {b['th__t_recombination'] / 60.0:.1f} h)")

    # Does anything survive at FIXED exposure? The dwell-time claim, as a number -- on the
    # exact 1/kjump2 and not on `dwell_min`, for the reason given above LABELS. Only the grid
    # that sweeps kjump2 can answer it: on the tau_open grid the dwell is held constant, and
    # the measured one only appears to move there because tau_open shifts when the run stops.
    if "r_jump2" in df.columns and df["r_jump2"].nunique() > 1:
        d = df.dropna(subset=["f_away", "r_jump2", "P__t_recombination"])
        band = d[(d["f_away"] > d["f_away"].median() * 0.9)
                 & (d["f_away"] < d["f_away"].median() * 1.1)]
        if len(band) > 4:
            r = (1.0 / band["r_jump2"]).corr(band["P__t_recombination"], method="spearman")
            print(f"[jump]   at fixed exposure ({len(band)} sims, f_away~{band['f_away'].median():.2f}): "
                  f"outcome vs dwell time rho={r:+.2f}, spread "
                  f"{band['P__t_recombination'].min():.2f}-{band['P__t_recombination'].max():.2f}")

    fid = df.dropna(subset=["fidelity"])
    if len(fid):
        print(f"[jump]   D-loop fidelity: {fid.nsmallest(10, 'f_away')['fidelity'].median():.2f} "
              f"(confined) -> {fid.nlargest(10, 'f_away')['fidelity'].median():.2f} (mobile)")


def main(argv=None):
    ap = argparse.ArgumentParser(description="filament mobility sweep figures (3-D search section)")
    ap.add_argument("-b", "--batch", action="append", required=True,
                    help="study root (or a single grid dir); repeatable")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <root>/analysis)")
    ap.add_argument("--fmt", default="pdf", help="figure format (pdf for print, png for slides)")
    ap.add_argument("-t", "--threads", type=int, default=8, help="workers for the tar pass")
    ap.add_argument("--recompute", action="store_true", help="rebuild the table, ignore the cache")
    ap.add_argument("--no-heavy", action="store_true",
                    help="skip trans_timecourse / genome_4c (they read the ~5 MB contact arrays)")
    ap.add_argument("--ref-x", type=float, default=None,
                    help=f"reference k_jump1,max slice, overrides REF ({REF['r_jump1_max']:g})")
    ap.add_argument("--ref-y", type=float, default=None,
                    help=f"reference tau_open / k_jump2 slice, overrides REF "
                         f"({REF['tau_open']:g} / {REF['r_jump2']:g})")
    args = ap.parse_args(argv)

    grids = [g for root in args.batch for g in L.discover_grids(root)]
    if args.out:
        out = Path(args.out)
    elif len(args.batch) == 1:
        out = Path(args.batch[0]).expanduser().resolve() / "analysis"
    else:
        out = Path(os.path.commonpath([str(Path(b).resolve()) for b in args.batch])) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[jump] study: {len(grids)} grid(s) {[n for n, _ in grids]} -> {out}")

    tables = L.build_study(grids, out / "mobility_table.tsv",
                           n_threads=args.threads, recompute=args.recompute)

    specs = {}
    for name, gdir in grids:
        df, meta = tables[name]
        spec = analyse_grid(name, gdir, df, meta, out, fmt=args.fmt, heavy=not args.no_heavy,
                            ref_x=args.ref_x, ref_y=args.ref_y)
        if spec is not None:
            specs[name] = spec

    if specs:
        made = _study_figures(grids[0][0], grids[0][1], out, fmt=args.fmt,
                              heavy=not args.no_heavy, ref_y=args.ref_y)
        # both grids on one pair of axes -- each grid keeps its marker, because whether they
        # superpose is the finding, not a licence taken in advance
        made.append(FG.fig_search_steps(
            [(FG.grid_label(specs[n]["y"], specs[n].get("fixed")), tables[n][0])
             for n in specs], out, args.fmt))
        print(f"[jump] {len([m for m in made if m])} study figures")

    if len(specs) > 1:
        frames = []
        for name, spec in specs.items():
            # The grain of the exposure is the dwell time in trans, which IS 1/kjump2 -- taken
            # from the knob, not from `dwell_min`: the measured mean is truncated by the stop
            # at recombination, and the truncation is itself a function of kjump1, so it would
            # smuggle the x axis into the colour. Same definition as `isoexposure_dwell`'s x.
            d = tables[name][0]
            if spec["y"] == "r_jump2":
                ckey, d = "dwell_nominal", d.assign(dwell_nominal=1.0 / d["r_jump2"])
            else:
                ckey = "tau_open"
            # Both panels are yield vs exposure -- the suptitle says that once. What tells
            # them apart is the grid each cloud comes from, so that is what the panel is
            # titled; the colourbar already names what the colour is.
            title = ("$k_\\mathrm{jump1} \\times k_\\mathrm{jump2}$ grid" if spec["y"] == "r_jump2"
                     else "$k_\\mathrm{jump1} \\times \\tau_\\mathrm{open}$ grid")
            frames.append((title, d, ckey, ckey == "dwell_nominal", spec.get("fixed")))
        print(f"\n[jump] cross-grid collapse -> {FG.fig_collapse(frames, out, args.fmt)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
