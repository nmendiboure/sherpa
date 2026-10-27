#!/usr/bin/env python
# Filament mobility: two grids that sweep kjump1_max against kjump2 or tau_open (Fig. 3, S3).
#
#   python src/sherpa/classic/analysis/sweep/Lys2-LY__jump/main.py -b <study root> [-o OUT] [--no-heavy]

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader as L                                                     # noqa: E402
import figures as FG                                                   # noqa: E402
import summary as SM                                                   # noqa: E402
from sherpa.classic.analysis.sweep import common as C                          # noqa: E402

# The reference point of the study: the slice every ladder and time course is drawn through.
# A value between two simulated levels is snapped to the nearer one (and the snap is printed).
REF = {"r_jump1_max": 0.30, "tau_open": 180.0, "r_jump2": 0.05}
LOG_Y = {"tau_open": False, "r_jump2": True}
X = "r_jump1_max"


def _ref(dfp, param, override=None):
    want = float(override) if override is not None else float(
        REF.get(param, np.median(dfp[param].unique())))
    got = C.nearest(dfp[param].unique(), want)
    if not np.isclose(got, want):
        print(f"[jump]   {param}: reference {want:g} is not a simulated level, using {got:g}")
    return got


def _uids_at(dfp, uid2tar, col, values, fixed_col, fixed_val):
    out = {}
    sub = dfp[np.isclose(dfp[fixed_col].astype(float), float(fixed_val))]
    for v in values:
        hit = sub[np.isclose(sub[col].astype(float), float(v))]
        if len(hit) and hit["uid"].iloc[0] in uid2tar:
            out[float(v)] = uid2tar[hit["uid"].iloc[0]]
    return out


def grid_spec(grid_dir, ref_x=None, ref_y=None):
    dfp, uid2tar, fil, donor, n_cells, dt_s = L.resolve_batch(grid_dir)
    changing = L.changing_params(dfp)
    ys = [c for c in changing if c != X]
    if X not in changing or len(ys) != 1:
        return None
    y = ys[0]
    spec = {"x": X, "y": y, "log_x": True, "log_y": LOG_Y.get(y, True),
            "ref_x": _ref(dfp, X, ref_x), "ref_y": _ref(dfp, y, ref_y)}
    # the knob the grid does not sweep is a fact of the simulation, read from the plan
    spec["fixed"] = {p: float(dfp[p].iloc[0]) for p in FG.KNOBS
                     if p in dfp.columns and p not in changing}
    return spec, dfp, uid2tar, fil, donor, n_cells, dt_s


def analyse_grid(name, grid_dir, df, outdir, sm, *, fmt="pdf", heavy=True, ref_x=None, ref_y=None):
    got = grid_spec(grid_dir, ref_x, ref_y)
    if got is None:
        print(f"[jump] {name}: expected {X} + exactly one other varying param -- skipped")
        return None
    spec, dfp, uid2tar, fil, donor, n_cells, dt_s = got
    x, y = spec["x"], spec["y"]
    print(f"\n[jump] {name}: {len(df)}/{len(dfp)} sims · {x} x {y} · donor={donor} "
          f"· n_cells={n_cells} · reference slice {x}={spec['ref_x']:g}, {y}={spec['ref_y']:g}")
    for p, v in spec["fixed"].items():
        if p in REF and not np.isclose(v, REF[p]):
            print(f"[jump]   NOTE {p}: REF says {REF[p]:g}, this grid was simulated at {v:g}")
    b = df.loc[df["P__t_recombination"].idxmax()]
    print(f"[jump]   best recombination {b['P__t_recombination']:.3f} at {x}={b[x]:g}, {y}={b[y]:g}")

    made = [FG.fig_exposure(df, spec, outdir, fmt),
            FG.fig_outcomes(df, spec, outdir, fmt),
            FG.fig_speed(df, spec, outdir, fmt)]
    if y == "r_jump2":
        made.append(FG.fig_isoexposure(df, spec, outdir, fmt))
        made.append(FG.fig_yield_speed(df, spec, outdir, fmt))
    SM.grid_rows(sm, spec, df, n_cells)

    if heavy:
        made += _timecourse(dfp, uid2tar, fil, spec, outdir, fmt, sm)
    print(f"[jump] {name}: {len([m for m in made if m])} figures")
    return spec


def _timecourse(dfp, uid2tar, fil, spec, outdir, fmt, sm):
    # the per-sim contact array is ~5 MB, so only the reference slice is read
    x, y = spec["x"], spec["y"]
    tars = _uids_at(dfp, uid2tar, y, C.levels(dfp[y].unique(), 6), x, spec["ref_x"])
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
    SM.timecourse_rows(sm, spec, series, capture_min)
    return [FG.fig_trans_timecourse(series, spec, outdir, fmt, capture_min=capture_min,
                                    hours_4c=(2, 4, 6, 8))]


def _study_figures(name, grid_dir, outdir, *, fmt="pdf", heavy=True, ref_y=None):
    """finding_ecdf and genome_4c: ladders along kjump1_max at the reference slice, which is the
    same point of parameter space in every grid, so they are drawn once."""
    dfp, uid2tar, fil, donor, _n_cells, dt_s = L.resolve_batch(grid_dir)
    y = next(c for c in L.changing_params(dfp) if c != X)
    ref = _ref(dfp, y, ref_y)
    row = dfp[np.isclose(dfp[y].astype(float), ref)]
    fixed = {p: float(row[p].iloc[0]) for p in FG.KNOBS if p in row.columns and p != X}
    spec = {"x": X, "y": y, "log_x": True, "log_y": LOG_Y.get(y, True), "ref_y": ref,
            "tag": None, "fixed": fixed}
    print(f"\n[jump] study figures from {name}, slice {FG.held_text(fixed)!r} ({len(row)} sims)")

    made = []
    tars = _uids_at(dfp, uid2tar, X, C.levels(dfp[X].unique(), 8), y, ref)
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
        tars = _uids_at(dfp, uid2tar, X, C.levels(dfp[X].unique(), 5), y, ref)
        profiles = {lv: L.load_4c(None, tp, fil).sum(axis=0) for lv, tp in tars.items()}
        if profiles:
            layout = L.chrom_layout(L.load_bins_meta(next(iter(tars.values()))))
            made.append(FG.fig_genome_4c(profiles, layout, spec, outdir, fmt))
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description="filament mobility sweep figures (Fig. 3, S3)")
    ap.add_argument("-b", "--batch", action="append", required=True,
                    help="study root (or a single grid dir); repeatable")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <root>/sweep)")
    ap.add_argument("--fmt", default="pdf", help="figure format")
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
        out = Path(args.batch[0]).expanduser().resolve() / "sweep"
    else:
        out = Path(os.path.commonpath([str(Path(b).resolve()) for b in args.batch])) / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[jump] study: {len(grids)} grid(s) {[n for n, _ in grids]} -> {out}")

    tables = L.build_study(grids, out / "mobility_table.tsv",
                           n_threads=args.threads, recompute=args.recompute)

    ys = [y for y in ("r_jump2", "tau_open")
          if any(y in tables[n][1]["changing"] for n, _ in grids)]
    sm = C.Summary(X, *ys)
    specs = {}
    for name, gdir in grids:
        spec = analyse_grid(name, gdir, tables[name][0], out, sm, fmt=args.fmt,
                            heavy=not args.no_heavy, ref_x=args.ref_x, ref_y=args.ref_y)
        if spec is not None:
            specs[name] = spec

    if specs:
        made = _study_figures(grids[0][0], grids[0][1], out, fmt=args.fmt,
                              heavy=not args.no_heavy, ref_y=args.ref_y)
        frames = [(FG.grid_title(specs[n]["y"]), tables[n][0]) for n in specs]
        made.append(FG.fig_search_steps(frames, out, args.fmt))
        made.append(FG.fig_cost([(specs[n], tables[n][0]) for n in specs], out, args.fmt))
        SM.study_rows(sm, frames)
        print(f"[jump] {len([m for m in made if m])} study figures")

    if len(specs) > 1:
        # yield against exposure, coloured by the grain of that exposure: 1/kjump2 (exact, from
        # the knob) on one grid, tau_open on the other
        frames = []
        for name, spec in specs.items():
            d = tables[name][0]
            if spec["y"] == "r_jump2":
                frames.append((spec, d.assign(dwell_nominal=1.0 / d["r_jump2"]), "dwell_nominal", True))
            else:
                frames.append((spec, d, "tau_open", False))
        print(f"[jump] cross-grid collapse -> {FG.fig_collapse(frames, out, args.fmt)}")

    p, t = sm.write(out)
    print(f"[jump] {len(t)} quoted numbers -> {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
