#!/usr/bin/env python
"""Filament mobility: the figures of two grids, k_jump1_max against k_jump2 or tau_open.

    python src/sherpa/analysis/sweep/Lys2_LY__k_jump1_max/main.py -b STUDY_DIR [-o OUTPUT]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader as L                                                     # noqa: E402
import figures as FG                                                   # noqa: E402
import summary as SM                                                   # noqa: E402
from sherpa.analysis.sweep import common as C                          # noqa: E402
from sherpa.analysis.sweep.archive import read_npz                     # noqa: E402
from sherpa.run.executor import default_workers                        # noqa: E402

# The reference point of the study: the slice every ladder and time course is drawn through.
# A value between two simulated levels is snapped to the nearer one (and the snap is printed).
REF = {"k_jump1_max": 0.30, "tau_open": 180.0, "k_jump2": 0.05}
LOG_Y = {"tau_open": False, "k_jump2": True}
X = "k_jump1_max"


def _ref(dfp, param, override=None):
    want = float(override) if override is not None else float(
        REF.get(param, np.median(dfp[param].unique())))
    got = C.nearest(dfp[param].unique(), want)
    if not np.isclose(got, want):
        print(f"[jump]   {param}: reference {want:g} is not a simulated level, using {got:g}")
    return got


def _slice(batch, swept, n, held, value):
    """{level: simulation} along `swept`, at most n levels, where `held` is at `value`."""
    sims = {level: batch.sim_at({swept: level, held: value})
            for level in C.levels(batch.params[swept].unique(), n)}
    return {level: sim for level, sim in sims.items() if sim}


def grid_spec(batch, ref_x=None, ref_y=None):
    """What the figures say of a grid, None if it is not k_jump1_max against one parameter."""
    dfp = batch.params
    ys = [c for c in batch.changing if c != X]
    if X not in batch.changing or len(ys) != 1:
        return None
    y = ys[0]
    return {"x": X, "y": y, "log_x": True, "log_y": LOG_Y.get(y, True),
            "ref_x": _ref(dfp, X, ref_x), "ref_y": _ref(dfp, y, ref_y),
            # the knob the grid does not sweep is a fact of the simulation, read from the plan
            "fixed": {p: float(dfp[p].iloc[0]) for p in FG.KNOBS if p not in batch.changing}}


def _timecourse(batch, spec, outdir, fmt, sm):
    # the contacts of a simulation are ~5 MB, so only the reference slice is read
    x, y = spec["x"], spec["y"]
    sims = _slice(batch, y, 6, x, spec["ref_x"])
    spec = dict(spec, fixed={**spec["fixed"], x: spec["ref_x"]})
    series = {}
    for level, sim in sims.items():
        contacts, layout = read_npz(sim, f"{batch.filament}_bins_aggr.npz")["contacts"], L.read_layout(sim)
        tot = contacts.sum(axis=1)
        trans = contacts[:, layout["chroms"] != layout["dsb_chrom"]].sum(axis=1)
        series[level] = np.where(tot > 0, trans / np.maximum(tot, 1), np.nan)
    if not series:
        return []
    capture_min = float(batch.params["capture_every_min"].iloc[0])
    SM.timecourse_rows(sm, spec, series, capture_min)
    return [FG.fig_trans_timecourse(series, spec, outdir, fmt, capture_min=capture_min,
                                    hours_4c=(2, 4, 6, 8))]


def analyse_grid(name, batch, df, outdir, sm, args):
    """The figures of one grid. Returns its spec."""
    spec, fmt = grid_spec(batch, args.ref_x, args.ref_y), args.format
    if spec is None:
        print(f"[jump] {name}: expected {X} + exactly one other varying param -- skipped")
        return None
    x, y = spec["x"], spec["y"]
    print(f"\n[jump] {name}: {len(df)}/{len(batch.params)} sims · {x} x {y} · donor={batch.donor} "
          f"· n_cells={batch.n_cells} · reference slice {x}={spec['ref_x']:g}, {y}={spec['ref_y']:g}")
    for p, v in spec["fixed"].items():
        if p in REF and not np.isclose(v, REF[p]):
            print(f"[jump]   NOTE {p}: REF says {REF[p]:g}, this grid was simulated at {v:g}")
    b = df.loc[df["P__t_1st_dext"].idxmax()]
    print(f"[jump]   best D-loop extension {b['P__t_1st_dext']:.3f} at {x}={b[x]:g}, {y}={b[y]:g}")

    made = [FG.fig_exposure(df, spec, outdir, fmt),
            FG.fig_outcomes(df, spec, outdir, fmt),
            FG.fig_speed(df, spec, outdir, fmt)]
    if y == "k_jump2":
        made.append(FG.fig_isoexposure(df, spec, outdir, fmt))
        made.append(FG.fig_yield_speed(df, spec, outdir, fmt))
    SM.grid_rows(sm, spec, df, batch.n_cells)

    if not args.no_heavy:
        made += _timecourse(batch, spec, outdir, fmt, sm)
    print(f"[jump] {name}: {len([m for m in made if m])} figures")
    return spec


def _study_figures(name, batch, outdir, args):
    """finding_ecdf and genome_4c: ladders along kjump1_max at the reference slice, which is the
    same point of parameter space in every grid, so they are drawn once."""
    dfp, fmt = batch.params, args.format
    y = next(c for c in batch.changing if c != X)
    ref = _ref(dfp, y, args.ref_y)
    row = dfp[np.isclose(dfp[y].astype(float), ref)]
    fixed = {p: float(row[p].iloc[0]) for p in FG.KNOBS if p in row.columns and p != X}
    spec = {"x": X, "y": y, "log_x": True, "log_y": LOG_Y.get(y, True), "ref_y": ref,
            "tag": None, "fixed": fixed}
    print(f"\n[jump] study figures from {name}, slice {FG.held_text(fixed)!r} ({len(row)} sims)")

    made = []
    curves = {}
    for level, sim in _slice(batch, X, 8, y, ref).items():
        ecdf = read_npz(sim, f"{batch.filament}_ecdf_aggr.npz")
        curves[level] = {event: ecdf[f"{batch.donor}_{event}"]
                         for event in ("t_1st_association", "t_1st_dext")}
    if curves:
        made.append(FG.fig_ecdf(curves, spec, outdir, fmt, dt_s=batch.dt_seconds))

    if not args.no_heavy:
        sims = _slice(batch, X, 5, y, ref)
        profiles = {level: read_npz(sim, f"{batch.filament}_4c_profiles_aggr.npz")["profiles_4c"].sum(axis=0)
                    for level, sim in sims.items()}
        if profiles:
            layout = L.read_layout(next(iter(sims.values())))
            made.append(FG.fig_genome_4c(profiles, layout, spec, outdir, fmt))
    return made


def _parse_args():
    ap = argparse.ArgumentParser(description="figures of the mobility study")
    ap.add_argument("-b", "--batch", nargs="+", action="extend", required=True,
                    help="the folder that holds the two grids, or the grids")
    ap.add_argument("-o", "--output",
                    help="folder of the figures (default: sweep/ in the folder of the grids)")
    ap.add_argument("--format", default="pdf", help="format of the figures (default: pdf)")
    ap.add_argument("-w", "--workers", type=int, default=default_workers(),
                    help="number of worker processes (default: one per physical core)")
    ap.add_argument("--recompute", action="store_true", help="rebuild the table, ignore the cache")
    ap.add_argument("--no-heavy", action="store_true",
                    help="skip trans_timecourse / genome_4c (they read the ~5 MB contact arrays)")
    ap.add_argument("--ref-x", type=float, default=None,
                    help=f"reference k_jump1,max slice, overrides REF ({REF['k_jump1_max']:g})")
    ap.add_argument("--ref-y", type=float, default=None,
                    help=f"reference tau_open / k_jump2 slice, overrides REF "
                         f"({REF['tau_open']:g} / {REF['k_jump2']:g})")
    return ap.parse_args()


def main():
    args = _parse_args()
    grids = {name: batch for root in args.batch for name, batch in L.discover_grids(root).items()}
    above = os.path.commonpath([Path(b).expanduser().resolve() for b in args.batch])
    out = Path(args.output or Path(above) / "sweep")
    out.mkdir(parents=True, exist_ok=True)
    print(f"[jump] study: {len(grids)} grid(s) {list(grids)} -> {out}")

    tables = L.build_study(grids, out / "mobility_table.tsv", args.workers, args.recompute)
    ys = [y for y in ("k_jump2", "tau_open") if any(y in batch.changing for batch in grids.values())]
    sm = C.Summary(X, *ys)
    specs = {}
    for name, batch in grids.items():
        spec = analyse_grid(name, batch, tables[name], out, sm, args)
        if spec is not None:
            specs[name] = spec

    if specs:
        first = next(iter(specs))
        made = _study_figures(first, grids[first], out, args)
        frames = [(FG.grid_title(specs[n]["y"]), tables[n]) for n in specs]
        made.append(FG.fig_search_steps(frames, out, args.format))
        made.append(FG.fig_cost([(specs[n], tables[n]) for n in specs], out, args.format))
        SM.study_rows(sm, frames)
        print(f"[jump] {len([m for m in made if m])} study figures")

    if len(specs) > 1:
        # yield against exposure, coloured by the grain of that exposure: 1/kjump2 (exact, from
        # the knob) on one grid, tau_open on the other
        frames = []
        for name, spec in specs.items():
            d = tables[name]
            if spec["y"] == "k_jump2":
                frames.append((spec, d.assign(dwell_nominal=1.0 / d["k_jump2"]), "dwell_nominal", True))
            else:
                frames.append((spec, d, "tau_open", False))
        print(f"[jump] cross-grid collapse -> {FG.fig_collapse(frames, out, args.format)}")

    p, t = sm.write(out)
    print(f"[jump] {len(t)} quoted numbers -> {p.name}")


if __name__ == "__main__":
    main()
