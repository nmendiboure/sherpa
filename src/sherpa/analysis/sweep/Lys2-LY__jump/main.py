#!/usr/bin/env python
"""Standalone sweep analysis for the filament-MOBILITY study -- the 3-D / spatial section.

One study, two grids, one figure set:

    Lys2-LY__jump/Lys2-LY__r_jump1__tau_open   kjump1_max x tau_open  (kjump2 = 0.05/min)
    Lys2-LY__jump/Lys2-LY__r_jump1__r_jump2    kjump1_max x kjump2    (tau_open = 180 min)

Point -b at the STUDY root and both grids are discovered, analysed and written side by
side into <root>/analysis/, together with the cross-grid collapse that only
exists because the two grids are read against each other. Each per-grid figure carries
its grid in the file name (..._map__tau_open.pdf / ..._map__r_jump2.pdf), so the same
panel of both grids sorts next to itself.

The sims are ARCHIVED: one uncompressed <uid>.tar per sim under part_*/, never extracted.
`loader` reads the two small members it needs straight out of each tar, so nothing is
unpacked and the ~920-sim pass takes about a minute. The tidy table is then cached as one
TSV for the whole study, so re-drawing is instant.

Run standalone (sherpa must be importable, e.g. the sherpa_env conda env):

    python src/sherpa/analysis/sweep/Lys2-LY__jump/main.py \\
        -b .../archive_factors/Lys2-LY__jump [-o OUTDIR] [--fmt pdf] [-t 8]
        [--recompute] [--no-heavy]

-b also accepts a single grid directory (then there is simply no collapse figure), and
may be repeated to pull grids from several roots into one analysis dir.
"""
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


# the level each grid holds FIXED for the other knob -- the natural reference slice
REF_Y = {"tau_open": 180.0, "r_jump2": 0.05}
LOG_Y = {"tau_open": False, "r_jump2": True}


def _nearest(levels, value):
    levels = np.asarray(sorted(levels), float)
    return float(levels[int(np.argmin(np.abs(levels - float(value))))])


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
    spec["ref_y"] = _nearest(dfp[y].unique(), ref_y if ref_y is not None
                             else REF_Y.get(y, np.median(dfp[y].unique())))
    # default reference kjump1_max = where the outcome is best, i.e. where the model lives
    best = df.groupby(x)["P__t_recombination"].median()
    spec["ref_x"] = _nearest(dfp[x].unique(), ref_x if ref_x is not None else best.idxmax())

    print(f"\n[jump] {name}: {len(df)}/{len(dfp)} sims · {x} x {y} · donor={donor} "
          f"· n_cells={n_cells} · reference slice {y}={spec['ref_y']:g}, {x}={spec['ref_x']:g}")
    _report(df, spec)

    made = [FG.fig_exposure(df, spec, outdir, fmt),
            FG.fig_outcomes(df, spec, outdir, fmt),
            FG.fig_cost(df, spec, outdir, fmt),
            FG.fig_speed(df, spec, outdir, fmt)]

    if y == "r_jump2":
        made.append(FG.fig_isoexposure(df, spec, outdir, fmt))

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
    ref = _nearest(dfp[y].unique(), ref_y if ref_y is not None else REF_Y.get(y))
    row = dfp[np.isclose(dfp[y].astype(float), ref)]
    label = ",  ".join(f"{FG._sym(p)} = {float(row[p].iloc[0]):g}"
                       for p in ("tau_open", "r_jump2") if p in row.columns)
    spec = {"x": x, "y": y, "log_x": True, "log_y": LOG_Y.get(y, True), "ref_y": ref,
            "tag": None, "ref_label": label}
    print(f"\n[jump] study figures from {name}, slice {label} ({len(row)} sims)")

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

    # does anything survive at FIXED exposure? the dwell-time claim, as a number
    d = df.dropna(subset=["f_away", "dwell_min", "P__t_recombination"])
    band = d[(d["f_away"] > d["f_away"].median() * 0.9) & (d["f_away"] < d["f_away"].median() * 1.1)]
    if len(band) > 4:
        r = band["dwell_min"].corr(band["P__t_recombination"], method="spearman")
        print(f"[jump]   at fixed exposure ({len(band)} sims, f_away~{band['f_away'].median():.2f}): "
              f"outcome vs jump length rho={r:+.2f}, spread "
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
    ap.add_argument("--ref-x", type=float, default=None, help="reference k_jump1,max slice")
    ap.add_argument("--ref-y", type=float, default=None, help="reference tau_open / k_jump2 slice")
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
            [(FG.grid_label(specs[n]["y"]), tables[n][0]) for n in specs], out, args.fmt))
        print(f"[jump] {len([m for m in made if m])} study figures")

    if len(specs) > 1:
        frames = []
        for name, spec in specs.items():
            ckey = "dwell_min" if spec["y"] == "r_jump2" else "tau_open"
            title = ("exposure grained by $k_\\mathrm{jump2}$" if spec["y"] == "r_jump2"
                     else "exposure timed by $\\tau_\\mathrm{open}$")
            frames.append((title, tables[name][0], ckey, ckey == "dwell_min"))
        print(f"\n[jump] cross-grid collapse -> {FG.fig_collapse(frames, out, args.fmt)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
