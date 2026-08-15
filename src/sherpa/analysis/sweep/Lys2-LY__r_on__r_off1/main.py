#!/usr/bin/env python
#
#   python src/sherpa/analysis/sweep/Lys2-LY__r_on__r_off1/main.py -b <batch dir> [-o OUT]

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader as L                                                      # noqa: E402
import figures as FG                                                    # noqa: E402

# The rates the model is run at elsewhere (yaml/Lys2-LY.yaml). The ECDF ladders are slices
# through this point, snapped to the nearest simulated level.
REF = {"r_on": 1.2, "r_off1": 0.7}

X, Y = "r_on", "r_off1"


def _nearest(levels, value):
    lv = np.asarray(sorted(set(np.asarray(levels, float))), float)
    return float(lv[int(np.argmin(np.abs(lv - float(value))))])


def _ref(dfp, param, override=None):
    want = float(override) if override is not None else REF[param]
    got = _nearest(dfp[param], want)
    if not np.isclose(got, want):
        print(f"[kon]   {param}: reference {want:g} is not a simulated level, using {got:g}")
    return got


def add_derived(df, n_cells, min_events=200):
    df = df.copy()
    df["conv"] = np.where(df["P__t_1st_association"] > 0.02,
                          df["P__t_1st_dloop"] / df["P__t_1st_association"], np.nan)
    df["commit"] = np.where(df["P__t_1st_dloop"] > 0.02,
                            df["P__t_recombination"] / df["P__t_1st_dloop"], np.nan)
    # a ratio of two handfuls of D-loops is noise: the low-kon corner makes ~40 in 4000 cells
    n_dloops = (df["hom_per_cell"] + df["het_per_cell"]) * n_cells
    df.loc[n_dloops < min_events, "fidelity"] = np.nan
    return df


def _spread(df, by, metric, n=12):
    """p90-p10 of `metric` within bins of `by`: how much of it that one variable leaves
    unexplained. Small means the cloud collapses onto a curve."""
    d = df[[by, metric]].dropna()
    d = d[d[by] > 0]
    g = d.groupby(pd.qcut(np.log10(d[by]), n, duplicates="drop"), observed=True)[metric]
    return float((g.quantile(0.9) - g.quantile(0.1)).median())


def report(df, ref):
    d = df.assign(affinity=df[X] / df[Y])
    b = df.loc[df["P__t_recombination"].idxmax()]
    print(f"[kon]   best yield {b['P__t_recombination']:.2f} at {X}={b[X]:g}, {Y}={b[Y]:g} "
          f"({b['probes_per_h']:.0f} probes/h, fidelity {b['fidelity']:.2f}, "
          f"t1/2 {b['th__t_recombination'] / 60:.1f} h)")
    r = df[np.isclose(df[X], ref[X]) & np.isclose(df[Y], ref[Y])]
    if len(r):
        r = r.iloc[0]
        print(f"[kon]   reference slice: yield {r['P__t_recombination']:.2f}, "
              f"fidelity {r['fidelity']:.2f}, {r['probes_per_h']:.0f} probes/h, "
              f"t1/2 {r['th__t_recombination'] / 60:.1f} h")

    for m in ("P__t_recombination", "conv", "fidelity"):
        sp = {v: _spread(d, v, m) for v in ("probes_per_h", "affinity", X, Y)}
        best = min(sp, key=sp.get)
        print(f"[kon]   {m}: unexplained spread " +
              ",  ".join(f"{v} {sp[v]:.2f}" for v in sp) + f"  -> {best}")

    # a ceiling on the probe rate is what koff1 actually imposes; read it off the top row
    top = df[np.isclose(df[X], df[X].max())].groupby(Y)["probes_per_h"].median()
    print(f"[kon]   probe rate at {X}={df[X].max():g}: {top.iloc[0]:.0f}/h at "
          f"{Y}={top.index[0]:g} -> {top.iloc[-1]:.0f}/h at {Y}={top.index[-1]:g}")
    c = df["commit"].dropna()
    print(f"[kon]   commitment P(recomb | D-loop): median {c.median():.2f} "
          f"[{c.quantile(.25):.2f}, {c.quantile(.75):.2f}] -> flat across the grid")


def ecdf_rows(dfp, uid2tar, fil, donor, ref, n=8):
    """The two ECDF ladders: kon swept at the reference koff1, then koff1 at reference kon."""
    rows = []
    for swept, held in ((X, Y), (Y, X)):
        curves = {}
        for lv in L.levels(dfp[swept], n):
            tar = L.uid_at(dfp, uid2tar, {swept: lv, held: ref[held]})
            if tar:
                curves[float(lv)] = L.load_ecdf(tar, fil, donor)
        if curves:
            rows.append((swept, held, ref[held], curves))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="kon/koff1 sweep figures (microhomology sampling)")
    ap.add_argument("-b", "--batch", required=True, help="batch dir (parts are merged)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis)")
    ap.add_argument("--fmt", default="pdf", help="figure format")
    ap.add_argument("-t", "--threads", type=int, default=8)
    ap.add_argument("--recompute", action="store_true", help="rebuild the table, ignore the cache")
    ap.add_argument("--ref-kon", type=float, default=None)
    ap.add_argument("--ref-koff1", type=float, default=None)
    args = ap.parse_args(argv)

    out = Path(args.out) if args.out else Path(args.batch).expanduser().resolve() / "analysis"
    out.mkdir(parents=True, exist_ok=True)

    df, meta = L.build_table(args.batch, out / "sampling_table.tsv",
                             n_threads=args.threads, recompute=args.recompute)
    dfp, uid2tar, fil, donor, n_cells, dt_s = L.resolve_batch(args.batch)
    df = add_derived(df, n_cells)
    ref = {X: _ref(dfp, X, args.ref_kon), Y: _ref(dfp, Y, args.ref_koff1)}
    spec = {"x": X, "y": Y}

    held = {p: float(dfp[p].iloc[0]) for p in ("r_jump1_max", "r_jump2", "tau_open", "r_dloop")
            if p in dfp.columns}
    print(f"[kon] {len(df)} sims · {df[X].nunique()} x {df[Y].nunique()} grid · donor={donor} "
          f"· n_cells={n_cells} -> {out}")
    print(f"[kon]   held: " + ", ".join(f"{p}={v:g}" for p, v in held.items()))
    report(df, ref)

    made = [FG.fig_sampling(df, spec, out, args.fmt),
            FG.fig_outcomes(df, spec, out, args.fmt),
            FG.fig_load(df, spec, out, args.fmt),
            FG.fig_efficiency(df, spec, out, args.fmt),
            FG.fig_speed(df, spec, out, args.fmt),
            FG.fig_control(df, spec, out, args.fmt),
            FG.fig_tradeoff(df, spec, out, args.fmt)]

    rows = ecdf_rows(dfp, uid2tar, fil, donor, ref)
    if rows:
        made.append(FG.fig_first_passage(rows, spec, out, args.fmt, dt_s=dt_s))
    print(f"[kon] {len([m for m in made if m])} figures -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
