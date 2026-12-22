#!/usr/bin/env python
"""Pairing against dissociation: the figures of a grid k_on x k_off1.

    python src/sherpa/analysis/sweep/Lys2_LY__k_on__k_off1/main.py -b BATCH_DIR [-o OUTPUT]
        [--pareto <batch>/calib-<name>/jointfit/pareto_LYS2.tsv --joint-best dlc dle --k-best 20]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader as L                                                      # noqa: E402
import figures as FG                                                    # noqa: E402
import summary as SM                                                    # noqa: E402
from sherpa.analysis.sweep import common as C                           # noqa: E402
from sherpa.analysis.sweep.archive import EVENTS, build_table, open_batch, read_npz  # noqa: E402
from sherpa.run.executor import default_workers                         # noqa: E402

# The rates the model is run at elsewhere (config/run/Lys2_LY.yaml). The ECDF ladders are slices
# through this point, snapped to the nearest simulated level.
REF = {"k_on": 1.2, "k_off1": 0.7}

X, Y = "k_on", "k_off1"


def _ref(dfp, param, override=None):
    want = float(override) if override is not None else REF[param]
    got = C.nearest(dfp[param].unique(), want)
    if not np.isclose(got, want):
        print(f"[kon]   {param}: reference {want:g} is not a simulated level, using {got:g}")
    return got


def add_derived(df, n_cells, min_events=200):
    df = df.copy()
    df["conv"] = np.where(df["P__t_1st_association"] > 0.02,
                          df["P__t_1st_dloop"] / df["P__t_1st_association"], np.nan)
    df["dext_given_dloop"] = np.where(df["P__t_1st_dloop"] > 0.02,
                                      df["P__t_1st_dext"] / df["P__t_1st_dloop"], np.nan)
    # Fate of one sample (one kon event: ksize nt annealed to a k-mer-identical site). n_koff1
    # and n_dloops are both counts of events over n_kon, so this is a per-sample budget and not
    # a per-cell one. A sample the filament neither releases via koff1 nor matures into a
    # D-loop is cleared when it changes bin (frags_on_move: drop) -- every bound fragment is
    # lost on relocation -- plus a small residue still bound when the run ends.
    df["released"] = df["release_frac"]
    df["matured"] = df["dloops_per_cell"] / df["probes_per_cell"]
    df["cleared"] = 1.0 - df["released"] - df["matured"]

    # a ratio of two handfuls of D-loops is noise: the low-kon corner makes ~40 in 4000 cells
    n_dloops = (df["ontarget_per_cell"] + df["offtarget_per_cell"]) * n_cells
    df.loc[n_dloops < min_events, "fidelity"] = np.nan
    df.loc[n_dloops < min_events, "matured"] = np.nan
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
    b = df.loc[df["P__t_1st_dext"].idxmax()]
    print(f"[kon]   best yield {b['P__t_1st_dext']:.2f} at {X}={b[X]:g}, {Y}={b[Y]:g} "
          f"({b['probes_per_h']:.0f} samples/h, fidelity {b['fidelity']:.2f}, "
          f"t1/2 {b['th__t_1st_dext'] / 60:.1f} h)")
    r = df[np.isclose(df[X], ref[X]) & np.isclose(df[Y], ref[Y])]
    if len(r):
        r = r.iloc[0]
        print(f"[kon]   reference slice: yield {r['P__t_1st_dext']:.2f}, "
              f"fidelity {r['fidelity']:.2f}, {r['probes_per_h']:.0f} samples/h, "
              f"t1/2 {r['th__t_1st_dext'] / 60:.1f} h")

    for m in ("P__t_1st_dext", "conv", "fidelity"):
        sp = {v: _spread(d, v, m) for v in ("probes_per_h", "affinity", X, Y)}
        best = min(sp, key=sp.get)
        print(f"[kon]   {m}: unexplained spread " +
              ",  ".join(f"{v} {sp[v]:.2f}" for v in sp) + f"  -> {best}")

    # a ceiling on the sampling rate is what koff1 actually imposes; read it off the top row
    top = df[np.isclose(df[X], df[X].max())].groupby(Y)["probes_per_h"].median()
    print(f"[kon]   sampling rate at {X}={df[X].max():g}: {top.iloc[0]:.0f}/h at "
          f"{Y}={top.index[0]:g} -> {top.iloc[-1]:.0f}/h at {Y}={top.index[-1]:g}")
    c = df["dext_given_dloop"].dropna()
    print(f"[kon]   P(D-loop extension | D-loop): median {c.median():.2f} "
          f"[{c.quantile(.25):.2f}, {c.quantile(.75):.2f}] -> flat across the grid")

    # where the two turnover channels cross over, i.e. the koff1 at which releasing overtakes
    # being wiped by a relocation
    g = df.dropna(subset=["released"]).groupby(Y)["released"].median()
    over = g[g >= 0.5]
    if len(over):
        print(f"[kon]   fate of a sample: koff1 release overtakes relocation clearing at "
              f"{Y}={float(over.index[0]):g} "
              f"({g.iloc[0]:.1%} -> {g.iloc[-1]:.1%} released across the {Y} range)")
    m = df["matured"].dropna()
    print(f"[kon]   D-loops per sample: median {m.median():.2e} "
          f"(1 in {1 / m.median():.0f}), {m.min():.2e} to {m.max():.2e} -- genome-wide")

    # the ratio above falls monotonically because its denominator grows; the product it hides
    # does not. The optimum is a RIDGE, not a value: report where it runs, never a single koff1
    # read off a median over kon, which is the median of a peak that moves.
    r = df.groupby(Y)[["probes_per_cell", "lys2_dloops_per_cell"]].median()
    lo, hi = r.iloc[0], r.iloc[-1]
    print(f"[kon]   across the {Y} range: samples/cell "
          f"x{hi['probes_per_cell'] / lo['probes_per_cell']:.2f}, D-loops on LYS2/cell "
          f"x{hi['lys2_dloops_per_cell'] / lo['lys2_dloops_per_cell']:.2f} "
          f"-> the per-sample ratio falls by dilution")
    pk = {}
    for lv in sorted(df[X].dropna().unique()):
        s = df[np.isclose(df[X], lv)].sort_values(Y)
        v = s.set_index(Y)["lys2_dloops_per_cell"].rolling(3, center=True, min_periods=1).median()
        if v.notna().any():
            pk[float(lv)] = float(v.idxmax())
    if pk:
        ks = sorted(pk)
        print(f"[kon]   D-loops on LYS2/cell peak in {Y} at every {X}, but the peak MOVES: "
              f"{Y}={pk[ks[0]]:g} at {X}={ks[0]:g} -> {Y}={pk[ks[-1]]:g} at {X}={ks[-1]:g} "
              f"-> an optimal ridge, not one optimal {Y}")


def report_best(best, observables, n_scored):
    """The k winners as a table: which rates they are, and how each observable scored there.
    Listed by d_joint but not ranked: the column shows how little separates the first from the
    last, which is the point -- they are one region of the grid, not an ordered podium."""
    cols = [f"d_{o}" for o in observables]
    d = best["d_joint"]
    print(f"[kon]   best {len(best)} of {n_scored} scored theta on {FG.C.obs_text(observables)}: "
          f"d_joint {d.min():.2f} to {d.max():.2f}")
    head = f"{'#':>4}  {X:>9} {Y:>9}  {'d_joint':>8}  " + " ".join(f"{c:>8}" for c in cols)
    print("[kon]   " + head + ("   in_each" if "in_each" in best.columns else ""))
    for i, (_, r) in enumerate(best.sort_values("d_joint").iterrows(), 1):
        line = (f"{i:>4}  {r[X]:>9.4g} {r[Y]:>9.4g}  {r['d_joint']:>8.2f}  "
                + " ".join(f"{r[c]:>8.2f}" for c in cols))
        if "in_each" in best.columns:
            line += f"   {'yes' if r['in_each'] else 'no':>7}"
        print("[kon]   " + line)
    span = {p: (float(best[p].min()), float(best[p].max())) for p in (X, Y)}
    print("[kon]   they span " + ",  ".join(f"{p} {lo:g}-{hi:g}" for p, (lo, hi) in span.items()))


def _first_passage_curves(sim, batch):
    ecdf = read_npz(sim, f"{batch.filament}_ecdf_aggr.npz")
    return {event: ecdf[f"{batch.donor}_{event}"] for event in EVENTS}


def ecdf_rows(batch, ref, n=8):
    """The two ECDF ladders: kon swept at the reference koff1, then koff1 at reference kon."""
    rows = []
    for swept, held in ((X, Y), (Y, X)):
        sims = {level: batch.sim_at({swept: level, held: ref[held]})
                for level in C.levels(batch.params[swept].unique(), n)}
        curves = {level: _first_passage_curves(sim, batch) for level, sim in sims.items() if sim}
        if curves:
            rows.append((swept, held, ref[held], curves))
    return rows


def _sampling_table(batch, path, args):
    """One row per simulation, kept in `path` for the next time."""
    if path.is_file() and not args.recompute:
        return pd.read_csv(path, sep="\t", dtype={"uid": str})
    table = build_table(batch, L.sampling_row, args.workers)
    table.to_csv(path, sep="\t", index=False)
    return table


def _parse_args():
    ap = argparse.ArgumentParser(description="figures of a grid k_on x k_off1")
    ap.add_argument("-b", "--batch", required=True, help="the grid, cut in jobs or not")
    ap.add_argument("-o", "--output", help="folder of the figures (default: <batch>/sweep)")
    ap.add_argument("--format", default="pdf", help="format of the figures (default: pdf)")
    ap.add_argument("-w", "--workers", type=int, default=default_workers(),
                    help="number of worker processes (default: one per physical core)")
    ap.add_argument("--recompute", action="store_true", help="rebuild the table, ignore the cache")
    ap.add_argument("--ref-kon", type=float, default=None)
    ap.add_argument("--ref-koff1", type=float, default=None)
    ap.add_argument("--pareto", default=None, metavar="TSV",
                    help="jointfit/pareto_<donor>.tsv of a calibration run on this grid; "
                         "adds the fit map and marks the k best-fitting rates on it")
    ap.add_argument("--joint-best", nargs="+", default=["dlc", "dle"], choices=L.OBSERVABLES,
                    metavar="OBS", help="observables whose chi^2 are summed to rank the fits: "
                                        f"{', '.join(L.OBSERVABLES)} (default: dlc dle)")
    ap.add_argument("--k-best", type=int, default=20,
                    help="how many best-fitting theta to mark (default: 20)")
    ap.add_argument("--trend", action="store_true",
                    help="draw the binned median and p10-p90 band on the throughput panels")
    args = ap.parse_args()
    if args.k_best < 1:
        ap.error("--k-best must be at least 1")
    return args


def main():
    args = _parse_args()
    sel = list(dict.fromkeys(args.joint_best))
    out = Path(args.output or Path(args.batch).expanduser().resolve() / "sweep")
    out.mkdir(parents=True, exist_ok=True)

    batch = open_batch(args.batch)
    dfp, n_cells = batch.params, batch.n_cells
    df = add_derived(_sampling_table(batch, out / "sampling_table.tsv", args), n_cells)
    ref = {X: _ref(dfp, X, args.ref_kon), Y: _ref(dfp, Y, args.ref_koff1)}

    held = {p: float(dfp[p].iloc[0]) for p in ("k_jump1_max", "k_jump2", "tau_open", "k_dloop")
            if p in dfp.columns}
    print(f"[kon] {len(df)} sims · {df[X].nunique()} x {df[Y].nunique()} grid · donor={batch.donor} "
          f"· n_cells={n_cells} -> {out}")
    print("[kon]   held: " + ", ".join(f"{p}={v:g}" for p, v in held.items()))
    report(df, ref)

    # resolved first: the turnover figure shades the koff1 band the experiments accept
    pareto = best = None
    if args.pareto:
        pareto = L.load_pareto(args.pareto, sel, dfp, (X, Y))
        k = min(args.k_best, len(pareto))
        if k < args.k_best:
            print(f"[kon]   only {k} theta scored, showing all of them")
        best = pareto.nsmallest(k, "d_joint")
        report_best(best, sel, len(pareto))
        best.sort_values("d_joint").to_csv(out / "jointfit_best.tsv", sep="\t", index=False)

    made = [FG.fig_sampling(df, X, Y, out, args.format),
            FG.fig_outcomes(df, X, Y, out, args.format),
            FG.fig_load(df, X, Y, out, args.format),
            FG.fig_efficiency(df, X, Y, out, args.format),
            FG.fig_speed(df, X, Y, out, args.format),
            FG.fig_control(df, X, Y, out, args.format, trend=args.trend),
            FG.fig_tradeoff(df, X, Y, out, args.format),
            FG.fig_turnover(df, X, Y, out, args.format, best=best,
                            fit_label=f"fits {FG.C.obs_text(sel)}")]

    if pareto is not None:
        made.append(FG.fig_jointfit(df, X, Y, pareto, best, sel, out, args.format))

    # every quantity the Results text quotes, recomputed from the same table the figures use
    npath, ntab = SM.write(df, X, Y, n_cells, out, ref=ref, best=best, observables=sel)
    print(f"[kon] {len(ntab)} quoted numbers -> {npath.name}")

    rows = ecdf_rows(batch, ref)
    if rows:
        made.append(FG.fig_first_passage(rows, out, args.format, dt_s=batch.dt_seconds))
    print(f"[kon] {len([m for m in made if m])} figures -> {out}")


if __name__ == "__main__":
    main()
