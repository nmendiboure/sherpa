#!/usr/bin/env python
#
# Canonical launch: -b the batch that holds the RECORDS, --pareto the calibrated batch's fit table.
#
#   PYTHONPATH=src python src/sherpa/analysis/sweep/Lys2-LY__k_dext__k_off2/main.py \
#     -b   .../factors/Lys2-LY__r_dext__r_off2 \
#     --pareto .../factors/Lys2-LY__r_dext__r_off2M/calib-<name>/jointfit/pareto_LYS2.tsv
#
# --joint-best dlc dle and -k 20 are the defaults (omit unless changing them). Output goes to
# <batch>/sweep; pass -o to redirect (e.g. next to the pareto). Alternatively -b the merged
# ...M batch alone: it resolves its own records (merge_report.json) and pareto (auto-detected).
#
# The commitment sweep: kdext (extension = recombination, terminal) vs koff2 (nascent D-loop
# reversal). Companion to the kon/koff1 sampling sweep. Figures on the SPEED of nascent -> extended
# (= commit), the TURNOVER (D-loops formed / reversed before one commits), and where discrimination
# comes from at this stage. With a jointfit pareto table (its own, or one passed in) it marks the
# theta that best fit the experiments (DLC/DLE by default) on every map -- no arbitrary reference.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader as L                                                      # noqa: E402
import figures as FG                                                   # noqa: E402
import summary as SM                                                   # noqa: E402

X, Y = "k_dext", "k_off2"


def report(df, best, observables):
    d = df.assign(ratio=FG.C.ratio(df[X], df[Y]))
    b = df.loc[df["p_rec"].idxmax()]
    print(f"[dext]   best yield {b['p_rec']:.2f} at {X}={b[X]:g}, {Y}={b[Y]:g} "
          f"(turnover med {b['turnover_med']:.0f}, dissoc med {b['dissoc_med']:.0f}, "
          f"t1/2 {b['th__t_recombination'] / 60:.1f} h)")
    for v in ("ratio", X, Y):
        print(f"[dext]   p_rec unexplained spread within bins of {v:7s}: "
              f"{FG.C.spread(d, v, 'p_rec'):.3f}")
    print(f"[dext]   fidelity {df['recomb_fidelity'].min():.4f}-{df['recomb_fidelity'].max():.4f}, "
          f"off-target extensions <= {df['p_offtarget'].max():.4f} everywhere -> these rates buy yield, not specificity")
    print(f"[dext]   turnover (mean n_kdloop) {df['turnover_mean'].min():.2f}-"
          f"{df['turnover_mean'].max():.2f}; dissociations (mean n_koff2) up to "
          f"{df['dissoc_mean'].max():.2f} before a commit")
    if best is not None and len(best):
        t = best.sort_values("d_joint").iloc[0]
        r = df[np.isclose(df[X], t[X]) & np.isclose(df[Y], t[Y])]
        extra = ""
        if len(r):
            r = r.iloc[0]
            extra = (f" -> yield {r['p_rec']:.2f}, turnover med {r['turnover_med']:.0f}, "
                     f"dissoc med {r['dissoc_med']:.0f}, t1/2 {r['th__t_recombination'] / 60:.1f} h")
        print(f"[dext]   best fit to {'+'.join(observables)}: {X}={t[X]:g}, {Y}={t[Y]:g} "
              f"(ratio {t[X] / t[Y]:.1f}){extra}")


def report_best(best, observables, n_scored):
    cols = [f"d_{o}" for o in observables]
    d = best["d_joint"]
    print(f"[dext]   best {len(best)} of {n_scored} scored theta on {FG.C.obs_text(observables)}: "
          f"d_joint {d.min():.2f} to {d.max():.2f}")
    head = f"{'#':>4}  {X:>9} {Y:>9}  {'d_joint':>8}  " + " ".join(f"{c:>8}" for c in cols)
    print("[dext]   " + head + ("   in_each" if "in_each" in best.columns else ""))
    for i, (_, r) in enumerate(best.sort_values("d_joint").iterrows(), 1):
        line = (f"{i:>4}  {r[X]:>9.4g} {r[Y]:>9.4g}  {r['d_joint']:>8.2f}  "
                + " ".join(f"{r[c]:>8.2f}" for c in cols))
        if "in_each" in best.columns:
            line += f"   {'yes' if r['in_each'] else 'no':>7}"
        print("[dext]   " + line)
    span = {p: (float(best[p].min()), float(best[p].max())) for p in (X, Y)}
    print("[dext]   they span " + ",  ".join(f"{p} {lo:g}-{hi:g}" for p, (lo, hi) in span.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description="kdext/koff2 sweep figures (D-loop commitment stage)")
    ap.add_argument("-b", "--batch", required=True,
                    help="batch dir with the records, or a merged/calibrated batch that points to "
                         "them (merge_report.json); its calib-*/jointfit pareto is auto-detected")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/sweep)")
    ap.add_argument("--fmt", default="pdf", help="figure format")
    ap.add_argument("-t", "--threads", type=int, default=8)
    ap.add_argument("--recompute", action="store_true", help="rebuild the table, ignore the cache")
    ap.add_argument("--pareto", default=None, metavar="TSV",
                    help="jointfit/pareto_<donor>.tsv; marks the k best-fitting rates on every map "
                         "(default: auto-detect the batch's own calib-*/jointfit)")
    ap.add_argument("--no-pareto", action="store_true", help="do not mark best-fit theta at all")
    ap.add_argument("--joint-best", nargs="+", default=["dlc", "dle"], choices=L.OBSERVABLES,
                    metavar="OBS", help="observables whose chi^2 are summed to rank the fits: "
                                        f"{', '.join(L.OBSERVABLES)} (default: dlc dle)")
    ap.add_argument("-k", "--k-best", type=int, default=20,
                    help="how many best-fitting theta to mark (default: 20)")
    ap.add_argument("--trend", action="store_true",
                    help="draw the binned median and p10-p90 band on the ratio panels")
    args = ap.parse_args(argv)

    sel = list(dict.fromkeys(args.joint_best))
    if args.k_best < 1:
        ap.error("-k/--k-best must be at least 1")

    out = Path(args.out) if args.out else Path(args.batch).expanduser().resolve() / "sweep"
    out.mkdir(parents=True, exist_ok=True)

    df, meta = L.build_table(args.batch, out / "commitment_table.tsv",
                             n_threads=args.threads, recompute=args.recompute)
    dfp, _uid2dir, _fil, donor, n_cells, _dt_s = L.resolve_batch(args.batch)

    # the maps, the bins and the ratio are all log: a 0 level (the "no reversal" baseline row
    # of the grid) cannot sit on them, so it is reported on its own line and kept off the figures
    df, base = FG.C.positive(df, X, Y)

    # the fit map + best-fit marks, if a pareto is available (auto-detected unless suppressed)
    pareto = best = None
    pareto_path = None if args.no_pareto else (args.pareto or L.find_pareto(args.batch, donor))
    if pareto_path:
        try:
            pareto = L.load_pareto(pareto_path, sel, dfp, (X, Y))
        except (FileNotFoundError, ValueError, KeyError, pd.errors.ParserError) as e:
            ap.error(f"--pareto: {e}")
        pareto, _ = FG.C.positive(pareto, X, Y)
        if not len(pareto):
            ap.error("--pareto: no scored theta left once the 0 levels are dropped")
        k = min(args.k_best, len(pareto))
        if k < args.k_best:
            print(f"[dext]   only {k} theta scored, showing all of them")
        best = pareto.nsmallest(k, "d_joint")
        best.sort_values("d_joint").to_csv(out / "jointfit_best.tsv", sep="\t", index=False)

    held = {p: float(dfp[p].iloc[0]) for p in ("k_on", "k_off1", "k_dloop", "joint_l_min",
                                               "reject_stringency_S", "dloop_min_size")
            if p in dfp.columns}
    print(f"[dext] {len(df)} sims · {df[X].nunique()} x {df[Y].nunique()} grid · donor={donor} "
          f"· n_cells={n_cells}"
          + (f" · pareto {Path(pareto_path).name}" if pareto_path else " · no pareto") + f" -> {out}")
    print("[dext]   held: " + ", ".join(f"{p}={v:g}" for p, v in held.items()))
    if len(base):
        print(f"[dext]   off the log maps: {len(base)} sims at {Y}=0 (no reversal baseline), "
              f"yield {base['p_rec'].min():.2f}-{base['p_rec'].max():.2f}")
    report(df, best, sel)
    if best is not None:
        report_best(best, sel, len(pareto))

    made = [FG.fig_overview(df, X, Y, out, args.fmt, best=best),
            FG.fig_control(df, X, Y, out, args.fmt, trend=args.trend),
            FG.fig_turnover(df, X, Y, out, args.fmt, best=best),
            FG.fig_speed(df, X, Y, out, args.fmt, best=best),
            FG.fig_ontarget_offtarget(df, X, Y, out, args.fmt, best=best)]
    if pareto is not None:
        made.append(FG.fig_jointfit(df, X, Y, pareto, best, sel, out, args.fmt))

    npath, ntab = SM.write(df, X, Y, n_cells, out, best=best, observables=sel)
    print(f"[dext] {len(ntab)} quoted numbers -> {npath.name}")
    print(f"[dext] {len([m for m in made if m])} figures -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
