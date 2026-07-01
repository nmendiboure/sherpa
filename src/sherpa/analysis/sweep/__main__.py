"""CLI: `python -m sherpa.analysis.sweep`.

Two modes:
  --recipe NAME            run a named study (kon_koff1) -> its full figure set
  -x P -y Q [-m M ...]     generic: one heatmap per metric over the (P, Q) grid
                           (defaults to the curated headline metrics; --iso adds the
                           occupancy contours when both axes are rate parameters)

Design params vs metrics are auto-detected from the batch; -t>1 streams the metric table
in a process pool when it must be built (instant if the behaviour stage already cached it).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sherpa.analysis.sweep.data import SweepData
from sherpa.analysis.sweep import recipes as R
from sherpa.analysis.pipeline import metrics as M

RECIPES = {"kon_koff1": R.kon_koff1_report}


def _default_metrics(data: SweepData):
    flat = [m for fam in M.KEY_METRICS_FAMILIES.values() for m in fam]
    return [m for m in flat if m in data.df.columns]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sherpa.analysis.sweep",
                                 description="Focused parameter-sweep figures for a SHERPA batch.")
    ap.add_argument("-b", "--batch", required=True, help="batch dir (merged manifest or extracted)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis/sweep)")
    ap.add_argument("--recipe", choices=sorted(RECIPES), help="run a named study")
    ap.add_argument("-x", help="parameter on the x-axis (generic mode)")
    ap.add_argument("-y", help="parameter on the y-axis (generic mode)")
    ap.add_argument("-m", "--metric", action="append", default=[],
                    help="metric column to plot (repeatable; default: headline set)")
    ap.add_argument("--iso", action="store_true", help="overlay occupancy θ contours (on/off pairs)")
    ap.add_argument("--top-n-dlc", type=int, default=0,
                    help="overlay the N best DLC fits (calibrate) on the recipe heatmaps")
    ap.add_argument("--top-n-dle", type=int, default=0,
                    help="overlay the N best DLE fits (calibrate) on the recipe heatmaps")
    ap.add_argument("--donor", action="append", default=None, help="restrict donors (default: all)")
    ap.add_argument("-t", "--threads", type=int, default=8, help="worker processes if the table is built")
    ap.add_argument("--recompute", action="store_true", help="rebuild the metric table, ignore cache")
    ap.add_argument("--fmt", default="png", help="figure format (png for slides, pdf for print)")
    ap.add_argument("--list-metrics", action="store_true", help="print available params + metrics and exit")
    args = ap.parse_args(argv)

    data = SweepData.load(args.batch, donors=args.donor, n_threads=args.threads,
                          recompute=args.recompute)
    print(f"[sweep] {len(data.df)} sims · varying {data.changing} · "
          f"donors={data.donors} · scored={data.scored}")

    if args.list_metrics:
        print("\nvarying parameters:\n  " + ", ".join(data.changing))
        print(f"\nmetrics ({len(data.metrics())}):")
        for m in data.metrics():
            print("  " + m)
        return 0

    out = Path(args.out) if args.out else (data.batch_dir / "analysis" / "sweep")

    if args.recipe:
        RECIPES[args.recipe](data, out, fmt=args.fmt,
                             top_n_dlc=args.top_n_dlc, top_n_dle=args.top_n_dle)
        return 0

    if args.x and args.y:
        metrics = args.metric or _default_metrics(data)
        if not metrics:
            print("[sweep] no metrics to plot (none of the headline metrics are in this table; "
                  "pass -m or --list-metrics)", file=sys.stderr)
            return 2
        paths = R.heatmaps(data, args.x, args.y, metrics, out, iso=args.iso, fmt=args.fmt)
        print(f"[sweep] wrote {len(paths)} heatmaps -> {out}")
        return 0

    ap.error("give either --recipe, or -x and -y (see --list-metrics)")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
