"""CLI: `python -m sherpa.analysis.sweep -b <batch> --recipe <name>`.

Runs one named sweep study (see recipes.RECIPES; --list-recipes to list them). When only
one recipe is registered it is the default, so today `-b <batch>` alone is enough.

Design params vs metrics are auto-detected from the batch; -t>1 streams the metric table
in a process pool when it must be built (instant if the behaviour stage already cached it).
Pass --top-n-dlc/--top-n-dle to overlay the best-fitting sims (needs a calibrate run).
"""
from __future__ import annotations

from pathlib import Path

import argparse

from sherpa.analysis.sweep.data import SweepData
from sherpa.analysis.sweep.recipes import RECIPES


def _resolve_recipe(name):
    """Chosen recipe name, defaulting to the sole recipe when only one is registered."""
    if name:
        return name
    if len(RECIPES) == 1:
        return next(iter(RECIPES))
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sherpa.analysis.sweep",
                                 description="Parameter-sweep figures for a SHERPA batch.")
    ap.add_argument("-b", "--batch", required=True, help="batch dir (merged manifest or extracted)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis/sweep)")
    ap.add_argument("--recipe", choices=sorted(RECIPES),
                    help="named study to run (default: the only one if a single recipe is registered)")
    ap.add_argument("--top-n-dlc", type=int, default=0,
                    help="overlay the N best DLC fits (calibrate) on the heatmaps")
    ap.add_argument("--top-n-dle", type=int, default=0,
                    help="overlay the N best DLE fits (calibrate) on the heatmaps")
    ap.add_argument("--donor", action="append", default=None, help="restrict donors (default: all)")
    ap.add_argument("-t", "--threads", type=int, default=8, help="worker processes if the table is built")
    ap.add_argument("--recompute", action="store_true", help="rebuild the metric table, ignore cache")
    ap.add_argument("--fmt", default="png", help="figure format (png for slides, pdf for print)")
    ap.add_argument("--list-recipes", action="store_true", help="print the registered recipes and exit")
    ap.add_argument("--list-metrics", action="store_true", help="print available params + metrics and exit")
    args = ap.parse_args(argv)

    if args.list_recipes:
        print("recipes:\n  " + "\n  ".join(sorted(RECIPES)))
        return 0

    recipe = _resolve_recipe(args.recipe)
    if recipe is None:
        ap.error(f"--recipe is required (choose one of: {', '.join(sorted(RECIPES))})")

    data = SweepData.load(args.batch, donors=args.donor, n_threads=args.threads,
                          recompute=args.recompute)
    print(f"[sweep] {len(data.df)} sims · varying {data.changing} · "
          f"donors={data.donors} · scored={data.scored} · recipe={recipe}")

    if args.list_metrics:
        print("\nvarying parameters:\n  " + ", ".join(data.changing))
        print(f"\nmetrics ({len(data.metrics())}):")
        for m in data.metrics():
            print("  " + m)
        return 0

    out = Path(args.out) if args.out else (data.batch_dir / "analysis" / "sweep")
    RECIPES[recipe](data, out, fmt=args.fmt,
                    top_n_dlc=args.top_n_dlc, top_n_dle=args.top_n_dle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
