#!/usr/bin/env python
# Homology-length comparison: three filaments (LY ~2.1 kb, L ~1.0 kb, L500 0.5 kb) searching the
# same ectopic donor LYS2, nothing else varying. No repeats, so every recombination is on LYS2 --
# this is a clean dose-response of homology length. Figures are on SEPARATE sheets:
#   dlc            -- the crosslinked-D-loop time course (the experimental readout)
#   summary        -- per-cell / per-D-loop bar summaries (persistence dropped)
#   size_spectrum  -- the full D-loop size distribution
#   kinetics       -- first-D-loop and recombination ECDFs (plateau = yield, slope = speed)
# Length colour code kept throughout: LY green, L crimson, L500 orange.
#
#   python src/sherpa/analysis/sweep/Lys2-L500-L-LY/main.py \
#       -b /path/to/HPC/factors/Lys2_L500_L_LY [-o OUTDIR] [--fmt pdf]

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader as L                                                      # noqa: E402
import figures as FG                                                    # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="homology-length comparison (LY / L / L500)")
    ap.add_argument("-b", "--batch", required=True, type=Path,
                    help="batch dir holding Lys2_LY / Lys2_L / Lys2_L500")
    ap.add_argument("-o", "--out", default=None,
                    help="output dir (default: <batch>/comparison_figures)")
    ap.add_argument("--donor", default="LYS2", help="donor locus (default: LYS2)")
    ap.add_argument("--crosslinker", type=int, default=500,
                    help="crosslink density for the DLC curve (default: 500)")
    ap.add_argument("--n-hours", type=float, default=8.0, help="simulated duration in h (default: 8)")
    ap.add_argument("--fmt", default="pdf", help="figure format (pdf for print, png for slides)")
    args = ap.parse_args(argv)

    batch = args.batch.expanduser().resolve()
    out = Path(args.out) if args.out else batch / "comparison_figures"
    out.mkdir(parents=True, exist_ok=True)

    data = L.build_all(batch, donor=args.donor, crosslinker=args.crosslinker, n_hours=args.n_hours)

    rows = []
    for label, _, d in data:
        med = f">{args.n_hours:.0f}h" if d["median_censored"] else f"{d['median_first_h']:.2f} h"
        print(f"[len] {label:>4} ({d['seq_len']:>4} bp): n/cell {d['n_per_cell']:5.2f}  "
              f"recomb {d['recomb_pct']:5.1f}%  1st-D-loop {med:>7}  size {d['size_bp']:3.0f} bp  "
              f"(D-loop ever {d['dloop_ever_frac']:.2f})")
        rows.append({"filament": label, "homology_bp": d["seq_len"], "n_cells": d["n_cells"],
                     "dloops_per_cell": round(d["n_per_cell"], 3),
                     "recomb_pct": round(d["recomb_pct"], 2),
                     "median_1st_dloop_h": round(d["median_first_h"], 3),
                     "median_censored": d["median_censored"],
                     "mean_size_bp": round(d["size_bp"], 1),
                     "dloop_ever_frac": round(d["dloop_ever_frac"], 3),
                     "recomb_frac": round(d["recomb_frac"], 3)})
    pd.DataFrame(rows).to_csv(out / "comparison_table.tsv", sep="\t", index=False)

    made = [FG.fig_dlc(data, out, args.fmt, n_hours=args.n_hours, donor=args.donor),
            FG.fig_summary(data, out, args.fmt, n_hours=args.n_hours, donor=args.donor),
            FG.fig_size_spectrum(data, out, args.fmt, donor=args.donor),
            FG.fig_kinetics(data, out, args.fmt, n_hours=args.n_hours, donor=args.donor)]
    print(f"[len] wrote {len(made)} figures + table -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
