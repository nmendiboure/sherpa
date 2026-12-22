#!/usr/bin/env python
"""Homology length: three filaments (LY 2.1 kb, L 1.0 kb, L500 0.5 kb) searching the same donor
LYS2, nothing else varying.

    python src/sherpa/analysis/sweep/Lys2_L-L500-LY/main.py -b RUNS_DIR [-o OUTPUT]
        [--exp-dlc LY=TSV L=TSV L500=TSV] [--sem]

RUNS_DIR holds the three runs, in the folders Lys2_LY/, Lys2_L/ and Lys2_L500/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader as L                                                      # noqa: E402
import figures as FG                                                    # noqa: E402
from sherpa.analysis.sweep import common as C                           # noqa: E402
from sherpa.analysis.io.experiment import read_exp_curve                # noqa: E402


def summary(data, n_hours):
    """One row per number a figure draws, per filament."""
    sm = C.Summary(*[lab for lab, _, _ in data])
    for label, _, d in data:
        add = lambda q, v, how: sm.add(f"{label}__{q}", v, how)    # noqa: E731
        add("homology_bp", d["seq_len"], "length of the filament sequence")
        add("n_cells", d["n_cells"], "simulated cells")
        add("dloops_per_cell", d["n_per_cell"], "D-loops on LYS2 per cell")
        add("dext_pct", d["dext_pct"], "cells extending a D-loop within the window, %")
        add("median_1st_dloop_h", f">{n_hours:g}" if d["median_censored"] else d["median_first_h"],
            "time at which half the cells have a LYS2 D-loop, hours")
        add("mean_dloop_size_bp", d["size_bp"], "mean D-loop size on LYS2")
        add("dloop_ever_frac", d["dloop_ever_frac"], "plateau of the first-D-loop ECDF")
        add("dext_frac", d["dext_frac"], "plateau of the D-loop extension ECDF")
        i = int(np.nanargmax(d["dlc"]))
        add("dlc_peak", float(d["dlc"][i]), "peak of the synthetic DLC")
        add("dlc_peak_time_h", float(np.linspace(0, n_hours, d["dlc"].size)[i]), "its time, hours")
    return sm


def _parse_args():
    ap = argparse.ArgumentParser(description="homology-length comparison (LY / L / L500)")
    ap.add_argument("-b", "--batch", required=True, type=Path, 
                    help="the folder that holds the runs Lys2_LY, Lys2_L and Lys2_L500")
    ap.add_argument("-o", "--output", help="folder of the figures (default: <batch>/sweep)")
    ap.add_argument("--donor", default="LYS2", help="donor locus (default: LYS2)")
    ap.add_argument("--crosslinker", type=int, default=500, help="crosslink density of the DLC curve")
    ap.add_argument("--n-hours", type=float, default=8.0, help="simulated duration in h (default: 8)")
    ap.add_argument("--exp-dlc", nargs="+", action="extend", default=[], metavar="LABEL=TSV",
                    help="in vivo DLC (time_hour/mean/sd) of each substrate")
    ap.add_argument("--sem", action="store_true", help="error bar = sd/sqrt(n) where the tsv has n > 1")
    ap.add_argument("--format", default="pdf", help="format of the figures (default: pdf)")
    return ap.parse_args()


def main():
    args = _parse_args()
    batch = args.batch.expanduser().resolve()
    out = Path(args.output or batch / "sweep")
    out.mkdir(parents=True, exist_ok=True)

    data = L.build_all(batch, donor=args.donor, crosslinker=args.crosslinker, n_hours=args.n_hours)
    exp = {}
    for item in args.exp_dlc:
        label, _, path = item.partition("=")
        exp[label] = read_exp_curve(path, sem=args.sem)

    for label, _, d in data:
        med = f">{args.n_hours:.0f}h" if d["median_censored"] else f"{d['median_first_h']:.2f} h"
        print(f"[len] {label:>4} ({d['seq_len']:>4} bp): n/cell {d['n_per_cell']:5.2f}  "
              f"D-loop ext. {d['dext_pct']:5.1f}%  1st-D-loop {med:>7}  size {d['size_bp']:3.0f} bp")
    p, t = summary(data, args.n_hours).write(out)

    made = [FG.fig_dlc(data, out, args.format, n_hours=args.n_hours, exp=exp),
            FG.fig_summary(data, out, args.format, n_hours=args.n_hours),
            FG.fig_size_spectrum(data, out, args.format),
            FG.fig_kinetics(data, out, args.format, n_hours=args.n_hours)]
    print(f"[len] {len(made)} figures + {len(t)} quoted numbers ({p.name}) -> {out}")


if __name__ == "__main__":
    main()
