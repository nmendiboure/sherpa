#!/usr/bin/env python
# Discrimination after D-loop formation, at commitment: S x L1/2, the synaptic complex left
# permissive (Fig. 5E, F, G).
#
#   python src/sherpa/classic/analysis/sweep/Lys2-LY__S__joint_l_min/main.py -b <batch> [-o OUT]
#       [--exp-dlc "test_data/dlc/DLC_WT_LYS2_only_2kb(LY)_AP.tsv"] [--sem]

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader as L                                                      # noqa: E402
import figures as FG                                                    # noqa: E402
import summary as SM                                                    # noqa: E402
from sherpa.classic.analysis.io.experiment import read_exp_curve                # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="post-D-loop discrimination sweep figures")
    ap.add_argument("-b", "--batch", required=True, help="batch dir (HPC/factors/Lys2-LY__S__joint_l_min)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/sweep)")
    ap.add_argument("--fmt", default="pdf", help="figure format")
    ap.add_argument("--exp-dlc", default=None, help="WT DLC tsv (time_hour/mean/sd) overlaid on the DLC curves")
    ap.add_argument("--sem", action="store_true", help="error bar = sd/sqrt(n) where the tsv has n > 1")
    ap.add_argument("--n-dlc", type=int, default=5, help="how many L1/2 levels the DLC panel draws")
    args = ap.parse_args(argv)

    df, meta = L.build_table(args.batch)
    out = Path(args.out) if args.out else Path(args.batch) / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[Sj] {len(df)} sims ({meta['missing']} missing), donor {meta['donor']}, grid {meta['changing']}")
    df.to_csv(out / "discrimination_table.tsv", sep="\t", index=False)

    curves, dt = L.dlc_by_level(args.batch, FG.Y, L.levels(df[FG.Y], args.n_dlc))
    exp = read_exp_curve(args.exp_dlc, sem=args.sem) if args.exp_dlc else None
    p, t = SM.write(df, out, dlc=(curves, dt), exp=exp)

    Sx, Sy = FG.marginal(df, FG.X, "yield_recomb")
    Lx, Ly = FG.marginal(df, FG.Y, "yield_recomb")
    print(f"[Sj] S: yield {Sy[0]:.2f} -> {Sy[-1]:.2f}; L1/2: yield peaks at {Lx[int(np.nanargmax(Ly))]:g} nt "
          f"({np.nanmax(Ly):.2f}) then falls to {Ly[-1]:.2f}")

    made = [FG.fig_map(df, out, args.fmt), FG.fig_two_knobs(df, out, args.fmt),
            FG.fig_nascent_dlc(curves, dt, out, args.fmt, exp=exp)]
    print(f"[Sj] {len(made)} figures + {len(t)} quoted numbers ({p.name}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
