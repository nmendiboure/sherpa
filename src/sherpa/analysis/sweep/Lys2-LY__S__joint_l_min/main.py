#!/usr/bin/env python
# Mismatch discrimination AFTER D-loop formation (the koff2 / commitment step). The synaptic
# complex is left permissive, so every cell nucleates somewhere and the post-D-loop machinery
# has to re-establish fidelity. Grid: reject_stringency_S x joint_l_min.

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


def _marg(df, p, m):
    g = df.dropna(subset=[m]).groupby(p)[m].mean()
    return g.index.values.astype(float), g.values


def main(argv=None):
    ap = argparse.ArgumentParser(description="post-D-loop discrimination sweep figures")
    ap.add_argument("-b", "--batch", required=True, help="batch dir (HPC/Lys2-LY__S__joint_l_min)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis)")
    ap.add_argument("--fmt", default="pdf", help="figure format (pdf for print, png for slides)")
    ap.add_argument("--exp-dlc", default=None,
                    help="WT DLC tsv (time_hour/mean/sd) to overlay on the DLC curves, "
                         "e.g. test_data/dlc/DLC_WT_LYS2_only_2kb(LY)_AP.tsv")
    args = ap.parse_args(argv)

    df, meta = L.build_table(args.batch)
    out = Path(args.out) if args.out else Path(args.batch) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[Sj] {len(df)} sims ({meta['missing']} missing), donor {meta['donor']}, "
          f"grid {meta['changing']}")

    df.to_csv(out / "discrimination_table.tsv", sep="\t", index=False)
    _, t = SM.write(df, out)

    Sv, Sy = _marg(df, "reject_stringency_S", "yield_recomb")
    _, Sl = _marg(df, "reject_stringency_S", "leak_recomb")
    print(f"[Sj] divergence S: yield {Sy[0]:.2f} -> {Sy[-1]:.2f} (rises, no cost), "
          f"leak {Sl[0]:.2f} -> {Sl[-1]:.2f}")
    Lv, Ly = _marg(df, "joint_l_min", "yield_recomb")
    print(f"[Sj] size gate L: yield peaks at {Lv[int(np.nanargmax(Ly))]:g} bp "
          f"({np.nanmax(Ly):.2f}) then falls to {Ly[-1]:.2f} (costly)")

    curves, dt = L.dlc_by_level(args.batch, "joint_l_min", L.levels(df["joint_l_min"], 5))
    exp = pd.read_csv(args.exp_dlc, sep="\t") if args.exp_dlc else None
    made = [FG.fig_map(df, out, args.fmt), FG.fig_two_knobs(df, out, args.fmt),
            FG.fig_nascent_dlc(curves, dt, out, args.fmt, exp=exp)]
    print(f"[Sj] wrote {len(made)} figures + table + {len(t)}-row summary -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
