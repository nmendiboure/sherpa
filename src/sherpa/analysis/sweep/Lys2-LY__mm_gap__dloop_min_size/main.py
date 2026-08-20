#!/usr/bin/env python
# Mismatch discrimination AT the synaptic complex (before D-loop formation), WT LY searching
# for LYS2 among genome-wide decoys. Grid: mm_gap_rad51 x dloop_min_size.

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader as L                                                      # noqa: E402
import figures as FG                                                    # noqa: E402
import summary as SM                                                    # noqa: E402


def _marg(df, p, m):
    g = df.dropna(subset=[m]).groupby(p)[m].mean()
    return g.index.values.astype(float), g.values


def main(argv=None):
    ap = argparse.ArgumentParser(description="synaptic-complex discrimination sweep figures")
    ap.add_argument("-b", "--batch", required=True, help="batch dir (HPC/Lys2-LY__mm_gap__dloop_min_size)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis)")
    ap.add_argument("--fmt", default="pdf", help="figure format (pdf for print, png for slides)")
    args = ap.parse_args(argv)

    df, meta = L.build_table(args.batch)
    out = Path(args.out) if args.out else Path(args.batch) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    print(f"[mm] {len(df)} sims ({meta['missing']} missing), donor {meta['donor']}, "
          f"grid {meta['changing']}")

    # the raw per-sim numbers behind every plot, so any figure can be checked against the table
    df.to_csv(out / "discrimination_table.tsv", sep="\t", index=False)
    _, t = SM.write(df, out)

    dl, fid = _marg(df, "dloop_min_size", "fidelity_dloop")
    _, yld = _marg(df, "dloop_min_size", "yield_dloop")
    peak = dl[int(np.nanargmax(yld))]
    print(f"[mm] fidelity {fid[0]:.2f} -> {fid[-1]:.2f} along dloop_min_size; "
          f"LYS2 yield peaks at {peak:g} bp ({np.nanmax(yld):.2f}) then falls to {yld[-1]:.2f}")

    made = [FG.fig_map(df, out, args.fmt), FG.fig_tradeoff(df, out, args.fmt)]
    print(f"[mm] wrote {len(made)} figures + table + {len(t)}-row summary -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
