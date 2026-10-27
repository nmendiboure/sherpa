#!/usr/bin/env python
# Discrimination at the synaptic complex, before D-loop formation: gmm x Lmin (Fig. 5B, C).
#
#   python src/sherpa/classic/analysis/sweep/Lys2-LY__mm_gap__dloop_min_size/main.py -b <batch> [-o OUT]

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loader as L                                                      # noqa: E402
import figures as FG                                                    # noqa: E402
import summary as SM                                                    # noqa: E402

# the baseline used for the analysis (yaml/Lys2_LY.yaml), marked on the maps
REF = {"mm_gap_rad51": 2.0, "dloop_min_size": 15.0}
# the gmm slice the Lmin dose-response is read at
REF_GAP = 4.0


def main(argv=None):
    ap = argparse.ArgumentParser(description="synaptic-complex discrimination sweep figures")
    ap.add_argument("-b", "--batch", required=True, help="batch dir (HPC/factors/Lys2-LY__mm_gap__dloop_min_size)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/sweep)")
    ap.add_argument("--fmt", default="pdf", help="figure format")
    ap.add_argument("--ref-gap", type=float, default=REF_GAP, help=f"gmm slice of the tradeoff (default {REF_GAP:g})")
    ap.add_argument("--ref-mm-gap", type=float, default=REF["mm_gap_rad51"], help="baseline gmm marked on the maps")
    ap.add_argument("--ref-lmin", type=float, default=REF["dloop_min_size"], help="baseline Lmin marked on the maps")
    args = ap.parse_args(argv)

    df, meta = L.build_table(args.batch)
    out = Path(args.out) if args.out else Path(args.batch) / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    ref = {"mm_gap_rad51": args.ref_mm_gap, "dloop_min_size": args.ref_lmin}
    print(f"[mm] {len(df)} sims ({meta['missing']} missing), donor {meta['donor']}, grid {meta['changing']}")

    df.to_csv(out / "discrimination_table.tsv", sep="\t", index=False)
    p, t = SM.write(df, out, ref_gap=args.ref_gap, ref=ref)

    L_, fid, yld, _ = FG.slice_at(df, args.ref_gap)
    print(f"[mm] fidelity {fid[0]:.2f} -> {np.nanmax(fid):.2f} along Lmin at gmm={args.ref_gap:g}; "
          f"LYS2 yield peaks at {L_[int(np.nanargmax(yld))]:g} nt ({np.nanmax(yld):.2f}), ends {yld[-1]:.2f}")

    made = [FG.fig_map(df, out, args.fmt, ref=ref), FG.fig_tradeoff(df, out, args.fmt, ref_gap=args.ref_gap)]
    print(f"[mm] {len(made)} figures + {len(t)} quoted numbers ({p.name}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
