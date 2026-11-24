#!/usr/bin/env python
# Discrimination of a repeated donor family, swept one knob at a time. The variant is LYS2 broken by
# a Ty1LTR insertion at its 5' end (Ty1LTR-LY): the insertion drags in a genome-wide family of
# Ty/LTR repeats that share REAL, short homology tracts with the filament, so the correct ectopic
# donor (LYS2, chr2) competes with hundreds of true decoys. Three one-knob batches live side by side
# under the parent dir, each holding the other two at baseline:
#   dloop_min_size (L_min)      -- nucleation size gate      (acts before the D-loop)
#   joint_l_min    (L_1/2)      -- post-D-loop size gate     (acts at commitment)
#   reject_stringency_S (S)     -- divergence rejection      (acts at commitment)
# The question the figures answer: how badly do the repeats bias repair, and which knob discriminates
# them best -- at what cost in correct-donor yield, and at which step.
#
#   python src/sherpa/analysis/sweep/Lys2_Ty1LTR-LY/main.py \
#       -b /path/to/HPC/factors/Lys2_Ty1LTR-LY [-o OUTDIR] [--fmt pdf]
#       [--exp-dlc WT.tsv] [--exp-dle WT.tsv] [--sem]

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sherpa.analysis.io.experiment import read_exp_curve                # noqa: E402
from sherpa.analysis.pipeline import score as SC                        # noqa: E402
import loader as L                                                      # noqa: E402
import figures as FG                                                    # noqa: E402
import summary as SM                                                    # noqa: E402

# The WT the assays are read against: the LY construct (AP), DLC and DLE on LYS2, the reference
# the Ty1LTR-LY curves are compared to.
_DATA = Path(__file__).resolve().parents[5] / "test_data"
EXP_DLC = _DATA / "dlc" / "DLC_WT_LYS2_only_2kb(LY)_AP.tsv"
EXP_DLE = _DATA / "dle" / "DLE_WT_LYS2_only_2kb(LY)_AP.tsv"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Ty1LTR-LY repeat-discrimination sweep (paper figures)")
    ap.add_argument("-b", "--batch", required=True,
                    help="parent dir grouping the three one-knob batches (HPC/factors/Lys2_Ty1LTR-LY)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/sweep)")
    ap.add_argument("--fmt", default="pdf", help="figure format")
    # The reference operating point -- where the OTHER two knobs sit while one is swept. Sets the
    # dotted baseline line on the knobs figure and the point the D-loop spectrum / baseline star are
    # read from (the nearest swept grid value is used). Defaults to loader.BASELINE.
    ap.add_argument("--ref-dloop-min-size", type=float, default=None,
                    help=f"reference L_min in nt (default {L.BASELINE['dloop_min_size']:g})")
    ap.add_argument("--ref-joint-l-min", type=float, default=None,
                    help=f"reference L_1/2 in nt (default {L.BASELINE['joint_l_min']:g})")
    ap.add_argument("--ref-s", "--ref-S", dest="ref_s", type=float, default=None,
                    help=f"reference S per 1%% divergence (default {L.BASELINE['reject_stringency_S']:g})")
    # The baseline state (bias figure + tradeoff star) is the ONE sim whose full triplet sits closest
    # to the three references at once (nearest-neighbour over all batches). --baseline-from is a hard
    # override that restricts that pick to a single batch's sims.
    ap.add_argument("--baseline-from", choices=list(L.PARAM_ORDER), default=None,
                    help="restrict the baseline sim to this knob's batch (default: nearest across all)")
    ap.add_argument("--exp-dlc", default=str(EXP_DLC),
                    help="WT DLC tsv overlaid on the DLC panels and scored ('' for none)")
    ap.add_argument("--exp-dle", default=str(EXP_DLE),
                    help="WT DLE tsv overlaid on the DLE panels and scored ('' for none)")
    ap.add_argument("--sem", action="store_true", help="error bars and chi^2 on the SEM, not the SD")
    ap.add_argument("--n-levels", type=int, default=FG.N_LEVELS, help="curves drawn per knob")
    args = ap.parse_args(argv)

    ref = {k: v for k, v in (("dloop_min_size", args.ref_dloop_min_size),
                             ("joint_l_min", args.ref_joint_l_min),
                             ("reject_stringency_S", args.ref_s)) if v is not None}

    batches = L.build_all(args.batch)
    dl, base_row, base_trip, base_swept = L.baseline_state(args.batch, ref=ref,
                                                           source=args.baseline_from)
    out = Path(args.out) if args.out else Path(args.batch) / "sweep"
    out.mkdir(parents=True, exist_ok=True)

    knobs = ", ".join(f"{p} ({len(df)})" for p, (df, _) in batches.items())
    n_cells = next(iter(batches.values()))[1]["n_cells"]
    eff = {**L.BASELINE, **ref}
    print(f"[Ty1LTR] {len(batches)} knobs: {knobs}; {n_cells:,} cells")
    print(f"[Ty1LTR] reference L_min={eff['dloop_min_size']:g}, L_1/2={eff['joint_l_min']:g}, "
          f"S={eff['reject_stringency_S']:g}  ->  nearest sim L_min={base_trip['dloop_min_size']:g}, "
          f"L_1/2={base_trip['joint_l_min']:g}, S={base_trip['reject_stringency_S']:g} "
          f"({base_swept} batch)")
    print(f"[Ty1LTR] baseline bias: fidelity(D-loop) {base_row['fidelity_dloop']*100:4.1f}%  "
          f"fidelity(recomb) {base_row['fidelity_recomb']*100:4.1f}%  "
          f"leak(recomb) {base_row['leak_recomb']*100:4.1f}%")

    # the raw per-sim numbers behind every plot, one table, tagged by which knob the row swept
    tbl = pd.concat([df.assign(swept=p) for p, (df, _) in batches.items()], ignore_index=True)
    tbl.to_csv(out / "discrimination_table.tsv", sep="\t", index=False)

    # one line per knob: how far fidelity climbs, and what the correct-donor yield does meanwhile
    for p, (df, _) in batches.items():
        xf, fid = FG.marginal(df, p, "fidelity_recomb")
        _, yld = FG.marginal(df, p, "yield_recomb")
        pk = int(np.nanargmax(yld))
        print(f"[Ty1LTR] {p:20s} fidelity {fid[0]:.2f} -> {np.nanmax(fid):.2f}; "
              f"yield peaks {yld[pk]:.2f} at {xf[pk]:g}, ends {yld[-1]:.2f}")

    # the assays: DLC / DLE on LYS2 per level of each knob, and their chi^2 to the WT
    exp_dlc = read_exp_curve(args.exp_dlc, sem=args.sem) if args.exp_dlc else None
    exp_dle = read_exp_curve(args.exp_dle, sem=args.sem) if args.exp_dle else None
    curves = L.all_curves(args.batch)
    scores = L.fit_scores(curves, n_cells, exp_dlc=exp_dlc, exp_dle=exp_dle)
    acc = {k: SC.accept(e) for k, e in (("dlc", exp_dlc), ("dle", exp_dle)) if e is not None}
    pd.concat([d.rename(columns={p: "level"}).assign(swept=p) for p, d in scores.items()],
              ignore_index=True).to_csv(out / "fit_scores.tsv", sep="\t", index=False)
    for p, d in scores.items():
        for ch, a in acc.items():
            m = d[f"d_{ch}"].to_numpy(float)
            i = int(np.nanargmin(m))
            ok = d.loc[m <= a, p]
            span = f"{ok.min():g}-{ok.max():g}" if len(ok) else "none"
            print(f"[Ty1LTR] {p:20s} {ch.upper()} chi2 best {m[i]:.1f} at {d[p].iloc[i]:g}; "
                  f"accepted (<= {a:.2f}): {span}")

    spath, t = SM.write(batches, dl, base_row, base_trip, base_swept, out, fit=(scores, acc))

    made = [FG.fig_bias(dl, base_row, out, args.fmt),
            FG.fig_knobs(batches, out, args.fmt, ref=ref),
            FG.fig_tradeoff(batches, base_row, out, args.fmt),
            FG.fig_fit(scores, out, args.fmt, acc=acc, ref=ref)]
    made += [FG.fig_assays(p, by_level, dt, out, args.fmt, exp_dlc=exp_dlc, exp_dle=exp_dle,
                           n=args.n_levels) for p, (by_level, dt) in curves.items()]
    print(f"[Ty1LTR] {len(made)} figures + {len(t)} quoted numbers ({spath.name}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
