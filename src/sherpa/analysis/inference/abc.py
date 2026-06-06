"""ABC view of the sweep. The QMC design is a prior-predictive sample; we accept the
sims closest to the WT (combined DLC+DLE distance, rank-normalised so the two objectives
are comparable) and summarise the accepted ensemble as an approximate posterior over the
parameters -- which the data constrains (low marginal entropy = stiff) vs leaves free
(entropy ~ uniform = sloppy)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch


def _rank01(s: pd.Series) -> np.ndarray:
    """Rank-normalise to (0,1], robust to the raw score scale of each objective."""
    return s.rank(method="average").to_numpy(dtype=float) / max(1, len(s))


def main(batch_dir, *, output_dir=None, calib_dir=None, accept_frac=0.05, combine="sum"):
    batch_dir = Path(batch_dir).expanduser().resolve()
    _sd, df_params, _f, donors, _nc, _ntp = io_batch.resolve_sim_dirs(batch_dir)

    calib = Path(calib_dir) if calib_dir else (batch_dir / "analysis" / "calibration")
    out = Path(output_dir) if output_dir else (batch_dir / "analysis" / "inference")
    out.mkdir(parents=True, exist_ok=True)

    ignore = {"uid", "n_cells", "capture_every"}
    changing = [c for c in df_params.columns if c not in ignore and df_params[c].nunique(dropna=True) > 1]

    results = {}
    for donor in donors:
        dlc_p = calib / f"dlc_calibration_{donor}_scores.tsv"
        dle_p = calib / f"dle_calibration_{donor}_scores.tsv"
        if not dlc_p.is_file() or not dle_p.is_file():
            print(f"[ABC] skip {donor}: missing score tables (run `sherpa calibrate` first)")
            continue

        dlc = pd.read_csv(dlc_p, sep="\t", dtype={"uid": str})[["uid", "score_total"]].rename(columns={"score_total": "d_dlc"})
        dle = pd.read_csv(dle_p, sep="\t", dtype={"uid": str})[["uid", "score_total"]].rename(columns={"score_total": "d_dle"})
        m = dlc.merge(dle, on="uid", how="inner")
        m["d_dlc01"] = _rank01(m["d_dlc"])
        m["d_dle01"] = _rank01(m["d_dle"])
        m["dist"] = m[["d_dlc01", "d_dle01"]].max(axis=1) if combine == "max" else (m["d_dlc01"] + m["d_dle01"])

        df = df_params.merge(m, on="uid", how="inner")
        thr = float(df["dist"].quantile(accept_frac))
        df["accepted"] = df["dist"] <= thr
        acc = df[df["accepted"]].sort_values("dist").reset_index(drop=True)
        acc.to_csv(out / f"abc_accepted_{donor}.tsv", sep="\t", index=False)

        # Per-parameter approximate posterior + identifiability (marginal entropy on the grid)
        rows = []
        for p in changing:
            prior = sorted(pd.Series(df_params[p]).dropna().unique())
            post = acc[p].to_numpy(dtype=float)
            counts = acc[p].value_counts(normalize=True)
            H = float(-(counts * np.log(counts)).sum())
            Hmax = float(np.log(len(prior))) if len(prior) > 1 else 1.0
            rows.append({
                "param": p, "prior_levels": len(prior),
                "post_median": float(np.median(post)), "post_q10": float(np.quantile(post, 0.10)),
                "post_q90": float(np.quantile(post, 0.90)),
                "prior_min": float(min(prior)), "prior_max": float(max(prior)),
                "norm_entropy": (H / Hmax) if Hmax > 0 else np.nan,  # 0 = constrained, ~1 = free
            })
        summ = pd.DataFrame(rows).sort_values("norm_entropy").reset_index(drop=True)
        summ.to_csv(out / f"abc_posterior_{donor}.tsv", sep="\t", index=False)
        results[donor] = (acc, summ)
        print(f"[ABC] {donor}: accepted {len(acc)}/{len(df)} (frac={accept_frac}, combine={combine}) "
              f"-> abc_posterior_{donor}.tsv")

    return results
