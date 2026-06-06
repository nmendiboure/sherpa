"""Pareto front on the (DLC, DLE) calibration distances: the non-dominated sims that
best trade off both objectives (lower score_total = better). Reads the per-donor score
tables from calibrate, merges on uid, writes pareto_scores + pareto_front per donor."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch


def pareto_mask_minimize(df: pd.DataFrame, c1: str, c2: str) -> np.ndarray:
    """Boolean mask of non-dominated rows minimizing both c1 and c2 (2D staircase)."""
    a = df[c1].to_numpy(dtype=float)
    b = df[c2].to_numpy(dtype=float)
    mask = np.zeros(len(df), dtype=bool)
    min_b = np.inf
    for i in np.lexsort((b, a)):           # sort by c1 asc, then c2 asc
        if b[i] < min_b - 1e-12:
            mask[i] = True
            min_b = b[i]
    return mask


def main(batch_dir, *, output_dir=None, calib_dir=None,
         require_pass_both=False, min_pass_dlc=0, min_pass_dle=0):
    batch_dir = Path(batch_dir).expanduser().resolve()
    _sim_dirs, df_params, _fil, donors, _nc, _ntp = io_batch.resolve_sim_dirs(batch_dir)

    calib = Path(calib_dir) if calib_dir else (batch_dir / "analysis" / "calibration")
    out = Path(output_dir) if output_dir else (batch_dir / "analysis" / "inference")
    out.mkdir(parents=True, exist_ok=True)

    fronts = {}
    for donor in donors:
        dlc_p = calib / f"dlc_calibration_{donor}_scores.tsv"
        dle_p = calib / f"dle_calibration_{donor}_scores.tsv"
        if not dlc_p.is_file() or not dle_p.is_file():
            print(f"[PARETO] skip {donor}: missing score tables (run `sherpa calibrate` first)")
            continue

        dlc = pd.read_csv(dlc_p, sep="\t", dtype={"uid": str})
        dle = pd.read_csv(dle_p, sep="\t", dtype={"uid": str})
        m = dlc.merge(dle, on="uid", how="inner", suffixes=("_dlc", "_dle"))

        req = ["n_pass_dlc", "score_total_dlc", "n_pass_dle", "score_total_dle"]
        miss = [c for c in req if c not in m.columns]
        if miss:
            print(f"[PARETO] skip {donor}: missing columns {miss}")
            continue

        df = df_params.merge(m[["uid"] + req], on="uid", how="inner")
        df[["n_pass_dlc", "n_pass_dle"]] = df[["n_pass_dlc", "n_pass_dle"]].astype(int)
        df[["score_total_dlc", "score_total_dle"]] = df[["score_total_dlc", "score_total_dle"]].astype(float)

        if require_pass_both:
            df = df[(df["n_pass_dlc"] >= min_pass_dlc) & (df["n_pass_dle"] >= min_pass_dle)].copy()
        if df.empty:
            print(f"[PARETO] {donor}: no rows after pass filter")
            continue

        df["is_pareto"] = pareto_mask_minimize(df, "score_total_dlc", "score_total_dle")
        df.to_csv(out / f"pareto_scores_{donor}.tsv", sep="\t", index=False)
        front = df[df["is_pareto"]].sort_values("score_total_dlc").reset_index(drop=True)
        front.to_csv(out / f"pareto_front_{donor}.tsv", sep="\t", index=False)
        fronts[donor] = front
        print(f"[PARETO] {donor}: {len(front)}/{len(df)} non-dominated -> pareto_front_{donor}.tsv")

    return fronts
