"""Active learning. Train the dual-head RF surrogate on the combined (DLC+DLE)
calibration table and propose the next batch of parameter sets (feasibility-gated, LCB
acquisition on the predicted distance, biased toward the non-dominated region). Reports
the regressor's out-of-fold CV R^2 -- trust the suggestions only as far as that goes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch
from sherpa.analysis.sensitivity import surrogate as sg
from sherpa.analysis import objective as obj


def _cv_r2(X: np.ndarray, y: np.ndarray, n_jobs: int = -1) -> float:
    """Out-of-fold R^2 of the SAME RF the surrogate fits (sg.RFConfig defaults), with
    SHUFFLED folds. Makes the reported trust number honest: it describes the model that
    actually generates the suggestions (not a different 200-tree forest), and shuffling
    guards against degenerate folds if the rows arrive in a target-correlated order."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import KFold, cross_val_score
    cfg = sg.RFConfig()
    rf = RandomForestRegressor(n_estimators=cfg.n_estimators, min_samples_leaf=cfg.min_samples_leaf,
                               max_features=cfg.max_features_reg, random_state=cfg.random_state,
                               n_jobs=n_jobs)
    kf = KFold(n_splits=5, shuffle=True, random_state=cfg.random_state)
    return float(np.mean(cross_val_score(rf, X, y, cv=kf, scoring="r2")))


def main(batch_dir, *, output_dir=None, calib_dir=None, n_keep=50,
         n_candidates=200_000, n_threads=-1):
    batch_dir = Path(batch_dir).expanduser().resolve()
    _sd, df_params, _f, donors, _nc, _ntp = io_batch.resolve_sim_dirs(batch_dir)

    calib = Path(calib_dir) if calib_dir else (batch_dir / "analysis" / "calibration")
    out = Path(output_dir) if output_dir else (batch_dir / "analysis" / "inference")
    out.mkdir(parents=True, exist_ok=True)

    grid = io_batch.param_grids(df_params)
    changing = list(grid)

    for donor in donors:
        dlc_p = calib / f"dlc_calibration_{donor}_scores.tsv"
        dle_p = calib / f"dle_calibration_{donor}_scores.tsv"
        if not dlc_p.is_file() or not dle_p.is_file():
            print(f"[ACTIVE] skip {donor}: missing score tables (run `sherpa calibrate` first)")
            continue

        dlc = pd.read_csv(dlc_p, sep="\t", dtype={"uid": str})
        dle = pd.read_csv(dle_p, sep="\t", dtype={"uid": str})[["uid", "score_total", "n_pass"]]
        m = dlc.merge(dle, on="uid", how="inner", suffixes=("_dlc", "_dle"))
        # combined objective (lower=better, rank-normalised) + feasibility = pass both
        m["score_total"] = obj.combine(m["score_total_dlc"], m["score_total_dle"])
        m["n_pass"] = m["n_pass_dlc"] + m["n_pass_dle"]   # combined feasibility signal
        df_fit = df_params.merge(m[["uid", "score_total", "n_pass"]], on="uid", how="inner")

        X = df_fit[changing].to_numpy(dtype=float)
        r2 = _cv_r2(X, np.log1p(df_fit["score_total"].to_numpy(dtype=float)), n_jobs=int(n_threads))
        print(f"[ACTIVE] {donor}: surrogate 5-fold CV R^2 (log combined distance) = {r2:.3f} "
              f"on {len(df_fit)} sims", flush=True)
        if r2 < 0.5:
            print(f"[ACTIVE] {donor}: WARNING CV R^2 < 0.5 -- treat the suggestions as "
                  f"exploration only (the surrogate barely predicts the distance).", flush=True)

        cthr = max(1, int(df_fit["n_pass"].median()))   # ~median split -> bimodal feasibility gate
        sugg = sg.surrogate_suggest(
            df_fit=df_fit, param_cols=changing, allowed_values=grid,
            target_col="score_total", class_target="n_pass", class_threshold=cthr,
            n_keep=int(n_keep), n_candidates=int(n_candidates), rf_n_jobs=int(n_threads),
        )
        sugg["surrogate_cv_r2"] = float(r2)
        p = out / f"next_batch_{donor}.tsv"
        sugg.to_csv(p, sep="\t", index=False)
        print(f"[ACTIVE] {donor}: wrote {p.name} ({len(sugg)} suggested param sets)", flush=True)

    return out
