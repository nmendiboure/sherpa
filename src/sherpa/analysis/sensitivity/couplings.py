"""Encode the model's known structural couplings as derived features and check whether
they explain the calibration objective better than the raw rates -- evidence that the
constraint lives in parameter *combinations*: the occupancy and D-loop-stability ratios
and the effective minimum D-loop size floor max(ksize+mm_gap, dloop_min_size)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch
from sherpa.analysis.sensitivity.variance import combined_objective


def derive_couplings(df: pd.DataFrame, ksize: int = 8) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if {"r_bind", "r_unbind"} <= set(df.columns):
        out["occupancy_ratio"] = df["r_bind"] / (df["r_bind"] + df["r_unbind"])
    if {"r_dloop", "r_disrupt"} <= set(df.columns):
        out["dloop_stability_ratio"] = df["r_dloop"] / (df["r_dloop"] + df["r_disrupt"])
    if {"mm_gap", "dloop_min_size"} <= set(df.columns):
        out["eff_min_dloop"] = np.maximum(ksize + df["mm_gap"], df["dloop_min_size"])
    if {"r_ext", "dloop_min_size"} <= set(df.columns):
        out["ext_per_minsize"] = df["r_ext"] / np.maximum(df["dloop_min_size"], 1.0)
    return out


def main(batch_dir, *, output_dir=None, calib_dir=None, n_threads=-1):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import cross_val_score
    from SALib.analyze import delta as delta_analyze

    batch_dir = Path(batch_dir).expanduser().resolve()
    _sd, df_params, _f, donors, _nc, _ntp = io_batch.resolve_sim_dirs(batch_dir)
    calib = Path(calib_dir) if calib_dir else (batch_dir / "analysis" / "calibration")
    out = Path(output_dir) if output_dir else (batch_dir / "analysis" / "sensitivity")
    out.mkdir(parents=True, exist_ok=True)

    ignore = {"uid", "n_cells", "capture_every"}
    changing = [c for c in df_params.columns if c not in ignore and df_params[c].nunique(dropna=True) > 1]

    def cv_r2(M, y):
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features="log2",
                                   random_state=42, n_jobs=int(n_threads))
        return float(np.mean(cross_val_score(rf, M, y, cv=5, scoring="r2")))

    for donor in donors:
        if not (calib / f"dlc_calibration_{donor}_scores.tsv").is_file():
            print(f"[COUPL] skip {donor}: missing score tables")
            continue
        df = df_params.merge(combined_objective(calib, donor), on="uid", how="inner").reset_index(drop=True)
        comb = derive_couplings(df)
        feats = changing + list(comb.columns)
        Xall = pd.concat([df[changing], comb], axis=1)
        y = np.log1p(df["objective"].to_numpy(dtype=float))

        r2_raw = cv_r2(Xall[changing].to_numpy(float), y)
        r2_all = cv_r2(Xall[feats].to_numpy(float), y)
        r2_comb = cv_r2(comb.to_numpy(float), y) if comb.shape[1] else float("nan")
        print(f"[COUPL] {donor}: CV R^2  raw({len(changing)})={r2_raw:.3f}  "
              f"raw+couplings={r2_all:.3f}  couplings-only({comb.shape[1]})={r2_comb:.3f}", flush=True)

        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features="log2",
                                   random_state=42, n_jobs=int(n_threads)).fit(Xall[feats].to_numpy(float), y)
        pi = permutation_importance(rf, Xall[feats].to_numpy(float), y, n_repeats=5,
                                    random_state=42, n_jobs=int(n_threads))
        problem = {"num_vars": len(feats), "names": feats,
                   "bounds": [[float(Xall[c].min()), float(Xall[c].max())] for c in feats]}
        De = delta_analyze.analyze(problem, Xall[feats].to_numpy(float), y, print_to_console=False)

        res = pd.DataFrame({"feature": feats, "is_coupling": [c in comb.columns for c in feats],
                            "borgonovo_delta": De["delta"], "rf_perm_importance": pi.importances_mean})
        res["cv_r2_raw"] = r2_raw
        res["cv_r2_raw_plus_couplings"] = r2_all
        res["cv_r2_couplings_only"] = r2_comb
        res = res.sort_values("rf_perm_importance", ascending=False).reset_index(drop=True)
        res.to_csv(out / f"couplings_{donor}.tsv", sep="\t", index=False)
        print(res.head(8).to_string(index=False), flush=True)

    return out
