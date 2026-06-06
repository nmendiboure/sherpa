"""Quantitative sensitivity of the combined DLC+DLE calibration distance to the kinetic
parameters. Train a CV-validated RF emulator, then:
  - variance-based Sobol S1 / ST via a Saltelli sample pushed through the emulator
    (inputs sampled uniformly over each parameter's discrete grid, matching the QMC design);
    ST - S1 (and the S2 pairs) is the interaction / fANOVA read,
  - given-data Borgonovo delta (moment-independent, robust),
  - RF permutation importance.
On the independent QMC design Sobol is well-defined; input *dependence* is characterised
separately by the identifiability PCA (see identifiability/sloppy.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch


def _rank01(s: pd.Series) -> np.ndarray:
    return s.rank(method="average").to_numpy(dtype=float) / max(1, len(s))


def combined_objective(calib_dir: Path, donor: str) -> pd.DataFrame:
    """uid -> combined distance (rank-normalised sum of DLC and DLE score_total)."""
    dlc = pd.read_csv(calib_dir / f"dlc_calibration_{donor}_scores.tsv", sep="\t", dtype={"uid": str})
    dle = pd.read_csv(calib_dir / f"dle_calibration_{donor}_scores.tsv", sep="\t", dtype={"uid": str})[["uid", "score_total"]]
    m = dlc[["uid", "score_total"]].merge(dle, on="uid", suffixes=("_dlc", "_dle"))
    m["objective"] = _rank01(m["score_total_dlc"]) + _rank01(m["score_total_dle"])
    return m[["uid", "objective"]]


def main(batch_dir, *, output_dir=None, calib_dir=None, n_sobol=4096, n_threads=-1,
         plot=True, plot_format="png"):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import cross_val_score
    from SALib.sample import sobol as sobol_sample
    from SALib.analyze import sobol as sobol_analyze
    from SALib.analyze import delta as delta_analyze

    batch_dir = Path(batch_dir).expanduser().resolve()
    _sd, df_params, _f, donors, _nc, _ntp = io_batch.resolve_sim_dirs(batch_dir)
    calib = Path(calib_dir) if calib_dir else (batch_dir / "analysis" / "calibration")
    out = Path(output_dir) if output_dir else (batch_dir / "analysis" / "sensitivity")
    out.mkdir(parents=True, exist_ok=True)

    ignore = {"uid", "n_cells", "capture_every"}
    changing = [c for c in df_params.columns if c not in ignore and df_params[c].nunique(dropna=True) > 1]
    grids = {c: np.array(sorted(pd.Series(df_params[c]).dropna().unique()), dtype=float) for c in changing}
    d = len(changing)

    for donor in donors:
        if not (calib / f"dlc_calibration_{donor}_scores.tsv").is_file():
            print(f"[SENS] skip {donor}: missing score tables (run `sherpa calibrate` first)")
            continue
        df = df_params.merge(combined_objective(calib, donor), on="uid", how="inner")
        X = df[changing].to_numpy(dtype=float)
        y = np.log1p(df["objective"].to_numpy(dtype=float))

        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                   max_features="log2", random_state=42, n_jobs=int(n_threads))
        r2 = float(np.mean(cross_val_score(rf, X, y, cv=5, scoring="r2")))
        rf.fit(X, y)
        print(f"[SENS] {donor}: emulator CV R^2 = {r2:.3f} on {len(df)} sims", flush=True)
        if r2 < 0.5:
            print(f"[SENS] {donor}: WARNING CV R^2 < 0.5 -- the Sobol/Borgonovo indices below "
                  f"reflect a poor emulator and should not be trusted.", flush=True)

        # --- Sobol via emulator: Saltelli on [0,1]^d, snap to each param's grid levels ---
        problem = {"num_vars": d, "names": changing, "bounds": [[0.0, 1.0]] * d}
        U = sobol_sample.sample(problem, int(n_sobol), calc_second_order=True)
        Xs = np.empty_like(U)
        for j, c in enumerate(changing):
            g = grids[c]
            Xs[:, j] = g[np.clip((U[:, j] * len(g)).astype(int), 0, len(g) - 1)]
        Si = sobol_analyze.analyze(problem, rf.predict(Xs), calc_second_order=True, print_to_console=False)

        # --- given-data Borgonovo delta + RF permutation importance ---
        problem_raw = {"num_vars": d, "names": changing,
                       "bounds": [[float(grids[c].min()), float(grids[c].max())] for c in changing]}
        De = delta_analyze.analyze(problem_raw, X, y, print_to_console=False)
        pi = permutation_importance(rf, X, y, n_repeats=5, random_state=42, n_jobs=int(n_threads))

        res = pd.DataFrame({
            "param": changing, "S1": Si["S1"], "ST": Si["ST"],
            "interaction_ST_minus_S1": np.asarray(Si["ST"]) - np.asarray(Si["S1"]),
            "borgonovo_delta": De["delta"], "rf_perm_importance": pi.importances_mean,
            "emulator_cv_r2": r2,
        }).sort_values("ST", ascending=False).reset_index(drop=True)
        res.to_csv(out / f"sensitivity_{donor}.tsv", sep="\t", index=False)
        print(res.to_string(index=False), flush=True)

        # top 2-way interactions
        S2 = np.asarray(Si["S2"])
        pairs = [{"param_a": changing[i], "param_b": changing[j], "S2": float(S2[i, j])}
                 for i in range(d) for j in range(i + 1, d) if np.isfinite(S2[i, j])]
        inter = pd.DataFrame(sorted(pairs, key=lambda r: abs(r["S2"]), reverse=True))
        inter["emulator_cv_r2"] = r2
        inter.to_csv(out / f"sensitivity_interactions_{donor}.tsv", sep="\t", index=False)

        if plot:
            import matplotlib.pyplot as plt
            import sherpa.utils as utils
            plt.rcParams.update(utils.MPL_CARLITO_FONT)
            r = res.sort_values("ST")
            fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
            yy = np.arange(len(r))
            ax.hlines(yy, 0, r["ST"], color="#bbb", lw=1)
            ax.scatter(r["ST"], yy, s=45, color="#1f77b4", label="Sobol ST (total)")
            ax.scatter(r["S1"], yy, s=30, color="#2ca02c", label="Sobol S1 (main)")
            ax.scatter(r["borgonovo_delta"], yy, s=30, marker="s", color="#d62728", label="Borgonovo δ")
            ax.set_yticks(yy)
            ax.set_yticklabels(r["param"])
            ax.set_xlabel("sensitivity index")
            ax.set_title(f"Sensitivity of the DLC+DLE fit ({donor})  [emulator CV R²={r2:.2f}]")
            ax.legend(fontsize=8)
            ax.grid(axis="x", alpha=0.3)
            (batch_dir / "analysis" / "figures").mkdir(parents=True, exist_ok=True)
            fig.savefig(batch_dir / "analysis" / "figures" / f"sensitivity_{donor}.{plot_format}", dpi=180)
            plt.close(fig)

    return out
