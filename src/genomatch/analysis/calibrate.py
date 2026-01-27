from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import genomatch.analysis.dlc as calib_dlc
import genomatch.analysis.dle as calib_dle
import genomatch.analysis.loader as loader


def pareto_mask_minimize(df: pd.DataFrame, x: str, y: str) -> pd.Series:
    """
    Pareto-optimal mask for 2 objectives to minimize.
    A point is dominated if another point is <= on both axes and < on at least one.
    """
    X = df[[x, y]].to_numpy(dtype=float)
    keep = np.ones(len(df), dtype=bool)

    for i in range(len(df)):
        if not keep[i]:
            continue
        dominated = np.all(X <= X[i], axis=1) & np.any(X < X[i], axis=1)
        if np.any(dominated):
            keep[i] = False

    return pd.Series(keep, index=df.index)



def main(
    batch_dir: str,
    exp_dlc_df: pd.DataFrame,
    exp_dle_df: pd.DataFrame,
    *,
    output_dir: Optional[str]           = None,
    n_threads: int                      = 4,
    crosslinkers: Optional[List[int]]   = None,
    figure_format: str                  = "png",

    # DLC knobs
    do_calib_dlc: bool                  = True,
    calib_dlc_smoothing_k: int          = 200,
    calib_dlc_fit_method: str           = "pchip",
    calib_dlc_time_sd: float            = 0.07,
    calib_dlc_sd_floor: float           = 1e-3,
    calib_dlc_n_evals: int              = 20_000,
    # DLE knobs
    do_calib_dle: bool                  = True,
    calib_dle_sd_floor: float           = 1e-3,

    # Pareto front option
    do_pareto: bool = True,
    pareto_require_pass_both: bool = False,
    pareto_min_pass_dlc: int = 3,
    pareto_min_pass_dle: int = 2,

    # Surrogate knobs
    surrogate_n_candidates: int         = 200_000,
    surrogate_n_keep: int               = 100,
    surrogate_class_threshold_dlc: int  = 4,
    surrogate_class_threshold_dle: int  = 2,
    surrogate_prob_min_dlc: float       = 0.75,
    surrogate_prob_min_dle: float       = 0.75,
    diversity_min_dist_dlc: float       = 0.15,
    diversity_min_dist_dle: float       = 0.15,
    exploit_ratio: float                = 0.7,
    rf_n_estimators: int                = 400,
    rf_max_depth: Optional[int]         = None,
    rf_min_samples_leaf: int            = 5,
    rf_max_features_clf: str            = "sqrt",
    rf_max_features_reg: float | str    = "sqrt",
) -> None:
    """
    Run DLC/DLE calibration with surrogate suggestions for one batch.

    This is a light front-end that:
      - uses the high-level loader to read DLC matrices and/or ECDFs,
      - runs DLC calibration,
      - runs DLE calibration,
      - writes calibration scores and surrogate-based next-sim suggestions.
    """
    batch_dir_path = Path(batch_dir).expanduser().resolve()
    if not batch_dir_path.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir_path}")

    print(f"[CALIB] Batch dir  : {batch_dir_path}")
    print(f"[CALIB] Threads    : {n_threads}/{os.cpu_count()}")
    print(f"[CALIB] DLC calib  : {do_calib_dlc}")
    print(f"[CALIB] DLE calib  : {do_calib_dle}")
    print(f"[CALIB] Pareto     : {do_pareto}")

    # ------------------------------------------------------------------
    # Decide what to load from disk
    # ------------------------------------------------------------------
    what: List[loader.ResourceKind] = []
    if do_calib_dlc:
        what.append("dlc")
    if do_calib_dle:
        what.append("ecdf")

    if not what:
        print("[CALIB] Nothing to do (both DLC and DLE disabled).")
        if not do_pareto:
            print("[CALIB] Exiting.")
            return

    print(f"[CALIB] Loading resources: {what}")

    meta, all_dlc, all_ecdf, _all_stats, _all_dloops, load_results = loader.load(
        batch_dir=batch_dir_path,
        what=what,
        strict=True,
        workers=int(n_threads),
        limit=None,
        use_cache=True,
        show_progress=True,
    )

    # Quick diagnostics
    n_ok = sum(int(ok) for _, ok, _ in load_results) if load_results else len(meta.get("sim_ids", []))
    print(f"[CALIB] Loaded {n_ok} simulations for calibration.")

    # ------------------------------------------------------------------
    # Parameters / donors / metadata
    # ------------------------------------------------------------------
    params_path = Path(meta["params_path"])
    df_params = pd.read_csv(params_path, sep="\t")

    n_timepoints = int(meta["n_timepoints"])
    n_cells = int(meta["n_cells"])
    donors: List[str] = list(meta["donors"])

    print(f"[CALIB] n_timepoints: {n_timepoints}")
    print(f"[CALIB] n_cells     : {n_cells}")
    print(f"[CALIB] donors      : {donors}")

    # Parameters that actually vary in the grid
    ignore_keys = ["uid", "n_cells", "capture_every"]
    param_cols_all = [c for c in df_params.columns if c not in ignore_keys]

    changing_params: Dict[str, List[float]] = {
        col: sorted(df_params[col].dropna().unique().tolist())
        for col in df_params.columns
        if df_params[col].nunique(dropna=True) > 1 and col not in ignore_keys
    }

    # Crosslinkers: infer if not provided
    if crosslinkers is None and do_calib_dlc and all_dlc:
        # Pick first uid and donor to infer available crosslinker values
        first_uid = next(iter(all_dlc.keys()))
        first_donor = donors[0]
        crosslinkers = sorted(int(c) for c in all_dlc[first_uid][first_donor].keys())
        print(f"[CALIB] Inferred crosslinkers: {crosslinkers}")
    elif crosslinkers is not None:
        print(f"[CALIB] Using user-provided crosslinkers: {crosslinkers}")

    # Output layout
    analysis_dir = Path(output_dir) if output_dir is not None else (batch_dir_path / "calibration")
    dlc_calib_dir = analysis_dir / "dlc_calibration"
    dle_calib_dir = analysis_dir / "dle_calibration"
    pareto_dir = analysis_dir / "pareto"

    for d in (analysis_dir, dlc_calib_dir, dle_calib_dir, pareto_dir):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # DLC calibration + surrogate
    # ------------------------------------------------------------------
    if do_calib_dlc:
        if not all_dlc:
            print("[CALIB][DLC] WARNING: no DLC data loaded, skipping DLC calibration.")
        elif crosslinkers is None or len(crosslinkers) == 0:
            print("[CALIB][DLC] WARNING: crosslinkers list is empty, skipping DLC calibration.")
        else:
            for donor_name in donors:
                print(f"[CALIB][DLC] Running DLC calibration for donor '{donor_name}'…")
                calib_dlc.main(
                    mat_dlc_dict        =   all_dlc,
                    df_params           =   df_params,
                    output_dir          =   str(dlc_calib_dir),
                    n_timepoints        =   n_timepoints,
                    crosslinkers        =   list(crosslinkers),
                    changing_params     =   changing_params,
                    donor_name          =   donor_name,
                    exp_df_dlc          =   exp_dlc_df,
                    num_workers         =   n_threads,
                    plot                =   True,
                    plot_format         =   figure_format,
                    # Fit & scoring knobs
                    fit_method          =   calib_dlc_fit_method,
                    smooth_k            =   calib_dlc_smoothing_k,
                    n_eval              =   calib_dlc_n_evals,
                    time_sd             =   calib_dlc_time_sd,
                    sd_floor            =   calib_dlc_sd_floor,
                    criteria            =   [
                                ("score_total", "ascending"),
                                ("pen_pass_soft", "ascending"),
                                ("score_l1_area_norm", "ascending"),
                                ("score_peak_level_norm", "ascending"),
                                ("score_peak_time_norm", "ascending"),
                                ("n_pass", "descending"),
                                ("fit_r2", "descending"),
                                ("fit_nmse", "ascending"),
                    ],
                    # Surrogate options
                    do_surrogate        =   True,
                    n_candidates        =   surrogate_n_candidates,
                    n_estimators        =   rf_n_estimators,
                    max_depth           =   rf_max_depth,
                    min_samples_leaf    =   rf_min_samples_leaf,
                    max_features_clf    =   rf_max_features_clf,
                    max_features_reg    =   rf_max_features_reg,
                    exploit_ratio       =   exploit_ratio,
                    n_keep              =   surrogate_n_keep,
                    class_threshold     =   surrogate_class_threshold_dlc,
                    prob_min            =   surrogate_prob_min_dlc,
                    diversity_min_dist  =   diversity_min_dist_dlc,
                    rf_n_jobs           =   n_threads,
                )

    # ------------------------------------------------------------------
    # DLE calibration + surrogate
    # ------------------------------------------------------------------
    if do_calib_dle:
        if not all_ecdf:
            print("[CALIB][DLE] WARNING: no ECDF data loaded, skipping DLE calibration.")
        else:
            for donor_name in donors:
                print(f"[CALIB][DLE] Running DLE calibration for donor '{donor_name}'…")
                calib_dle.main(
                    ecdf_dict            = all_ecdf,
                    df_params            = df_params,
                    changing_params      = changing_params,
                    donor_name           = donor_name,
                    exp_df               = exp_dle_df,
                    output_dir           = str(dle_calib_dir),
                    num_workers          = n_threads,
                    plot                 = True,
                    plot_format          = figure_format,
                    sd_floor             = calib_dle_sd_floor,
                    top_n                = 15,
                    criteria             = [
                        ("score_total",              "ascending"),
                        ("score_pts_sum_norm",       "ascending"),
                        ("score_wasserstein_norm",   "ascending"),
                        ("n_pass",                   "descending"),
                    ],

                    # Surrogate options
                    do_surrogate         = True,
                    n_candidates         = surrogate_n_candidates,
                    n_estimators         = rf_n_estimators,
                    max_depth            = rf_max_depth,
                    min_samples_leaf     = rf_min_samples_leaf,
                    max_features_clf     = rf_max_features_clf,
                    max_features_reg     = rf_max_features_reg,
                    n_keep               = surrogate_n_keep,
                    class_threshold      = surrogate_class_threshold_dle,
                    prob_min             = surrogate_prob_min_dle,
                    diversity_min_dist   = diversity_min_dist_dle,
                    random_state         = 42,
                    exploit_ratio        = exploit_ratio,
                    rf_n_jobs            = n_threads,
                )


    # ------------------------------------------------------------------
    # Pareto front on observed (real) scores
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # Pareto front on observed (real) scores
    # ------------------------------------------------------------------
    if do_pareto:
        pareto_dir.mkdir(parents=True, exist_ok=True)

        for donor_name in donors:
            dlc_scores_path = dlc_calib_dir / f"dlc_calibration_{donor_name}_scores.tsv"
            dle_scores_path = dle_calib_dir / f"dle_calibration_{donor_name}_scores.tsv"

            if not dlc_scores_path.is_file() or not dle_scores_path.is_file():
                print(
                    f"[CALIB][PARETO] Skip donor '{donor_name}': missing scores files "
                    f"(dlc={dlc_scores_path.is_file()}, dle={dle_scores_path.is_file()})."
                )
                continue

            dlc = pd.read_csv(dlc_scores_path, sep="\t")
            dle = pd.read_csv(dle_scores_path, sep="\t")

            if "uid" not in dlc.columns or "uid" not in dle.columns:
                print(f"[CALIB][PARETO] Skip donor '{donor_name}': 'uid' missing in scores TSV(s).")
                continue

            m = dlc.merge(dle, on="uid", how="inner", suffixes=("_dlc", "_dle"))

            req = ["n_pass_dlc", "score_total_dlc", "n_pass_dle", "score_total_dle"]
            miss_req = [c for c in req if c not in m.columns]
            if miss_req:
                print(f"[CALIB][PARETO] Skip donor '{donor_name}': missing columns: {miss_req}")
                continue

            # Attach ALL parameters (fixed + varying) from df_params (single source of truth)
            # df_params already has uid + all params like n_cells, capture_every, etc.
            df = df_params.merge(m[["uid"] + req], on="uid", how="inner")

            # Types + optional pass filter
            df["n_pass_dlc"] = df["n_pass_dlc"].astype(int)
            df["n_pass_dle"] = df["n_pass_dle"].astype(int)
            df["score_total_dlc"] = df["score_total_dlc"].astype(float)
            df["score_total_dle"] = df["score_total_dle"].astype(float)

            if pareto_require_pass_both:
                df = df[(df["n_pass_dlc"] >= pareto_min_pass_dlc) & (df["n_pass_dle"] >= pareto_min_pass_dle)].copy()

            if df.empty:
                print(f"[CALIB][PARETO] Donor '{donor_name}': no rows after pass filter.")
                continue

            df["is_pareto"] = pareto_mask_minimize(df, "score_total_dlc", "score_total_dle")

            out_scores = pareto_dir / f"pareto_scores_{donor_name}.tsv"
            out_front = pareto_dir / f"pareto_front_{donor_name}.tsv"
            df.to_csv(out_scores, sep="\t", index=False)
            df[df["is_pareto"]].to_csv(out_front, sep="\t", index=False)

            print(f"[CALIB][PARETO] {donor_name}: {int(df['is_pareto'].sum())}/{len(df)} Pareto points written.")

    print("[CALIB] Done.")


if __name__ == "__main__":
    BATCH_DIR = "/home/adminico/Documents/projects-data/genomatch/HPC/sobol-jan-2026-A/2026-15-01-M"

    # Experimental DLC/DLE tables (must have 'time_frac', 'mean', 'sd', 'time_hour', etc.)
    EXP_DLC_TSV = "/home/adminico/Documents/projects-src/genomatch/test_data/dlc/dlc_1.tsv"
    EXP_DLE_TSV = "/home/adminico/Documents/projects-src/genomatch/test_data/dle/dle_3.tsv"

    # Output layout
    OUTPUT_DIR = BATCH_DIR + "/analysis/calibration"
    FIGURE_FORMAT = "png"

    # Parallelism and DLC-specific knobs
    N_THREADS = 16
    CROSSLINKERS = [100, 250, 400, 500, 600, 750, 900]

    # Load experimental data
    exp_dlc_df_main = pd.read_csv(EXP_DLC_TSV, sep="\t")
    exp_dle_df_main = pd.read_csv(EXP_DLE_TSV, sep="\t")

    # Run with default calibration/surrogate knobs
    main(
        batch_dir       =   BATCH_DIR,
        do_calib_dlc    =   True,
        do_calib_dle    =   True,
        do_pareto       =   True,
        exp_dlc_df      =   exp_dlc_df_main,
        exp_dle_df      =   exp_dle_df_main,
        output_dir      =   OUTPUT_DIR,
        n_threads       =   N_THREADS,
        crosslinkers    =   CROSSLINKERS,
        figure_format   =   FIGURE_FORMAT,
    )
