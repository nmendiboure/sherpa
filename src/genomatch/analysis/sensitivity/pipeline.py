from __future__ import annotations

import gc
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from os.path import join
from pathlib import Path
from typing import Tuple, List, Dict, Optional

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

# Calibration & sensitivity blocks
import genomatch.analysis.calibration.dlc as calib_dlc
import genomatch.analysis.calibration.dle as calib_dle
import genomatch.analysis.sensitivity.regression as reg
import genomatch.analysis.sensitivity.rf_importance as rf
import genomatch.analysis.sensitivity.sobol as sobol
import genomatch.analysis.stats as stats
import genomatch.utils as utils


# ---------------------------------------------------------------------
# I/O utilities
# ---------------------------------------------------------------------

def worker_load_simulation_data(
    simu: int,
    batch_dir: str,
    filament: str,
    donors: List[str] = None,
) -> Tuple[
    bool,
    int,
    np.ndarray | None,
    dict[str, np.ndarray] | None,
    pd.DataFrame | None,
    pd.DataFrame | None,
    str | None]:

    """Load simulation artifacts for one UID.

    Returns
    -------
    ok : bool
        True if all files were loaded successfully.
    uid : int
        Simulation UID.
    mat : np.ndarray | None
        Aggregated DLC matrix.
    ecdf : Dict[str, np.ndarray] | None
        ECDF dictionary.
    df_stats : pd.DataFrame | None
        Summary stats table.
    df_dloops : pd.DataFrame | None
        D‑loops table.
    err : str | None
        Error message if loading failed.
    """
    try:
        aggr_path   = join(batch_dir, str(simu), "records", "aggregated")
        stats_path  = join(aggr_path, f"{filament}_summary_stats.tsv")
        dloops_path = join(aggr_path, f"{filament}_dloops.tsv")
        ecdf_path = join(aggr_path, f"{filament}_ecdf_aggr.npz")
        
        # TSVs with light memory footprint
        if not all(os.path.exists(p) for p in (stats_path, dloops_path)):
            missing = [p for p in (stats_path, dloops_path) if not os.path.exists(p)]
            return False, simu, None, None, None, None, f"missing: {', '.join(missing)}"
        df_stats  = pd.read_csv(stats_path,  sep="\t", low_memory=True, memory_map=True, index_col=0)
        df_dloops = pd.read_csv(dloops_path, sep="\t", low_memory=True, memory_map=True)

        # ECDF NPZ
        ecdf = {}
        if not os.path.exists(ecdf_path):
            return False, simu, None, None, None, None, f"missing: {ecdf_path}"

        ecdf_npz =  np.load(ecdf_path, mmap_mode="r")
        for k in ecdf_npz.files:
            ecdf[k] = ecdf_npz[k]
        
        # NPZ DLC then
        mat1d_dict: Dict[str, Dict[int, np.ndarray]] = {}
        for donor in donors:
            filename = f"{filament}_{donor}_dlc_crosslinked_aggr"
            npz_path = join(aggr_path, f"{filename}.npz")
            npy_sub_solder = join(aggr_path, filename)
            if os.path.exists(npy_sub_solder):
                # Prefer npy cache
                mat1d_cache = {int(m.split('.')[0][3:]): np.load(join(npy_sub_solder, m)) for m in os.listdir(npy_sub_solder)}

            else:
                if not os.path.exists(npz_path):
                    return False, simu, None, None,None, None, f"missing: {npz_path}"

                npz = np.load(npz_path, mmap_mode="r")
                mat1d_cache = {}
                os.makedirs(npy_sub_solder, exist_ok=True)
                for key in npz.files:
                    mat1d_cache[int(key.split('.')[0][3:])] = npz[key]
                    np.save(join(npy_sub_solder, f"{key}.npy"), npz[key])

            mat1d_dict[donor] = mat1d_cache

        return True, simu, mat1d_dict, ecdf, df_stats, df_dloops, None

    except Exception as e:  # defensive
        return False, simu, None, None, None, None, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------

def run(
    batch_dir: str,
    exp_dlc_df: pd.DataFrame,
    exp_dle_df: pd.DataFrame,
    *,
    figure_format: str = "pdf",
    output_dir: Optional[str] = None,
    n_threads: int = 4,
    crosslinkers: List[int] = None,

    # --- Calibration toggles/knobs ---
    do_calib_dlc: bool = True,
    calib_dlc_smoothing_k: int = 100,
    calib_dlc_fit_method: str = "pchip",
    calib_dlc_time_sd: float = 0.15,
    calib_dlc_sd_floor: float = 1e-3,
    do_calib_dle: bool = True,
    calib_dle_sd_floor: float = 1e-3,
    calib_dlc_fit_degree: int = 4,
    calib_dlc_n_evals: int = 100,

    # --- Stats / YAML ---
    do_stats: bool = True,
    do_plot_stats_pairs: bool = True,
    do_create_new_yaml: bool = True,

    # --- RF importance (aggregated) ---
    do_rf_importance: bool = True,
    rf_n_estimators: int = 200,
    rf_max_depth: Optional[int] = None,
    rf_min_samples_leaf: int = 5,
    rf_max_features_clf: str = "sqrt",
    rf_max_features_reg: str | float = 0.33,
    rf_plot_pdp: bool = True,
    rf_plot_shap: bool = True,
    rf_plot_heatmap: bool = True,
    rf_importance_method: str = "permutation",
    rf_importance_n_repeats: int = 3,
    rf_importance_max_features: str | float = "log2",
    rf_shap_n_samples: int = 1000,
    rf_pdp_top_n: int = 10,
    rf_parallel_mode: str = "across",
    rf_perm_share: float = 0.0,
    rf_scale_inputs: bool = False,
    rf_random_state: int = 42,
    rf_force_retrain: bool = False,

    # --- Surrogate (delegated to calibration modules) ---
    surrogate_n_candidates: int = 100_000,
    surrogate_n_keep: int = 100,
    surrogate_class_threshold_dlc: int = 6,
    surrogate_class_threshold_dle: int = 3,
    surrogate_prob_min_dlc: float = 0.75,
    surrogate_prob_min_dle: float = 0.7,
    diversity_min_dist_dlc: float = 0.15,
    diversity_min_dist_dle: float = 0.15,
    exploit_ratio: float = 0.7,
    jitter_std: float = 0.03,
    pad_range: float = 0.05,

    # --- Other analyses ---
    anova_n_samples: int = 50,
    do_sobol: bool = True,
    do_anova: bool = True,
    do_ulm: bool = True,
    do_gam: bool = True,
    do_summarize_impact: bool = True,
):
    """Run the full sensitivity pipeline.

    The function prints progress and writes outputs to `<batch_dir>/sensitivity`
    unless `output_dir` is provided.
    """
    _step_ = 0
    print(f"Number of threads: {n_threads}/{os.cpu_count()}")

    # Parallel plan for RF work
    plan_rf = rf.make_parallel_plan(
        n_threads=n_threads,
        parallel_mode=rf_parallel_mode if rf_parallel_mode in {"across","within","auto"} else "across",
        perm_share=rf_perm_share,
    )

    # ------------------------------------------------------------
    # Scan batch_dir for parameters, yaml and available simulations
    # ------------------------------------------------------------
    print(f"[STEP {_step_}] Scanning batch directory…")

    params_path: Optional[str] = None
    yaml_path: Optional[str] = None
    avail_uids: List[int] = []

    with os.scandir(batch_dir) as it:
        for entry in it:
            if entry.is_file():
                if entry.name == "parameters_space.tsv":
                    params_path = entry.path
                elif entry.name.endswith(".yaml") and yaml_path is None:
                    yaml_path = entry.path
            elif entry.is_dir() and entry.name.isdigit():
                avail_uids.append(int(entry.name))

    if not params_path:
        raise FileNotFoundError(f"No 'parameters_space.tsv' found in {batch_dir}")
    if not yaml_path:
        raise FileNotFoundError(f"No '.yaml' config file found in {batch_dir}")

    # ---------------------------
    # Load parameter file & YAML
    # ---------------------------
    df_params = pd.read_csv(params_path, sep="\t")
    all_uids = df_params["uid"].astype(int).tolist()
    missing = len(set(all_uids) - set(avail_uids))
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {missing})")

    with open(yaml_path, "r", encoding="utf-8") as f:
        yaml_cfg = yaml.safe_load(f)

    # Minimal metadata
    n_timepoints = int(df_params.get("n_timepoints", pd.Series([0])).iloc[0])
    n_cells      = int(df_params.get("n_cells", pd.Series([0])).iloc[0])
    filament     = yaml_cfg["filament"]["name"]
    donors       = [don["name"] for don in yaml_cfg.get("donors", [])]

    ignore_keys     = ["uid", "n_cells", "capture_every"]
    aggr_to_exclude = ["median", "std"]

    # Parameters that actually vary in the grid
    changing_params: Dict[str, List[float]] = {
        col: sorted(df_params[col].dropna().unique().tolist())
        for col in df_params.columns
        if df_params[col].nunique(dropna=True) > 1 and col not in ignore_keys
    }
    changing_params_name = list(changing_params.keys())
    excluded_cols = set(changing_params_name) | set(ignore_keys)

    def pick_metrics(df: pd.DataFrame) -> List[str]:
        """Keep metric columns only (exclude params + unwanted aggregates)."""
        return [
            c for c in df.columns
            if c not in excluded_cols and not any(tok in c for tok in aggr_to_exclude)
        ]

    # ---------------------------
    # Load simulation data in parallel
    # ---------------------------
    mat_dict    : Dict[int, np.ndarray]   = {}
    stats_dict  : Dict[int, pd.DataFrame] = {}
    dloops_dict : Dict[int, pd.DataFrame] = {}
    ecdf_dict   : Dict[int, Dict[str, np.ndarray]] = {}

    print(f"[STEP {_step_}] Loading simulation data ({len(avail_uids)} sims)…")
    skipped = 0

    with ProcessPoolExecutor(max_workers=n_threads) as executor:
        futures = [
            executor.submit(worker_load_simulation_data, simu, batch_dir, filament, donors)
            for simu in avail_uids
        ]
        for f in tqdm(as_completed(futures), total=len(futures), desc="[LOADING SIMUS]".ljust(18), colour="cyan", ncols=120):
            ok, simu, mat1d_dict, ecdf, df_stats, df_dloops, err = f.result()
            if not ok:
                skipped += 1
                print(f"[WARN] UID {simu}: {err}")
                continue
            mat_dict[simu]      = mat1d_dict
            ecdf_dict[simu]     = ecdf
            stats_dict[simu]    = df_stats
            dloops_dict[simu]   = df_dloops

    print(f"Loaded {len(mat_dict)} simulations. Skipped {skipped}.")
    _step_ += 1

    # ---------------------------
    # Prepare output directories
    # ---------------------------
    analysis_dir  = output_dir or join(batch_dir, "sensitivity")
    dlc_calib_dir = join(analysis_dir, "dlc_calibration")
    dle_calib_dir = join(analysis_dir, "dle_calibration")
    for d in (analysis_dir, dlc_calib_dir, dle_calib_dir):
        os.makedirs(d, exist_ok=True)

    # ---------------------------
    # Calibration (DLC)
    # ---------------------------
    if do_calib_dlc:
        for don_id, don_name in enumerate(donors):
            print(f"[STEP {_step_}] Running DLC calibration for donor {don_name}…")
            calib_dlc.main(
                mat_dlc_dict=mat_dict,
                df_params=df_params,
                output_dir=dlc_calib_dir,
                n_timepoints=n_timepoints,
                crosslinkers=crosslinkers,
                changing_params=changing_params,
                donor_name=don_name,
                exp_df_dlc=exp_dlc_df,
                num_workers=n_threads,
                plot=True,
                plot_format=figure_format,
                # Fit & scoring knobs
                fit_method=calib_dlc_fit_method,
                poly_degree=calib_dlc_fit_degree,
                smooth_k=calib_dlc_smoothing_k,
                n_eval=calib_dlc_n_evals,
                time_sd=calib_dlc_time_sd,
                sd_floor=calib_dlc_sd_floor,
                criteria=[
                    ("score_total", "ascending"),
                    ("pen_pass_soft", "ascending"),
                    ("score_l1_area_norm", "ascending"),
                    ("score_peak_level_norm", "ascending"),
                    ("score_peak_time_norm", "ascending"),
                    ("n_pass", "descending"),
                    ("fit_r2", "descending"),
                    ("fit_nmse", "ascending"),
                ],
                # Surrogate (active learning)
                do_surrogate=True,
                n_candidates=surrogate_n_candidates,
                n_estimators=rf_n_estimators,
                min_samples_leaf=rf_min_samples_leaf,
                max_depth=rf_max_depth,
                max_features_clf=rf_max_features_clf,
                max_features_reg=rf_max_features_reg,
                n_keep=surrogate_n_keep,
                class_threshold=surrogate_class_threshold_dlc,
                prob_min=surrogate_prob_min_dlc,
                diversity_min_dist=diversity_min_dist_dlc,
                exploit_ratio=exploit_ratio,
                jitter_std=jitter_std,
                pad_range=pad_range,
                rf_n_jobs=plan_rf["rf_n_jobs"],
            )
            _step_ += 1

    # # Free DLC matrices (no longer needed)
    del mat_dict
    gc.collect()
    print("Freed DLC matrices from memory.")


    # ---------------------------
    # Calibration (DLE)
    # ---------------------------
    if do_calib_dle:
        for don_id, don_name in enumerate(donors):
            print(f"[STEP {_step_}] Running DLE calibration for donor {don_name}…")
            calib_dle.main(
                ecdf_dict=ecdf_dict,
                df_params=df_params,
                output_dir=dle_calib_dir,
                n_timepoints=n_timepoints,
                n_cells=n_cells,
                changing_params=changing_params,
                donor_name=don_name,
                exp_df=exp_dle_df,
                num_workers=n_threads,
                plot=True,
                plot_format=figure_format,
                sd_floor=calib_dle_sd_floor,
                criteria=[
                    ("score_total", "ascending"),
                    ("score_pts_sum_norm", "ascending"),
                    ("score_wasserstein_norm", "ascending"),
                    ("n_pass", "descending"),
                ],
                # Surrogate (active learning)
                do_surrogate=True,
                n_candidates=surrogate_n_candidates,
                n_estimators=rf_n_estimators,
                min_samples_leaf=rf_min_samples_leaf,
                max_depth=rf_max_depth,
                max_features_clf=rf_max_features_clf,
                max_features_reg=rf_max_features_reg,
                n_keep=surrogate_n_keep,
                class_threshold=surrogate_class_threshold_dle,
                prob_min=surrogate_prob_min_dle,
                diversity_min_dist=diversity_min_dist_dle,
                exploit_ratio=exploit_ratio,
                jitter_std=jitter_std,
                pad_range=pad_range,
                rf_n_jobs=plan_rf["rf_n_jobs"],
            )
            _step_ += 1

    # ---------------------------
    # New YAML from surrogate recommendations
    # ---------------------------
    surrogate_dlc = join(dlc_calib_dir, "dlc_surrogate_next_sims.tsv")
    surrogate_dle = join(dle_calib_dir, "dle_surrogate_next_sims.tsv")
    if do_create_new_yaml:
        print(f"[STEP {_step_}] Creating next_simulations.yaml from surrogates…")
        utils.create_next_yaml_from_surrogate(
            surrogates_list=[surrogate_dlc, surrogate_dle],
            yaml_template=yaml_cfg,
            df_params=df_params,
            output_path=join(analysis_dir, "next_simulations.yaml"),
        )
        _step_ += 1

    # ---------------------------
    # Stats extraction
    # ---------------------------
    df_stats_dloops_name = "stats_dloop_summary.tsv"
    df_stats_recomb_name = "stats_recomb_summary.tsv"
    df_stats_dloops_path = join(analysis_dir, df_stats_dloops_name)
    df_stats_recomb_path = join(analysis_dir, df_stats_recomb_name)

    if do_stats:
        if do_plot_stats_pairs:
            pairs_to_plot = [
                ("kon",             "koff1"),
                ("kre",             "koff2"),
                ("kjump",           "reset_lvl"),
                ("n_rad54",         "n_rdh54"),
                ("rad54_footprint", "mismatch_gap"),
                ("rad54_footprint", "n_rad54"),
                ("rad54_footprint", "n_rdh54"),
            ]
        else:
            pairs_to_plot = []

        print(f"[STEP {_step_}] Extracting simulation stats…")
        stats.main(
            stats_dict=stats_dict,
            dloops_dict=dloops_dict,
            n_cells=n_cells,
            num_workers=n_threads,
            donors=donors,
            changing_params=changing_params,
            output_dir=analysis_dir,
            df_params=df_params,
            plot_format=figure_format,
            pairs_to_plot=pairs_to_plot,
            heatmap_output_dir=join(analysis_dir, "plots", "stats_heatmaps"),
            df_dloop_output_name=df_stats_dloops_name,
            df_recomb_output_name=df_stats_recomb_name,
        )
        _step_ += 1

    # Load aggregated TSVs (fresh or cached)
    df_stats_dloops = pd.read_csv(df_stats_dloops_path, sep="\t", index_col=0)
    df_stats_recomb = pd.read_csv(df_stats_recomb_path, sep="\t", index_col=0)

    # Individual‑cell sub‑samples (for ANOVA on heterogeneity)
    loaded = max(1, len(stats_dict))
    s = max(1, min(int(1e6 / loaded), 200))  # protective cap
    s = min(s, anova_n_samples)  # at least anova_n_samples

    # DLOOPS
    df_sub_sampled_dloop_path = join(analysis_dir, f"subsampled_{s}_individual_dloops.tsv")
    if not os.path.exists(df_sub_sampled_dloop_path):
        print(f"[STEP {_step_}] Subsampling individual cell stats (dloops) to {s} samples…")
        df_sub_sampled_dloop = utils.build_shuffled_df(
            stats_dict=stats_dict,
            changing_params=changing_params,
            df_params=df_params,
            n_sample=anova_n_samples,
        )
        df_sub_sampled_dloop.to_csv(df_sub_sampled_dloop_path, sep="\t", index=False)
        _step_ += 1
    df_sub_sampled_dloop = pd.read_csv(df_sub_sampled_dloop_path, sep="\t")

    # RECOMB
    df_sub_sampled_recomb_path = join(analysis_dir, f"subsampled_{s}_individual_recomb.tsv")
    if not os.path.exists(df_sub_sampled_recomb_path):
        print(f"[STEP {_step_}] Subsampling individual cell stats (recomb) to {s} samples…")
        df_sub_sampled_recomb = utils.build_shuffled_df(
            stats_dict=stats_dict,
            changing_params=changing_params,
            df_params=df_params,
            n_sample=s,
        )
        df_sub_sampled_recomb.to_csv(df_sub_sampled_recomb_path, sep="\t", index=False)
        _step_ += 1
    df_sub_sampled_recomb = pd.read_csv(df_sub_sampled_recomb_path, sep="\t")

    # Free heavy dicts
    del stats_dict
    del dloops_dict
    gc.collect()
    print("Freed stats and dloops dicts from memory.")

    # ---------------------------
    # ANOVA (individual cells, sub‑sampled)
    # ---------------------------
    if do_anova:
        anova_dloops_out = Path(analysis_dir) / f"anova_on_dloops_sub{s}_indiv.tsv"
        if df_sub_sampled_dloop.empty:
            print("[WARN] ANOVA skipped: df_sub_sampled_dloop is missing or empty.")
        else:
            print(f"[STEP {_step_}] Running ANOVA on sub‑sampled individual cell stats (dloops)…")
            reg.anova(
                df_long=df_sub_sampled_dloop,
                changing_params=changing_params,
                output_path=str(anova_dloops_out),
            )
            _step_ += 1

        anova_recomb_out = Path(analysis_dir) / f"anova_on_recomb_sub{s}_indiv.tsv"
        if df_sub_sampled_recomb.empty:
            print("[WARN] ANOVA (recomb) skipped: df_sub_sampled_recomb is missing or empty.")
        else:
            print(f"[STEP {_step_}] Running ANOVA on sub‑sampled individual cell stats (recombination)…")
            reg.anova(
                df_long=df_sub_sampled_recomb,
                changing_params=changing_params,
                output_path=str(anova_recomb_out),
            )
            _step_ += 1

    # ---------------------------
    # ULM (aggregated)
    # ---------------------------
    if do_ulm:
        ulm_dloops_out = Path(analysis_dir) / "ulm_on_dloops_aggr_summary.tsv"
        print(f"[STEP {_step_}] Running ULM on aggregated dloops…")
        reg.univar_lm(
            df_params=df_params,
            df_stats_dloops=df_stats_dloops,
            output_path=str(ulm_dloops_out),
            correction="fdr_bh",
            alpha=0.005,
        )
        _step_ += 1

        ulm_recomb_out = Path(analysis_dir) / "ulm_on_recomb_aggr_summary.tsv"
        print(f"[STEP {_step_}] Running ULM on aggregated recombination stats…")
        reg.univar_lm(
            df_params=df_params,
            df_stats_dloops=df_stats_recomb,
            output_path=str(ulm_recomb_out),
            correction="fdr_bh",
            alpha=0.005,
        )
        _step_ += 1

    # ---------------------------
    # GAM (aggregated)
    # ---------------------------
    if do_gam:
        gam_dloops_out = Path(analysis_dir) / "gam_on_dloops_aggr_summary.tsv"
        print(f"[STEP {_step_}] Running GAM on aggregated dloops…")
        reg.gam_model(
            df_params=df_params,
            df_stats=df_stats_dloops,
            output_path=str(gam_dloops_out),
        )
        _step_ += 1

        gam_recomb_out = Path(analysis_dir) / "gam_on_recomb_aggr_summary.tsv"
        print(f"[STEP {_step_}] Running GAM on aggregated recombination stats…")
        reg.gam_model(
            df_params=df_params,
            df_stats=df_stats_recomb,
            output_path=str(gam_recomb_out),
        )
        _step_ += 1

    # ---------------------------
    # Random Forest importance (aggregated) — with persistence
    # ---------------------------
    if do_rf_importance:
        print(f"[STEP {_step_}] Random Forest on aggregated stats")

        rf_cache_dir = Path(analysis_dir) / "rf_cache"
        rf_common = dict(
            param_cols=changing_params_name,
            n_estimators=rf_n_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=rf_min_samples_leaf,
            max_features=rf_importance_max_features,
            importance_method=rf_importance_method,
            n_repeats=rf_importance_n_repeats,
            plot_pdp=rf_pdp_top_n,
            plot_shap=rf_plot_shap,
            plot_heatmap=rf_plot_heatmap,
            plot_format=figure_format,
            pdp_top_k=rf_pdp_top_n,
            shap_sample=rf_shap_n_samples,
            # parallel
            metrics_n_jobs=plan_rf["metrics_n_jobs"],
            rf_n_jobs=plan_rf["rf_n_jobs"],
            perm_n_jobs=plan_rf["perm_n_jobs"],
            # persistence
            persist_models=True,
            cache_dir=rf_cache_dir,
            scale_inputs=rf_scale_inputs,
            random_state=rf_random_state,
            force_retrain=rf_force_retrain,
        )

        # DLOOPS
        print("  • Training/Loading RF on aggregated dloops…")
        if rf_plot_pdp:
            print("  • PDP plots enabled.")
        if rf_plot_shap:
            print("  • SHAP plots enabled.")
        rf.rf_importance_aggr(
            df=df_stats_dloops,
            metric_cols=pick_metrics(df_stats_dloops),
            name="rf_importance_on_dloops_aggr",
            output_dir=Path(analysis_dir),
            **rf_common,
        )
        _step_ += 1

        # RECOMB
        print("  • Training/Loading RF on aggregated recomb…")
        rf.rf_importance_aggr(
            df=df_stats_recomb,
            metric_cols=pick_metrics(df_stats_recomb),
            name="rf_importance_on_recomb_aggr",
            output_dir=Path(analysis_dir),
            **rf_common,
        )
        _step_ += 1

    # ---------------------------
    # Sobol (aggregated)
    # ---------------------------
    if do_sobol:
        # DLOOPS
        sens_dloops_out = Path(analysis_dir) / "sensitivity_on_dloops_aggr.tsv"
        print(f"[STEP {_step_}] Running Sobol sensitivity on aggregated data (dloops)…")
        sobol.compute_sensitivity_indices(
            df=df_stats_dloops,
            param_cols=changing_params_name,
            metric_cols=pick_metrics(df_stats_dloops),
            output_path=str(sens_dloops_out),
        )
        _step_ += 1

        # RECOMB
        sens_recomb_out = Path(analysis_dir) / "sensitivity_on_recomb_aggr.tsv"
        print(f"[STEP {_step_}] Running Sobol sensitivity on aggregated data (recombination)…")
        sobol.compute_sensitivity_indices(
            df=df_stats_recomb,
            param_cols=changing_params_name,
            metric_cols=pick_metrics(df_stats_recomb),
            output_path=str(sens_recomb_out),
        )
        _step_ += 1

    # ---------------------------
    # Cross‑method impact summary
    # ---------------------------
    if do_summarize_impact:
        print(f"[STEP {_step_}] Summarizing impact across methods (dloops)…")
        rf_path      = Path(analysis_dir) / "rf_importance_on_dloops_aggr.tsv"
        anova_path   = Path(analysis_dir) / f"anova_on_dloops_sub{s}_indiv.tsv"
        sobol_path   = Path(analysis_dir) / "sensitivity_on_dloops_aggr.tsv"
        gam_path     = Path(analysis_dir) / "gam_on_dloops_aggr_summary.tsv"
        ulm_path     = Path(analysis_dir) / "ulm_on_dloops_aggr_summary.tsv"
        summary_path = Path(analysis_dir) / "sensibility_summary_dloops.tsv"

        print("  • Combining [ANOVA, RF, Sobol, GAM, ULM] (dloops)…")
        wrote = utils.summarize_top_parameters_simple(
            rf_df_or_path=rf_path,
            anova_df_or_path=anova_path,
            sensitivity_df_or_path=sobol_path,
            gam_df_or_path=gam_path,
            ulm_df_or_path=ulm_path,
            output_path=str(summary_path),
            top_n=5,
            aggr_to_exclude=aggr_to_exclude,
            overwrite=True,
        )
        if wrote:
            _step_ += 1
        else:
            print("[WARN] Summary skipped (missing/invalid inputs or overwrite=False).")

        print(f"[STEP {_step_}] Summarizing impact across methods (recombination)…")
        rf_path      = Path(analysis_dir) / "rf_importance_on_recomb_aggr.tsv"
        anova_path   = Path(analysis_dir) / f"anova_on_recomb_sub{s}_indiv.tsv"
        sobol_path   = Path(analysis_dir) / "sensitivity_on_recomb_aggr.tsv"
        gam_path     = Path(analysis_dir) / "gam_on_recomb_aggr_summary.tsv"
        ulm_path     = Path(analysis_dir) / "ulm_on_recomb_aggr_summary.tsv"
        summary_path = Path(analysis_dir) / "sensibility_summary_recomb.tsv"

        print("  • Combining [ANOVA, RF, Sobol, GAM, ULM] (recomb)…")
        wrote = utils.summarize_top_parameters_simple(
            rf_df_or_path=rf_path,
            anova_df_or_path=anova_path,
            sensitivity_df_or_path=sobol_path,
            gam_df_or_path=gam_path,
            ulm_df_or_path=ulm_path,
            output_path=str(summary_path),
            top_n=5,
            aggr_to_exclude=aggr_to_exclude,
            overwrite=True,
        )
        if wrote:
            _step_ += 1
        else:
            print("[WARN] Summary (recombination) skipped (missing/invalid inputs or overwrite=False).")