from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from os.path import join
from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

import genomatch.analysis.stats as stats
import genomatch.utils as utils
from calibration_dlc import main as calib_dlc_main
from calibration_dle import main as calib_dle_main
from rf_toolbox import rf_importance_aggr, make_parallel_plan
from genomatch.analysis.regression import anova, univar_lm, gam_model
from genomatch.analysis.sobol import compute_sensitivity_indices


# ---------------------------------------------------------------------
# Loading utilities
# ---------------------------------------------------------------------
def worker_load_simulation_data(
    simu: int,
    batch_dir: str,
    filament: str
) -> Tuple[bool, int, np.ndarray | None, pd.DataFrame | None, pd.DataFrame | None, str | None]:
    """
    Load simulation artifacts for one UID.

    Returns:
        ok: True if all files were loaded successfully.
        uid: Simulation UID.
        mat: Aggregated DLC matrix (np.ndarray) or None.
        df_stats: Summary stats (pd.DataFrame) or None.
        df_dloops: D-loops table (pd.DataFrame) or None.
        err: Error message if loading failed (else None).
    """
    try:
        simu_path   = join(batch_dir, str(simu), "records")
        npz_path    = join(simu_path, f"{filament}_aggregated.npz")
        stats_path  = join(simu_path, f"{filament}_summary_stats.tsv")
        dloops_path = join(simu_path, f"{filament}_dloops.tsv")

        # Check required files
        if not all(os.path.exists(p) for p in (npz_path, stats_path, dloops_path)):
            missing = [p for p in (npz_path, stats_path, dloops_path) if not os.path.exists(p)]
            return False, simu, None, None, None, f"missing: {', '.join(missing)}"

        # --- DLC matrix: prefer .npy cache + mmap
        npy_cache = npz_path.replace("_aggregated.npz", "_aggregated.npy")
        if os.path.exists(npy_cache):
            mat = np.load(npy_cache, mmap_mode="r")
        else:
            data = np.load(npz_path, mmap_mode=None)  # lecture unique une fois
            mat = data["aggr_dlc"]
            try:
                np.save(npy_cache, mat)
                mat = np.load(npy_cache, mmap_mode="r")
            except Exception:
                pass

        # --- TSVs: narrow + light dtypes
        df_stats =  pd.read_csv(stats_path,  sep="\t", low_memory=True, memory_map=True, index_col=0,)
        df_dloops = pd.read_csv(dloops_path, sep="\t", low_memory=True, memory_map=True)

        return True, simu, mat, df_stats, df_dloops, None

    except Exception as e:
        return False, simu, None, None, None, f"{type(e).__name__}: {e}"

# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------
def main(
    batch_dir: str,
    exp_dlc_df: pd.DataFrame,
    exp_dle_df: pd.DataFrame,
    figure_format: str = 'pdf',
    n_threads: int = 16,
    output_dir: str = None,

    # Steps toggles
    do_calib_dlc: bool = True,
    calib_dlc_smoothing_k: int = 100,
    calib_dlc_fit_method: str = "pchip",
    do_calib_dle: bool = True,
    do_stats: bool = True,
    create_new_yaml: bool = True,

    # Random Forest
    do_random_forest: bool = True,
    rf_n_estimators: int = 200,
    rf_max_depth: int = None,
    rf_min_samples_leaf: int = 5,
    rf_max_features: str = "sqrt",
    rf_plot_pdp: bool = True,
    rf_plot_shap: bool = True,
    rf_plot_heatmap: bool = True,
    rf_importance_method: str = "permutation",
    rf_importance_n_repeats: int = 3,
    rf_shap_n_samples: int = 1000,
    rf_pdp_top_n: int = 10,
    rf_parallel_mode: str = "across",
    rf_perm_share: float = 0.0,
    surrogate_n_candidates: int = 100_000,
    surrogate_n_keep: int = 100,
    surrogate_class_threshold_dlc: int = 6,
    surrogate_class_threshold_dle: int = 3,
    surrogate_prob_min_dlc: float = 0.75,
    surrogate_prob_min_dle: float = 0.7,
    diversity_min_dist_dlc: float = 0.15,
    diversity_min_dist_dle: float = 0.15,

    # Other analyses
    do_sobol: bool = True,
    do_anova: bool = True,
    do_ulm: bool = True,
    do_gam: bool = True,
    do_summarize_impact: bool = True,
):
    """
    Orchestrate the full pipeline:
      1) Calibration (DLC / DLE)
      2) Stats extraction
      3) Analyses (ANOVA, ULM, GAM, RF, Sobol)
      4) Cross-method impact summary
    """
    _step_ = 0
    print(f"Number of threads: {n_threads}/{os.cpu_count()}")
    plan_rf = make_parallel_plan(n_threads=n_threads, parallel_mode="across", perm_share=rf_perm_share)  # or "within"

    # ------------------------------------------------------------
    # Scan batch_dir for parameters, yaml and available simulations
    # ------------------------------------------------------------
    print(f"[STEP {_step_}] Scanning batch directory…")

    params_path: str | None = None
    yaml_path: str | None = None
    avail_uids: List[int] = []

    with os.scandir(batch_dir) as it:
        for entry in it:
            if entry.is_file():
                if entry.name == 'parameters_space.tsv':
                    params_path = entry.path
                elif entry.name.endswith('.yaml') and yaml_path is None:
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
    df_params = pd.read_csv(params_path, sep='\t')
    all_uids = df_params['uid'].astype(int).tolist()
    missing = len(set(all_uids) - set(avail_uids))
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {missing})")

    with open(yaml_path, 'r', encoding='utf-8') as f:
        yaml_cfg = yaml.safe_load(f)

    # Minimal metadata (assumed constant across rows)
    n_timepoints = int(df_params["n_timepoints"].iloc[0])
    n_cells = int(df_params["n_cells"].iloc[0])
    filament = yaml_cfg["filament"]["name"]
    donors = [don["name"] for don in yaml_cfg["donors"]]

    ignore_keys = ["uid", "n_cells", "capture_every"]
    aggr_to_exclude = ["median", "std"]

    # Parameters that actually change in the grid
    changing_params = {
        col: sorted(df_params[col].dropna().unique().tolist())
        for col in df_params.columns
        if df_params[col].nunique(dropna=True) > 1 and col not in ignore_keys
    }
    changing_params_name = list(changing_params.keys())
    excluded_cols = set(changing_params_name) | set(ignore_keys)

    def pick_metrics(df: pd.DataFrame) -> list[str]:
        """Keep metric columns only (exclude params + unwanted aggregates)."""
        return [
            c for c in df.columns
            if c not in excluded_cols and not any(tok in c for tok in aggr_to_exclude)
        ]

    # ---------------------------
    # Load simulation data
    # ---------------------------

    res_storage: list[tuple[int, np.ndarray, pd.DataFrame, pd.DataFrame]] = []
    skipped = 0

    with ProcessPoolExecutor(max_workers=n_threads) as executor:
        futures = [
            executor.submit(worker_load_simulation_data, simu, batch_dir, filament)
            for simu in avail_uids
        ]
        for f in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="[LOADING SIMUS]".ljust(18),
            colour="cyan",
            ncols=120
        ):
            ok, simu, mat, df_stats, df_dloops, err = f.result()
            if not ok:
                skipped += 1
                print(f"[WARN] UID {simu}: {err}")
                continue

            res_storage.append((simu, mat, df_stats, df_dloops))

    print(f"Loaded {len(res_storage)} simulations. Skipped {skipped}.")
    _step_ += 1

    # ---------------------------
    # Prepare output directories
    # ---------------------------
    analysis_dir = output_dir or join(batch_dir, "analysis")
    dlc_calib_dir = join(analysis_dir, 'dlc_calibration')
    dle_calib_dir = join(analysis_dir, 'dle_calibration')
    for d in (analysis_dir, dlc_calib_dir, dle_calib_dir):
        os.makedirs(d, exist_ok=True)

    # ---------------------------
    # Calibration (DLC)
    # ---------------------------
    if do_calib_dlc:
        for don_id, don_name in enumerate(donors):
            print(f"[STEP {_step_}] Running calibration on DLC experiments for donor {don_name}…")
            calib_dlc_main(
                storage_list=res_storage,
                df_params=df_params,
                output_dir=dlc_calib_dir,
                n_timepoints=n_timepoints,
                changing_params=changing_params,
                donor_name=don_name,
                donor_id=don_id,
                exp_df_dlc=exp_dlc_df,
                num_workers=n_threads,
                plot=True,
                plot_format=figure_format,
                # Fit & scoring knobs
                fit_method=calib_dlc_fit_method,
                poly_degree=4,
                smooth_k=calib_dlc_smoothing_k,
                n_eval=n_timepoints * 4,
                time_sd=0.15,
                sd_floor=1e-3,
                w_shape=1.0,
                w_peak_time=1.0,
                w_peak_level=1.0,
                criteria=[
                    ("n_pass", "descending"),
                    ("score_total", "ascending"),
                    ("score_pts_sum_norm", "ascending"),
                    ("score_peak_level_norm", "ascending"),
                    ("score_peak_time_norm", "ascending"),
                    ("fit_r2", "descending"),
                    ("fit_nmse", "ascending"),
                ],
                # Surrogate (active learning)
                do_surrogate=True,
                n_candidates=surrogate_n_candidates,
                n_estimators=rf_n_estimators,
                min_samples_leaf=rf_min_samples_leaf,
                max_depth=rf_max_depth,
                max_features=rf_max_features,
                n_keep=surrogate_n_keep,
                class_threshold=surrogate_class_threshold_dlc,
                prob_min=surrogate_prob_min_dlc,
                diversity_min_dist=diversity_min_dist_dlc,
                rf_n_jobs=plan_rf["rf_n_jobs"],
            )
            _step_ += 1

    # ---------------------------
    # Calibration (DLE)
    # ---------------------------
    if do_calib_dle:
        for don_id, don_name in enumerate(donors):
            print(f"[STEP {_step_}] Running calibration on DLE experiments for donor {don_name}…")
            calib_dle_main(
                storage_list=res_storage,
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
                sd_floor=1e-3,
                ks_threshold=0.5,
                criteria=[
                    ("n_pass", "descending"),
                    ("score_total", "ascending"),
                    ("score_pts_sum_norm", "ascending"),
                    ("score_wasserstein_norm", "ascending")
                ],
                # Surrogate (active learning)
                do_surrogate=True,
                n_candidates=surrogate_n_candidates,
                n_estimators=rf_n_estimators,
                min_samples_leaf=rf_min_samples_leaf,
                max_depth=rf_max_depth,
                max_features=rf_max_features,
                n_keep=surrogate_n_keep,
                class_threshold=surrogate_class_threshold_dle,
                prob_min=surrogate_prob_min_dle,
                diversity_min_dist=diversity_min_dist_dle,
                rf_n_jobs=plan_rf["rf_n_jobs"]
            )
            _step_ += 1

    # ---------------------------
    # Create new YAML file from Surrogate recommanded results
    # ---------------------------
    surrogate_dlc = join(dlc_calib_dir, "dlc_surrogate_next_sims.tsv")
    surrogate_dle = join(dle_calib_dir, "dle_surrogate_next_sims.tsv")
    if create_new_yaml:
        print(f"[STEP {_step_}] Creating new YAML file from surrogate results…")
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
        print(f"[STEP {_step_}] Extracting simulation stats…")
        if os.path.exists(df_stats_dloops_path) and os.path.exists(df_stats_recomb_path):
            print("[INFO] Stats TSVs already present → skipping extraction.")
        else:
            stats.main(
                storage_list=res_storage,
                n_cells=n_cells,
                num_workers=n_threads,
                donors=donors,
                changing_params=changing_params,
                output_dir=analysis_dir,
                df_params=df_params,
                plot_format=figure_format,
                df_dloop_output_name=df_stats_dloops_name,
                df_recomb_output_name=df_stats_recomb_name,
            )
        _step_ += 1

    # Load TSVs (works whether recomputed or not)
    df_stats_dloops = pd.read_csv(df_stats_dloops_path, sep="\t", index_col=0)
    df_stats_recomb = pd.read_csv(df_stats_recomb_path, sep="\t", index_col=0)

    # ---------------------------
    # Subsample individual cell stats (dloops & recomb)
    # ---------------------------
    loaded = max(1, len(res_storage))
    s = max(1, min(int(1e6 / loaded), 200))  # protective cap

    # DLOOPS
    df_sub_sampled_dloop_path = join(analysis_dir, f"subsampled_{s}_individual_dloops.tsv")
    if not os.path.exists(df_sub_sampled_dloop_path):
        print(f"[STEP {_step_}] Subsampling individual cell stats (dloops) to {s} samples…")
        df_sub_sampled_dloop = utils.build_shuffled_df(
            storage_list=res_storage,
            changing_params=changing_params,
            df_params=df_params,
            n_sample=s
        )
        df_sub_sampled_dloop.to_csv(df_sub_sampled_dloop_path, sep="\t", index=False)
        _step_ += 1
    df_sub_sampled_dloop = pd.read_csv(df_sub_sampled_dloop_path, sep="\t")

    # RECOMB
    df_sub_sampled_recomb_path = join(analysis_dir, f"subsampled_{s}_individual_recomb.tsv")
    if not os.path.exists(df_sub_sampled_recomb_path):
        print(f"[STEP {_step_}] Subsampling individual cell stats (recomb) to {s} samples…")
        df_sub_sampled_recomb = utils.build_shuffled_df(
            storage_list=res_storage,
            changing_params=changing_params,
            df_params=df_params,
            n_sample=s,
        )
        df_sub_sampled_recomb.to_csv(df_sub_sampled_recomb_path, sep="\t", index=False)
        _step_ += 1
    df_sub_sampled_recomb = pd.read_csv(df_sub_sampled_recomb_path, sep="\t")

    # ---------------------------
    # ANOVA (individual cells, sub-sampled)
    # ---------------------------
    if do_anova:
        anova_dloops_out = Path(analysis_dir) / f"anova_on_dloops_sub{s}_indiv.tsv"
        if anova_dloops_out.exists():
            print(f"[INFO] ANOVA already exists → {anova_dloops_out}")
        else:
            if 'df_sub_sampled_dloop' not in locals() or df_sub_sampled_dloop.empty:
                print("[WARN] ANOVA skipped: df_sub_sampled_dloop is missing or empty.")
            else:
                print(f"[STEP {_step_}] Running ANOVA on sub-sampled individual cell stats (dloops)…")
                anova(
                    df_long=df_sub_sampled_dloop,
                    changing_params=changing_params,
                    output_path=str(anova_dloops_out)
                )
                _step_ += 1

        anova_recomb_out = Path(analysis_dir) / f"anova_on_recomb_sub{s}_indiv.tsv"
        if anova_recomb_out.exists():
            print(f"[INFO] ANOVA (recomb) already exists → {anova_recomb_out}")
        else:
            if 'df_sub_sampled_recomb' not in locals() or df_sub_sampled_recomb.empty:
                print("[WARN] ANOVA (recomb) skipped: df_sub_sampled_recomb is missing or empty.")
            else:
                print(f"[STEP {_step_}] Running ANOVA on sub-sampled individual cell stats (recombination)…")
                anova(
                    df_long=df_sub_sampled_recomb,
                    changing_params=changing_params,
                    output_path=str(anova_recomb_out)
                )
                _step_ += 1

    # ---------------------------
    # ULM (aggregated)
    # ---------------------------
    if do_ulm:
        ulm_dloops_out = Path(analysis_dir) / "ulm_on_dloops_aggr_summary.tsv"
        if ulm_dloops_out.exists():
            print(f"[INFO] ULM already exists → {ulm_dloops_out}")
        else:
            print(f"[STEP {_step_}] Running Univariate Linear Model (ULM) on aggregated dloops…")
            univar_lm(
                df_params=df_params,
                df_stats_dloops=df_stats_dloops,
                output_path=str(ulm_dloops_out),
                correction="fdr_bh",
                alpha=0.005,
            )
            _step_ += 1

        ulm_recomb_out = Path(analysis_dir) / "ulm_on_recomb_summary.tsv"
        if ulm_recomb_out.exists():
            print(f"[INFO] ULM (recomb) already exists → {ulm_recomb_out}")
        else:
            print(f"[STEP {_step_}] Running Univariate Linear Model (ULM) on aggregated recombination stats…")
            univar_lm(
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
        if gam_dloops_out.exists():
            print(f"[INFO] GAM already exists → {gam_dloops_out}")
        else:
            print(f"[STEP {_step_}] Running Generalized Additive Model (GAM) on aggregated dloops…")
            gam_model(
                df_params=df_params,
                df_stats=df_stats_dloops,
                output_path=str(gam_dloops_out),
            )
            _step_ += 1

        gam_recomb_out = Path(analysis_dir) / "gam_on_recomb_aggr_summary.tsv"
        if gam_recomb_out.exists():
            print(f"[INFO] GAM (recomb) already exists → {gam_recomb_out}")
        else:
            print(f"[STEP {_step_}] Running Generalized Additive Model (GAM) on aggregated recombination stats…")
            gam_model(
                df_params=df_params,
                df_stats=df_stats_recomb,
                output_path=str(gam_recomb_out),
            )
            _step_ += 1

    # ---------------------------
    # Random Forest (aggregated)
    # ---------------------------
    if do_random_forest:
        print(f"[STEP {_step_}] Random Forest on aggregated stats")
        rf_common = dict(
            param_cols=changing_params_name,
            n_estimators=rf_n_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=rf_min_samples_leaf,
            max_features=rf_max_features,
            plot_pdp=rf_plot_pdp,
            plot_shap=rf_plot_shap,
            plot_heatmap=rf_plot_heatmap,
            plot_format=figure_format,
            importance_method=rf_importance_method,
            n_repeats=rf_importance_n_repeats,
            pdp_top_k=rf_pdp_top_n,
            shap_sample=rf_shap_n_samples,
            metrics_n_jobs=plan_rf["metrics_n_jobs"],
            rf_n_jobs=plan_rf["rf_n_jobs"],
            perm_n_jobs=plan_rf["perm_n_jobs"],
        )

        # DLOOPS
        rf_dloops_out = Path(analysis_dir) / "rf_importance_on_dloops_aggr.tsv"
        if rf_dloops_out.exists():
            print(f"[INFO] RF (dloops) already exists → {rf_dloops_out}")
        else:
            print("  • Training RF on aggregated dloops…")
            if rf_plot_pdp:
                print("  • Partial dependence plots (PDP) will be generated.")
            if rf_plot_shap:
                print("  • SHAP plots will be generated.")
                rf_importance_aggr(
                    df = df_stats_dloops,
                    metric_cols = pick_metrics(df_stats_dloops),
                    name = "rf_importance_on_dloops_aggr",
                    output_dir = Path(analysis_dir),
                ** rf_common,
                )
            _step_ += 1

        # RECOMB
        rf_recomb_out = Path(analysis_dir) / "rf_importance_on_recomb_aggr.tsv"
        if rf_recomb_out.exists():
            print(f"[INFO] RF (recomb) already exists → {rf_recomb_out}")
        else:
            print("  • Training RF on aggregated recomb…")
            rf_importance_aggr(
                df = df_stats_recomb,
                metric_cols = pick_metrics(df_stats_recomb),
                name = "rf_importance_on_recomb_aggr",
                output_dir = Path(analysis_dir),
            ** rf_common,
            )
            _step_ += 1

    # ---------------------------
    # Sobol (aggregated)
    # ---------------------------
    if do_sobol:
        # DLOOPS
        sens_dloops_out = Path(analysis_dir) / "sensitivity_on_dloops_aggr.tsv"
        if sens_dloops_out.exists():
            print(f"[INFO] Sobol (dloops) already exists → {sens_dloops_out}")
        else:
            print(f"[STEP {_step_}] Running Sobol sensitivity on aggregated data (dloops)…")
            compute_sensitivity_indices(
                df=df_stats_dloops,
                param_cols=changing_params_name,
                metric_cols=pick_metrics(df_stats_dloops),
                output_path=str(sens_dloops_out),
            )
            _step_ += 1

        # RECOMB
        sens_recomb_out = Path(analysis_dir) / "sensitivity_on_recomb_aggr.tsv"
        if sens_recomb_out.exists():
            print(f"[INFO] Sobol (recomb) already exists → {sens_recomb_out}")
        else:
            print(f"[STEP {_step_}] Running Sobol sensitivity on aggregated data (recombination)…")
            compute_sensitivity_indices(
                df=df_stats_recomb,
                param_cols=changing_params_name,
                metric_cols=pick_metrics(df_stats_recomb),
                output_path=str(sens_recomb_out),
            )
            _step_ += 1

    # ---------------------------
    # Cross-method impact summary
    # ---------------------------
    if do_summarize_impact:
        print(f"[STEP {_step_}] Summarizing impact across methods (dloops)…")
        rf_path      = Path(analysis_dir) / "rf_importance_on_dloops_aggr.tsv"
        anova_path   = Path(analysis_dir) / f"anova_on_dloops_sub{s}_indiv.tsv"
        sobol_path   = Path(analysis_dir) / "sensitivity_on_dloops_aggr.tsv"
        gam_path     = Path(analysis_dir) / "gam_on_dloops_aggr_summary.tsv"
        ulm_path     = Path(analysis_dir) / "ulm_on_dloops_aggr_summary.tsv"
        summary_path = Path(analysis_dir) / "sensibility_summary_dloops.tsv"

        print(f"[STEP {_step_}] Summarizing across [ANOVA, RF, Sobol, Delta, Range, GAM, ULM] (dloops)…")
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
        ulm_path     = Path(analysis_dir) / "ulm_on_recomb_summary.tsv"
        summary_path = Path(analysis_dir) / "sensibility_summary_recomb.tsv"

        print(f"[STEP {_step_}] Summarizing across [ANOVA, RF, Sobol, Delta, Range, GAM, ULM] (recombination)…")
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


if __name__ == "__main__":
    # Example for WT DLC
    # root_dir = "/mnt/SSD2To/HPC/2025-07-30-Sub500"
    # root_dir = "/home/adminico/Documents/projects-data/genomatch/HPC/2025-09-02-Sub500"
    root_dir = "/home/adminico/Documents/projects-data/genomatch/HPC/2025-09-02-M"

    from genomatch.analysis.__exp_dlc_dle import df_exp_dlc_4, df_exp_dle_2

    main(
        batch_dir                   = root_dir,
        exp_dlc_df                  = df_exp_dlc_4,
        exp_dle_df                  = df_exp_dle_2,
        figure_format               = 'png',
        n_threads                   = 28,
        output_dir                  = join(root_dir, "analysis"),

        do_calib_dlc                = False,
        do_calib_dle                = False,
        create_new_yaml             = False,
        calib_dlc_smoothing_k       = 200,
        do_stats                    = False,

        do_random_forest            = True,
        rf_n_estimators             = 300,
        rf_max_depth                = None,
        rf_min_samples_leaf         = 8,
        rf_max_features             = "sqrt",
        rf_plot_pdp                 = True,
        rf_plot_shap                = True,
        rf_plot_heatmap             = True,
        rf_importance_method        = "permutation",
        rf_importance_n_repeats     = 6,
        rf_shap_n_samples           = 1000,
        rf_pdp_top_n                = 10,
        rf_parallel_mode            = "across",
        rf_perm_share               = 0.0,
        surrogate_n_candidates      = 500_000,
        surrogate_n_keep            = 500,
        surrogate_prob_min_dlc      = 0.75,
        surrogate_prob_min_dle      = 0.70,
        surrogate_class_threshold_dlc = 6,
        surrogate_class_threshold_dle = 4,
        diversity_min_dist_dlc      = 0.15,
        diversity_min_dist_dle      = 0.15,

        do_sobol                    = True,
        do_anova                    = True,
        do_ulm                      = True,
        do_gam                      = True,
        do_summarize_impact         = True,
    )
