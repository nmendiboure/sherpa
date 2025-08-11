import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from os.path import join
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

import genomatch.analysis.stats as stats
from calibration_dlc import main as calib_dlc_main
from genomatch.analysis.random_forest import random_forest
from genomatch.analysis.regression import anova, univar_lm, gam_model
from genomatch.analysis.sobol import compute_sensitivity_indices


def build_long_df(
        list_of_df: List[Tuple[str, pd.DataFrame]],
        changing_params,
        df_params,
        n_sample=None
):
    all_rows = []
    for simu, df, in list_of_df:
        df = df.loc[[c for c in df.index if "dloop" in c], :]
        s_params = {k: float(df_params[df_params['uid'] == simu][k].iloc[0]) for k in changing_params}
        df.replace([np.inf, -np.inf, float('inf'), 'inf'], np.nan, inplace=True)
        if df.shape[1] > n_sample and n_sample is not None:
            df = df.sample(n=n_sample, axis=1, random_state=42)
        for col in df.columns:
            row = {p: v for p, v in s_params.items()}
            row.update(df[col].to_dict())
            row['uid'] = int(simu)
            row['cell_id'] = col
            all_rows.append(row)
    df_long = pd.DataFrame(all_rows)
    return df_long.apply(pd.to_numeric, errors="coerce")


def summarize_top_parameters(
        rf_df: pd.DataFrame,
        anova_df: pd.DataFrame,
        sensitivity_df: pd.DataFrame,
        output_path: str,
        top_n: int = 5,
) -> pd.DataFrame:
    """
    Intersect top parameters across multiple sensitivity analysis methods (RF, ANOVA, Sobol, Delta, Range).
    Return a summary DataFrame with method-wise scores and consensus ranking.
    """

    def get_top_params(df, method_col, value_col, ascending=False):
        top_records = []
        for metric, group in df.groupby("metric"):
            sorted_group = group.sort_values(by=value_col, ascending=ascending).head(top_n)
            for _, row in sorted_group.iterrows():
                top_records.append((metric, row["param"], row[value_col]))
        return pd.DataFrame(top_records, columns=["metric", "param", method_col])

    # --- Extract top N by method ---
    rf_top      = get_top_params(rf_df, "rf_importance", "importance_rel")
    anova_top   = get_top_params(anova_df, "anova_var_exp", "variance_explained")
    sobol_top   = get_top_params(sensitivity_df, "sobol", "sobol_first_order_index")
    delta_top   = get_top_params(sensitivity_df, "delta", "delta_borgonovo")
    range_top   = get_top_params(sensitivity_df, "range", "range_ratio")

    # --- Merge all ---
    df_all = rf_top.merge(anova_top, on=["metric", "param"], how="outer")
    df_all = df_all.merge(sobol_top, on=["metric", "param"], how="outer")
    df_all = df_all.merge(delta_top, on=["metric", "param"], how="outer")
    df_all = df_all.merge(range_top, on=["metric", "param"], how="outer")

    method_cols = ["rf_importance", "anova_var_exp", "sobol", "delta", "range"]

    df_all["n_methods"] = df_all[method_cols].notna().sum(axis=1)
    df_all = df_all.sort_values(
        by=["metric", "n_methods"] + method_cols,
        ascending=[True, False] + [False] * len(method_cols)
    )

    df_all.to_csv(output_path, sep="\t", index=False)



def worker_load_simulation_data(
    simu: int,
    batch_dir: str,
    filament: str
) -> Tuple[int, np.ndarray, pd.DataFrame, pd.DataFrame]:

    simu_path = os.path.join(batch_dir, str(simu), "records")
    npz_path = os.path.join(simu_path, f"{filament}_aggregated.npz")
    stats_path = os.path.join(simu_path, f"{filament}_summary_stats.tsv")
    dloops_path = os.path.join(simu_path, f"{filament}_dloops.tsv")

    data = np.load(npz_path)
    mat = data["aggr_dlc"]
    df_stats = pd.read_csv(stats_path, sep="\t", index_col=0)
    df_dloops = pd.read_csv(dloops_path, sep="\t")

    return simu, mat, df_stats, df_dloops


def main(
    batch_dir: str,
    exp_dlc_df: pd.DataFrame,
    exp_dle_df: pd.DataFrame,
    figure_format: str = 'pdf',
    n_threads: int = 16,
    output_dir: str = None,
    # Steps of the pipeline
    do_calib_dlc: bool = True,
    do_calib_dle: bool = True,
    do_stats: bool = True,

    # RANDOM FOREST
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

    do_sobol: bool = True,
    do_anova: bool = True,
    do_ulm: bool = True,
    do_gam: bool = True,
    do_summarize_impact: bool = True,
):
    """
    Orchestrate the full pipeline: calibration -> stats extraction -> sensitivity analysis
    """

    _step_ = 0
    print(f"Number of threads: {n_threads}/{os.cpu_count()}")

    # Extract required data from the batch directory
    # Load simulation identifiers
    print(f"[STEP {_step_}] Get all available simulations ...")

    # -- Optimized scan of batch_dir --
    params_path = None
    yaml_path = None
    avail_uids = []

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

    # -- Load parameter file --
    df_params = pd.read_csv(params_path, sep='\t')
    all_uids = df_params['uid'].astype(int).tolist()
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {len(set(all_uids) - set(avail_uids))})")

    # -- Load YAML configuration --
    with open(yaml_path, 'r', encoding='utf-8') as f:
        yaml_cfg = yaml.safe_load(f)

    # metadata
    n_timepoints = df_params["n_timepoints"].iloc[0]
    n_cells = df_params["n_cells"].iloc[0]

    filament = yaml_cfg["filament"]["name"]
    donors = [don["name"] for don in yaml_cfg["donors"]]

    ignore_keys = ["uid", "n_cells", "capture_every"]
    aggr_to_exclude = ["median", "std"]

    changing_params = {
        col: sorted(df_params[col].dropna().unique().tolist())
        for col in df_params.columns
        if df_params[col].nunique(dropna=True) > 1 and col not in ignore_keys
    }

    dlc_mat_storage = []
    dloop_df_storage = []
    records_stats_df_storage = []
    both_df_storage = []
    with ProcessPoolExecutor(max_workers=n_threads) as executor:
        futures = [
            executor.submit(worker_load_simulation_data, simu, batch_dir, filament)
            for simu in avail_uids
        ]
        for f in tqdm(as_completed(futures), total=len(futures),
                      desc=f"[LOADING SIMUS]".ljust(18), colour="cyan", ncols=120):
            simu, mat, df_stats, df_dloops = f.result()
            dlc_mat_storage.append((simu, mat))
            dloop_df_storage.append((simu, df_dloops))
            records_stats_df_storage.append((simu, df_stats))
            both_df_storage.append((simu, df_stats, df_dloops))

    del df_dloops, df_stats
    print(f"Found {len(dlc_mat_storage)} simulations. Successfully loaded all simulation data.")
    _step_ += 1


    # Prepare dirs
    analysis_dir = output_dir if output_dir else batch_dir + "/analysis"
    dlc_calib_dir = join(analysis_dir, 'dlc_calibration')
    dle_calib_dir = join(analysis_dir, 'dle_calibration')
    os.makedirs(analysis_dir, exist_ok=True)
    os.makedirs(dlc_calib_dir, exist_ok=True)
    os.makedirs(dle_calib_dir, exist_ok=True)

    # Calibration
    if do_calib_dlc:
        for don_id, don_name in enumerate(donors):
            print(f"[STEP {_step_}] Running calibration on DLC experiments for donor {don_name} ...")
            calib_dlc_main(
                dlc_mat_list=dlc_mat_storage,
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
                # Fit & scoring knobs (tune as needed)
                fit_method="pchip",
                poly_degree=4,
                smooth_k=100,
                n_eval=n_timepoints*4,
                time_sd=0.4,  # horizontal tolerance for time alignment
                sd_floor=1e-3,  # minimum standard deviation threshold for calibration
                w_shape=1.0,
                w_peak_time=1.0,
                w_peak_level=1.0,
                # Surrogate (active learning)
                do_surrogate=True,
                n_candidates=100_000,
                n_estimators=rf_n_estimators,
                min_samples_leaf=rf_min_samples_leaf,
                max_depth=rf_max_depth,
                max_features=rf_max_features,
                n_keep=50,
                class_threshold=7,
                prob_min=0.75,
                diversity_min_dist=0.15,
            )
            _step_ += 1


    # print("\n[STEP 1] Running calibration on experiments ...")
    # for don_id, don_name in enumerate(donors):
    #     calib.main(
    #         dlc_mat_list=dlc_mat_storage,
    #         records_stats_list=records_stats_df_storage,
    #         df_params=df_params,
    #         exp_df_dlc=exp_dlc_df,
    #         exp_df_dle=exp_dle_df,
    #         num_workers=n_threads,
    #         n_timepoints=n_timepoints,
    #         changing_params=changing_params,
    #         n_cells=n_cells,
    #         donor_name=don_name,
    #         donor_id=don_id,
    #         dlc_dir=dlc_calib_dir,
    #         dle_dir=dle_calib_dir,
    #         ks_threshold=0.35,
    #         plot=True,
    #         plot_format=figure_format,
    #         do_calib_dlc=True if "calib_dlc" in analysis_type else False,
    #         do_calib_dle=True if "calib_dle" in analysis_type else False
    #     )


    # Stats Extraction
    df_stats_dloops_name = "stats_dloop_summary.tsv"
    df_stats_recomb_name = "stats_recomb_summary.tsv"
    if do_stats:
        print(f"[STEP {_step_}] Extracting simulation stats...")
        stats.main(
            list_of_df=both_df_storage,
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

    df_stats_dloops = pd.read_csv(join(analysis_dir, df_stats_dloops_name), sep="\t", index_col=0)
    df_stats_recomb = pd.read_csv(join(analysis_dir, df_stats_recomb_name), sep="\t", index_col=0)

    # --- Subsample individual cell stats (dloops) ---
    s = min(int(1e6 / len(dlc_mat_storage)), 200)
    df_sub_sampled_dloop_path = join(analysis_dir, f"subsampled_{s}_individual_dloops.tsv")
    if not os.path.exists(df_sub_sampled_dloop_path):
        print(f"[STEP {_step_}] Subsampling individual cell stats (dloops) to {s} samples ...")
        df_sub_sampled_dloop = build_long_df(
            list_of_df=records_stats_df_storage,
            changing_params=changing_params,
            df_params=df_params,
            n_sample=s
        )
        df_sub_sampled_dloop.to_csv(df_sub_sampled_dloop_path, sep="\t", index=False)
        _step_ += 1
    df_sub_sampled_dloop = pd.read_csv(df_sub_sampled_dloop_path, sep="\t")

    if do_anova:
        # ANOVA Analysis
        print(f"[STEP {_step_}] Running ANOVA analysis on sub-sampled individual cell stats (dloops) ...")
        anova(
            df_long=df_sub_sampled_dloop,
            changing_params=changing_params,
            output_path=join(output_dir, f"anova_on_dloops_sub{s}_indiv.tsv")
        )
        _step_ += 1


    if do_ulm:
        # Uni variate Linear Model (ULM) Analysis
        print(f"[STEP {_step_}] Running Univariate Linear Model (ULM) analysis on sub-sampled individual cell stats (dloops) ...")
        ulm_path = join(analysis_dir, f"ulm_on_dloops_aggr_summary.tsv")
        univar_lm(
            df_params=df_params,
            df_stats_dloops=df_stats_dloops,
            output_path=ulm_path,
            correction="fdr_bh",
            alpha=0.005
        )
        _step_ += 1

    if do_gam:
        # Generalized Additive Model (GAM) Analysis
        print(f"[STEP {_step_}] Running Generalized Additive Model (GAM) analysis on sub-sampled individual cell stats (dloops) ...")
        gam_model_path = join(analysis_dir, f"gam_on_dloops_aggr_summary.tsv")
        gam_model(
            df_params=df_params,
            df_stats=df_stats_dloops,
            output_path=gam_model_path
        )
        _step_ += 1

    if do_random_forest:
        # Random Forest Analysis
        changing_params_name = list(changing_params.keys())
        excluded_cols = set(changing_params_name + ignore_keys)
        metric_cols_dloop = [
            c for c in df_stats_dloops.columns
            if c not in excluded_cols and not any(k in c for k in aggr_to_exclude)
        ]

        print(f"[STEP {_step_}] Running Random Forest analysis aggregated data (dloops) ...")
        random_forest(
            df=df_stats_dloops,
            param_cols=changing_params_name,
            name="rf_importance_on_dloops_aggr",
            output_dir = Path(analysis_dir),
            metric_cols=metric_cols_dloop,
            n_jobs=n_threads,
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


        )
        _step_ += 1

        print(f"\n[SENSITIVITY {_step_}] Random Forest on aggregated recombination stats")
        metric_cols_recomb = [
            c for c in df_stats_recomb.columns
            if c not in excluded_cols and not any(k in c for k in aggr_to_exclude)
        ]

        random_forest(
            df=df_stats_recomb,
            param_cols=changing_params_name,
            name="rf_importance_on_recomb_aggr",
            output_dir=Path(analysis_dir),
            metric_cols=metric_cols_recomb,
            n_jobs=n_threads,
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

        )
        _step_ += 1


    if do_sobol:
        # Sobol Sensitivity Analysis (+ Delta Borgonovo method, range ratio nand mean difference)
        print(f"[STEP {_step_}] Running Sobol sensitivity analysis on aggregated data (dloops) ...")
        changing_params_name = list(changing_params.keys())
        excluded_cols = set(changing_params_name + ignore_keys)
        metric_cols_dloop = [
            c for c in df_stats_dloops.columns
            if c not in excluded_cols and not any(k in c for k in aggr_to_exclude)
        ]
        sensitivity_dloop_path = join(analysis_dir, "sensitivity_on_dloops_aggr.tsv")
        compute_sensitivity_indices(
            df=df_stats_dloops,
            param_cols=changing_params_name,
            metric_cols=metric_cols_dloop,
            output_path=sensitivity_dloop_path
        )
        _step_ += 1

        print(f"[STEP {_step_}] Running Sobol sensitivity analysis on aggregated data (recombination) ...")
        metric_cols_recomb = [
            c for c in df_stats_recomb.columns
            if c not in excluded_cols and not any(k in c for k in aggr_to_exclude)
        ]
        sensitivity_recomb_path = join(analysis_dir, "sensitivity_on_recomb_aggr.tsv")
        compute_sensitivity_indices(
            df=df_stats_recomb,
            param_cols=changing_params_name,
            metric_cols=metric_cols_recomb,
            output_path=sensitivity_recomb_path
        )
        _step_ += 1


    if do_summarize_impact:
        # Summarize impact of parameters across methods
        print(f"[STEP {_step_}] Summarizing impact of parameters across [ANOVA, RF, Sobol, Delta, RR] (dloops) ...")

        summary_df = summarize_top_parameters(
            rf_df=pd.read_csv(join(analysis_dir, "rf_importance_on_dloops_aggr.tsv"), sep="\t"),
            anova_df=pd.read_csv(join(output_dir, f"anova_on_dloops_sub{s}_indiv.tsv")),
            sensitivity_df=pd.read_csv(sensitivity_dloop_path, sep="\t"),
            top_n=5,
            output_path=join(analysis_dir, f"sensibility_summary_dloops.tsv"),
        )



if __name__ == "__main__":
    # Exemple pour WT DLC
    root_dir = "/home/adminico/Documents/projects-data/genomatch/HPC/2025-08-11-Sub500"

    from genomatch.analysis.__exp_dlc_dle import df_exp_dlc_4, df_exp_dle_2

    main(
        batch_dir                   = root_dir,
        exp_dlc_df                  = df_exp_dlc_4,
        exp_dle_df                  = df_exp_dle_2,
        figure_format               = 'png',
        n_threads                   = 32,
        output_dir                  = join(root_dir, "analysis"),
        do_calib_dlc                = False,
        do_calib_dle                = False,
        do_stats                    = False,
        do_random_forest            = True,
        rf_n_estimators             = 200,
        rf_max_depth                = None,
        rf_min_samples_leaf         = 5,
        rf_max_features             = "sqrt",
        rf_plot_pdp                 = True,
        rf_plot_shap                = True,
        rf_plot_heatmap             = True,
        rf_importance_method        = "permutation",
        rf_importance_n_repeats     = 3,
        rf_shap_n_samples           = 1000,
        rf_pdp_top_n                = 10,
        do_sobol                    = True,
        do_anova                    = True,
        do_ulm                      = True,
        do_gam                      = True,
        do_summarize_impact         = True,
    )
