import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from os.path import join
from typing import Tuple

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

import genomatch.analysis.calibration as calib
import genomatch.analysis.sensitivity as sensit
import genomatch.analysis.stats as stats
import genomatch.analysis.regression as reg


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


def run_pipeline(
    batch_dir: str,
    exp_dlc_df: pd.DataFrame,
    exp_dle_df: pd.DataFrame,
    analysis_type: list[str],
    figure_format: str = 'pdf',
    n_threads: int = 16,
):
    """
    Orchestrate the full pipeline: calibration -> stats extraction -> sensitivity analysis
    """

    print(f"Number of threads: {n_threads}/{os.cpu_count()}")

    # 0. extract required data from the batch directory
    # Load simulation identifiers
    print("\n[STEP 0] Get all available simulations ...")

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

    ignore_keys = ["uid", "n_cells"]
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


    # Prepare output directories
    dlc_calib_dir = join(batch_dir, 'dlc_calibration')
    dle_calib_dir = join(batch_dir, 'dle_calibration')
    stats_dir = join(batch_dir, 'stats')
    sensi_dir = join(batch_dir, 'sensibility')
    rf_dir = join(batch_dir, 'random_forest')
    regress_dir = join(batch_dir, "regression")

    os.makedirs(dlc_calib_dir, exist_ok=True)
    os.makedirs(dle_calib_dir, exist_ok=True)
    os.makedirs(stats_dir, exist_ok=True)
    os.makedirs(sensi_dir, exist_ok=True)
    os.makedirs(rf_dir, exist_ok=True)
    os.makedirs(regress_dir, exist_ok=True)

    # 1. Calibration
    print("\n[STEP 1] Running calibration on experiments ...")
    for don_id, don_name in enumerate(donors):
        calib.main(
            dlc_mat_list=dlc_mat_storage,
            records_stats_list=records_stats_df_storage,
            df_params=df_params,
            exp_df_dlc=exp_dlc_df,
            exp_df_dle=exp_dle_df,
            num_workers=n_threads,
            n_timepoints=n_timepoints,
            changing_params=changing_params,
            n_cells=n_cells,
            donor_name=don_name,
            donor_id=don_id,
            dlc_dir=dlc_calib_dir,
            dle_dir=dle_calib_dir,
            ks_threshold=0.35,
            plot=True,
            plot_format=figure_format,
            do_calib_dlc=True if "calib_dlc" in analysis_type else False,
            do_calib_dle=True if "calib_dle" in analysis_type else False
        )


    # 2. Stats Extraction
    print("\n[STEP 2] Extracting simulation stats...")
    if "stats" in analysis_type:
        stats.main(
            list_of_df=both_df_storage,
            n_cells=n_cells,
            num_workers=n_threads,
            donors=donors,
            changing_params=changing_params,
            output_dir=stats_dir,
            df_params=df_params,
            plot_format=figure_format
        )

    # 3. Sensitivity
    print("\n[STEP 3] Running sensitivity analysis")
    dloops_stats_path = os.path.join(stats_dir, "dloop_summary.tsv")
    recomb_stats_path = os.path.join(stats_dir, "recomb_summary.tsv")
    df_stats_dloops = pd.read_csv(dloops_stats_path, sep="\t", index_col=0)
    df_stats_recomb = pd.read_csv(recomb_stats_path, sep="\t", index_col=0)
    n_samples = min(int(1e6 / len(dlc_mat_storage)), 200)
    top_n = 5
    sensit.main(
        df_params                   = df_params,
        records_stats_df_storage    = records_stats_df_storage,
        df_stats_dloops             = df_stats_dloops,
        df_stats_recomb             = df_stats_recomb,
        donors                      = donors,
        dlc_calib_dir               = dlc_calib_dir,
        dle_calib_dir               = dle_calib_dir,
        sensi_dir                   = sensi_dir,
        rf_dir                      = rf_dir,
        anova_dir                   = regress_dir,
        changing_params             = changing_params,
        n_samples                   = n_samples,
        top_n                       = top_n,
        do_anova                    = True if "anova" in analysis_type else False,
        do_sensit_indices           = True if "sensitivity" in analysis_type else False,
        do_rf                       = True if "random forest" in analysis_type else False,
        do_summary                  = True if "summarize impact" in analysis_type else False,
        plot_format                 = figure_format,
        n_jobs                      = n_threads,
        do_rf_plot_shap             = True if "rf shap" in analysis_type else False,
        do_rf_plot_pdp              = True if "rf pdp" in analysis_type else False,
        do_rf_plot_heatmap          = True if "rf heatmap" in analysis_type else False,
        rf_n_estimators             = 120,
        rf_max_depth                = 15,
        rf_min_samples_leaf         = 5,
        aggr_to_exclude             = ["median", "std"],
    )

    # 4. Regression (quantitative analysis)
    print("\n[STEP 4] Running regression analysis")
    if "univar regression" in analysis_type:
        reg.univar_lm(
            df_params=df_params,
            df_stats_dloops=df_stats_dloops,
            output_path=join(regress_dir, "regression_dloops_summary.tsv"),
            correction="fdr_bh",
            alpha=0.005,
            figure_format=figure_format
        )

    if "gam regression" in analysis_type:
        reg.gam_model(
            df_params=df_params,
            df_stats=df_stats_dloops,
            output_path=join(regress_dir, "gam_dloops_summary.tsv"),
        )


if __name__ == "__main__":
    # Exemple pour WT DLC
    # root_dir = "/home/nicolas/Documents/projects-data/genomatch/HPC/2025-07-30-18-27-19"
    root_dir = "/home/nicolas/Documents/projects-data/genomatch/HPC/2025-07-30-Sub500"
    # root_dir = "/home/adminico/Documents/projects-data/genomatch/HPC/2025-07-30-18-27-19"

    # DLC experiment data
    df_exp_dlc_1 = pd.DataFrame({
        "time_hour":    [1, 2, 4, 6, 8],
        "time_frac":    [0.125, 0.25, 0.5, 0.75, 1],
        "mean":         [0.001305, 0.005641, 0.01078, 0.004597, 0.001573],
        "sd":           [0.0009829, 0.002269, 0.004183, 0.002685, 0.0005268],
    })

    df_exp_dlc_2 = pd.DataFrame({
        "time_hour":    [2, 3, 4, 6],
        "time_frac":    [0.25, 0.375, 0.5, 0.75],
        "mean":         [0.0045334, 0.0063874, 0.005572, 0.002889],
        "sd":           [0.001061, 0.0012735, 0.001736, 0.00073327],
    })

    df_exp_dlc_3 = pd.DataFrame({
        "time_hour":    [1, 2, 4, 6, 8],
        "time_frac":    [0.125, 0.25, 0.5, 0.75, 1],
        "mean":         [0.001305, 0.005641, 0.01078, 0.004597, 0.001573],
        "sd":           [0.0009829, 0.001665, 0.002959, 0.001709, 0.0005268],
    })

    df_exp_dlc_4 = pd.DataFrame({
        "time_hour":    [1, 2, 4, 6, 8],
        "time_frac":    [0.125, 0.25, 0.5, 0.75, 1],
        "mean":         [0.001305, 0.005641, 0.01078, 0.004597, 0.001573],
        "sd":           [0.001716, 0.001716, 0.001716, 0.001716, 0.001716],
    })

    # DLE experimental points
    df_exp_dle_1 = pd.DataFrame({
        "time_hour":    [1, 2, 4, 6, 8],
        "time_frac":    [0.125, 0.25, 0.5, 0.75, 1],
        "mean":         [0.0025, 0.0313, 0.2615, 0.8222, 0.9271],
        "sd":           [0.0001414, 0.014483, 0.10054, 0.29727, 0.28958],
    })

    df_exp_dle_2 = pd.DataFrame({
        "time_hour":    [1, 2, 4, 6, 8],
        "time_frac":    [0.125, 0.25, 0.5, 0.75, 1],
        "mean":         [0.0025, 0.0313, 0.2615, 0.8222, 0.9271],
        "sd":           [0.08275, 0.08275, 0.08275, 0.08275, 0.08275],
    })

    to_do = [
        # "calib_dlc",
        # # "calib_dle",
        # "stats",
        # "sensitivity",
        # "anova",
        "random forest",
        "rf pdp",
        "rf heatmap",
        "rf shap",
        "summarize impact",
        # "univar regression",
        # "gam regression",

    ]

    run_pipeline(
        batch_dir=root_dir,
        exp_dlc_df=df_exp_dlc_4,
        exp_dle_df=df_exp_dle_2,
        figure_format='png',
        n_threads=16,
        analysis_type=to_do
    )
