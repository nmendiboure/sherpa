import os
from os.path import join

import numpy as np
import pandas as pd
import yaml

import genomatch.analysis.calibration as calib
import genomatch.analysis.sensitivity as sensit
import genomatch.analysis.stats as stats
import genomatch.utils as utils


def run_pipeline(
    batch_dir: str,
    exp_dlc_df: pd.DataFrame,
    exp_dle_df: pd.DataFrame,
    force: bool = False,
):
    """
    Orchestrate the full pipeline: calibration -> stats extraction -> sensitivity analysis
    """

    # 0. extract required data from the batch directory
    # Load simulation identifiers
    print("\n[STEP 0] Get all available simulations ...")
    params_tsv = os.path.join(batch_dir, 'parameters-space.tsv')
    df_params = pd.read_csv(params_tsv, sep='\t')
    all_uids = df_params['uid'].tolist()
    avail_uids = [int(d) for d in os.listdir(batch_dir) if (os.path.isdir(os.path.join(batch_dir, d))) and (d.isdigit())]
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {len(set(all_uids)-set(avail_uids))})")

    yaml_file = [f for f in os.listdir(batch_dir) if f.endswith('.yaml')][0]
    with open(os.path.join(batch_dir, yaml_file), 'r', encoding='utf-8') as f:
        yaml_cfg = yaml.load(f, Loader=yaml.FullLoader)

    # metadata
    filament = yaml_cfg["filament"]["name"]
    donors = [don["name"] for don in yaml_cfg["donors"]]
    n_timepoints = yaml_cfg["parameters"]["n_timepoints"]
    n_cells = yaml_cfg["parameters"]["n_cells"]
    changing_params = utils.get_variable_params_from_dict(yaml_cfg["parameters"])
    calib_types = ["dlc", "dle"]

    stats_file_storage = []
    dlc_mat_storage = []
    for simu in avail_uids:
        npz_path = os.path.join(batch_dir, str(simu), 'records', f"{filament}_aggregated.npz")
        stat_path = os.path.join(batch_dir, str(simu), "records", f'{filament}_stats.tsv')
        data = np.load(npz_path)
        mat = data['aggr_dlc']  # shape: (n_donors, n_timepoints, n_genes)
        df_stats = pd.read_csv(stat_path, sep='\t', index_col=0, header=0)

        dlc_mat_storage.append((simu, mat))
        stats_file_storage.append((simu, df_stats))

    print(f"Found {len(dlc_mat_storage)} simulations. Successfully loaded all simulation data.")


    # Prepare output directories
    dlc_calib_dir = join(batch_dir, 'dlc_calibration')
    dle_calib_dir = join(batch_dir, 'dle_calibration')
    stats_dir = join(batch_dir, 'stats_analysis')
    sensi_dir = join(batch_dir, 'sensitivity_analysis')
    os.makedirs(dlc_calib_dir, exist_ok=True)
    os.makedirs(dle_calib_dir, exist_ok=True)
    os.makedirs(stats_dir, exist_ok=True)
    os.makedirs(sensi_dir, exist_ok=True)


    # 1. Calibration
    for don_id, don_name in enumerate(donors):
        print("\n[STEP 1.1] Running calibration on DLC experiments ...")
        calib.calib_dlc(
            dlc_mat_list=dlc_mat_storage,
            df_params=df_params,
            changing_params=changing_params,
            n_timepoints=n_timepoints,
            output_dir=dlc_calib_dir,
            donor_id=don_id,
            donor_name=don_name,
            exp_df=exp_dlc_df,
            plot=True
        )

        print("\n[STEP 1.2] Running calibration on DLE experiments ...")
        calib.calib_dle(
            stats_df_list=stats_file_storage,
            changing_params=changing_params,
            n_timepoints=n_timepoints,
            n_cells=n_cells,
            df_params=df_params,
            output_dir=dle_calib_dir,
            donor_name=don_name,
            exp_df=exp_dle_df,
            plot=True
        )

    # 2. Stats Extraction
    print("\n[STEP 2] Extracting simulation stats...")
    stats.main(
        stats_df_list=stats_file_storage,
        n_cells=n_cells,
        donors=donors,
        changing_params=changing_params,
        output_dir=stats_dir,
        df_params=df_params,
    )

    # 3. Sensitivity 1 (Sobol)
    print("\n[STEP 3.1] Running sensitivity analysis (Sobol, Delta, Range)...")
    dloop_summary_path = os.path.join(stats_dir, "dloop_summary.tsv")
    df_dloops = pd.read_csv(dloop_summary_path, sep="\t", index_col=0)

    # Adapter ici la récupération des params et métriques selon ton pipeline
    params = [col for col in df_dloops.columns if col in yaml_cfg['parameters']]

    for don in donors:
        df_calib = pd.read_csv(join(dlc_calib_dir, f"dlc_calibration_{don}_z_scores.tsv"), sep="\t", index_col=0)
        out_path = join(sensi_dir, f"dlc_calibration_{don}_params_variance.tsv")
        metrics_z_score = [c for c in df_calib.columns if c.startswith("z_")]
        sensit.main(
            df_calib,
            output_path=out_path,
            param_cols=params,
            metric_cols=metrics_z_score,
        )

    metrics_d_loops = [c for c in df_dloops.columns if c not in params]
    sensit.main(
        df_dloops,
        output_path=join(sensi_dir, f"dloop_summary_params_variance.tsv"),
        param_cols=params,
        metric_cols=metrics_d_loops,
    )

    # 5. Sensitivity 2 (ANOVA)
    sensit.anova(
        batch_dir=batch_dir,
        avail_uids=avail_uids,
        output_dir=sensi_dir,
        yaml_data=yaml_cfg,
        df_params=df_params,
        force=force,
    )

if __name__ == "__main__":
    # Exemple pour WT DLC
    root_dir = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-07-08-13-55-59"

    # experimental point from WT DLC
    df_exp_dlc_1 = pd.DataFrame({
        "time_hour": [1, 2, 4, 6, 8],
        "time_frac": [0.125, 0.25, 0.5, 0.75, 1],
        "mean": [0.001305, 0.005641, 0.01078, 0.004597, 0.001573],
        "sd": [0.0009829, 0.002269, 0.004183, 0.002685, 0.0005268],
    })

    df_exp_dlc_2 = pd.DataFrame({
        "time_hour": [2, 3, 4, 6],
        "time_frac": [0.25, 0.375, 0.5, 0.75],
        "mean": [0.0045334, 0.0063874, 0.005572, 0.002889],
        "sd": [0.001061, 0.0012735, 0.001736, 0.00073327],
    })

    df_exp_dle_1 = pd.DataFrame({
        "time_hour": [1, 2, 4, 6, 8],
        "time_frac": [0.125, 0.25, 0.5, 0.75, 1],
        "mean": [0.0025, 0.0313, 0.2615, 0.8222, 0.9271],
        "sd": [0.0001414, 0.014483, 0.10054, 0.29727, 0.28958],
    })


    run_pipeline(
        batch_dir=root_dir,
        exp_dlc_df=df_exp_dlc_1,
        exp_dle_df=df_exp_dle_1,
        force=True,
    )
