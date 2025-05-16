# TODO : this is a temporary file, remove it when the analysis module is complete

import os

import numpy as np
import pandas as pd
import yaml
import genomatch.analysis.interpolate as itp
import genomatch.analysis.stats as stats
import genomatch.analysis.plateau as plat
import genomatch.utils as utl

# experimental point from WT DLC
calibrating_points_dlc_inter = {
    "dlc_tp_fraction": [0.25, 0.5, 0.75],
    "dlc_level_mean": [0.005641, 0.01078, 0.004597],
    "dlc_level_sd": [0.002269, 0.004183, 0.002685],
}


def main(batch_dir: str, yaml_path: str):
    # Load simulation identifiers
    params_tsv = os.path.join(batch_dir, 'parameters-space.tsv')
    df = pd.read_csv(params_tsv, sep='\t')
    all_uids = df['uid'].tolist()
    avail_uids = [int(d) for d in os.listdir(batch_dir) if os.path.isdir(os.path.join(batch_dir, d))]
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {len(set(all_uids)-set(avail_uids))})")

    # Load YAML configuration
    with open(yaml_path, 'r', encoding='utf-8') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    params = cfg['parameters']

    # Determine default kernel size
    n_tp = params['n_timepoints']
    default_kernel = max(1, n_tp // 50)

    # Metadata
    filament_name = stats.get_filament_info(cfg)['name']
    donors = stats.get_donors_info(cfg)

    # Process each simulation once
    for simu in avail_uids:
        npz_path = os.path.join(batch_dir, str(simu), 'records', f"{filament_name}_aggregated.npz")
        data = np.load(npz_path)
        aggr_dlc = data[f'aggr_dlc']  # shape: (n_donors, n_timepoints)

        for donor_idx in range(len(donors)):
            donor_name = donors[donor_idx]['name']

            # ---------------------------
            # Compute best fit
            # -----------------------------
            mat = aggr_dlc[donor_idx]
            best_fit = itp.find_best_fit(mat, kernel_size=default_kernel, plot=False)

            # Optionally compute fitted trace
            if best_fit['name'].startswith('poly_'):
                deg = int(best_fit['name'].split('_')[1][0])
                func = itp.poly_func_generator(deg)
            elif best_fit['name'] == 'exp':
                func = itp.func_exp
            else:
                func = itp.func_gauss
            fitted = func(np.arange(n_tp), *best_fit['params'])

            # ----------------------------
            # Compute plateau
            # ----------------------------

            plateau = plat.find_plateau(np.arange(n_tp), fitted,
                                    kernel_size=best_fit['kernel_size'],
                                    tol_step=0.01, min_duration=0.05)

            res = {"uid": simu,
                   donor_name : {
                       "best_fit": best_fit,
                       "plateau": plateau,
                   }}

            print(f"Simu {simu}, aggr_dlc, donor {donor_name}: best={best_fit['name']} (MSE={best_fit['mse']:.2e}) plateau={plateau}")




if __name__ == '__main__':
    batch_dir = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-05-13-10-07-32"
    yml = batch_dir + "/Lys2-X.yaml"

    main(batch_dir, yml)
