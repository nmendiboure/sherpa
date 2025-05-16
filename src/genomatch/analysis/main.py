# TODO : this is a temporary file, remove it when the analysis module is complete

import os

import numpy as np
import pandas as pd
import yaml

import genomatch.analysis.methods as mtd

# experimental point from WT DLC
calibrating_points_dlc_inter = {
    "dlc_tp_fraction": [0.25, 0.5, 0.75],
    "dlc_level_mean": [0.005641, 0.01078, 0.004597],
    "dlc_level_sd": [0.002269, 0.004183, 0.002685],
}

donor_inter = "LYS2"
donor_inter_id = 0
donor_intra = "CAN1"
donor_intra_id = 1


def main(batch_dir: str, yaml_path: str, verbose: bool = False):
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
    default_kernel = max(1, n_tp // 100)

    # Metadata
    filament_name = mtd.get_filament_info(cfg)['name']
    donors = mtd.get_donors_info(cfg)

    # Process each simulation once
    # TODO : ADD INTRA DONOR IN THE LOOP PROCESS FOR 2 DISTINCT DONORS
    res_inter = {}
    for simu in avail_uids:
        res_inter[simu] = {}
        npz_path = os.path.join(batch_dir, str(simu), 'records', f"{filament_name}_aggregated.npz")
        data = np.load(npz_path)
        aggr_dlc = data[f'aggr_dlc']  # shape: (n_donors, n_timepoints)

        # ---------------------------
        # Compute best fit
        # -----------------------------
        mat = aggr_dlc[donor_inter_id]
        best_fit = mtd.find_best_fit(mat, kernel_size=default_kernel, plot=True)

        # Optionally compute fitted trace
        if best_fit['fit_func'].startswith('poly_'):
            deg = int(best_fit['fit_func'].split('_')[1][0])
            func = mtd.poly_func_generator(deg)
        elif best_fit['fit_func'] == 'exp':
            func = mtd.func_exp
        else:
            func = mtd.func_gauss
        fitted = func(np.arange(n_tp), *best_fit['fit_params'])

        # ----------------------------
        # Compute plateau
        # ----------------------------

        plateau = mtd.find_plateau(
            x=np.arange(n_tp),
            y=fitted,
            kernel_size=best_fit['fit_kernel_size'],
            tol_min=0.0,
            tol_max=0.1,
            tol_step=0.005,
            min_duration=0.01
        )

        features = mtd.poly_features_from_coeffs(best_fit['fit_params'], (0, n_tp - 1))

        # ----------------------------
        # Compute cost
        # ----------------------------
        z = mtd.compute_z_value(fitted, plateau)


        # ----------------------------
        # Save results
        # ----------------------------
        res_inter[simu] = {**best_fit, **plateau, **{'z_score': z}}

        if verbose:
            print(f"{simu} :: {donor_inter} :: {best_fit['fit_func']} :: {z:.3f} :: {plateau} :: z_score = {z:.3f}")

    # ---------------------------
    # Rank simulations
    # -----------------------------

    df_rank_inter = mtd.rank_simulations(
        res_inter,
        criteria=["z_score", "plat_tolerance"],
    )

    # Save results
    rank_path = os.path.join(batch_dir, 'z_score_rank_inter.tsv')
    df_rank_inter.to_csv(rank_path, sep='\t', index=True)


if __name__ == '__main__':
    batch_dir = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-05-13-10-07-32"
    yml = batch_dir + "/Lys2-X.yaml"

    main(batch_dir, yml)
