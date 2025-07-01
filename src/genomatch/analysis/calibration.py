import os

import numpy as np
import pandas as pd
import yaml

import genomatch.analysis.methods as mtd
import genomatch.utils as utils

def calibrate_on_dlc(
        batch_dir: str,
        donor_name: str,
        donor_id: int,
        exp_df: pd.DataFrame,
        verbose: bool = False,
        plot = False,
):

    # Load simulation identifiers
    params_tsv = os.path.join(batch_dir, 'parameters-space.tsv')
    df = pd.read_csv(params_tsv, sep='\t')
    all_uids = df['uid'].tolist()
    avail_uids = [int(d) for d in os.listdir(batch_dir) if (os.path.isdir(os.path.join(batch_dir, d))) and (d.isdigit())]
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {len(set(all_uids)-set(avail_uids))})")


    # prepare output directory
    output_dir = os.path.join(batch_dir, 'dlc_calibration')
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "best_fit_plots"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "z_score_plots"), exist_ok=True)

    # Load YAML configuration
    yaml_file = [f for f in os.listdir(batch_dir) if f.endswith('.yaml')][0]
    with open(os.path.join(batch_dir, yaml_file), 'r', encoding='utf-8') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    params = cfg['parameters']

    params_of_interest = utils.get_variable_params_from_dict(params)

    # Determine default kernel size
    n_tp = params['n_timepoints']
    default_kernel = max(1, n_tp // 100)

    # Metadata
    filament_name = mtd.get_filament_info(cfg)['name']

    # Process each simulation once
    res = {}
    for simu in avail_uids:
        s_params = {k: float(df[df['uid'] == simu][k].iloc[0]) for k in params_of_interest}

        res[simu] = {**s_params}

        npz_path = os.path.join(batch_dir, str(simu), 'records', f"{filament_name}_aggregated.npz")
        data = np.load(npz_path)
        aggr_dlc = data[f'aggr_dlc']  # shape: (n_donors, n_timepoints)

        # ---------------------------
        # Compute best fit
        # -----------------------------
        mat = aggr_dlc[donor_id]
        best_fit = mtd.find_best_fit(
            mat=mat,
            kernel_size=default_kernel,
            plot_path=os.path.join(output_dir, "best_fit_plots", f"{simu}_{donor_name}_best_fit.pdf") if plot else None,
        )

        if not isinstance(best_fit["fit_func"], str):
            features = {
                'maxima': np.nan,
                'minima': np.nan,
                'inflections': np.nan,
            }

            z_scores = {
                'z_calibration': np.nan,
                'z_peak_time': np.nan,
                'z_peak_level': np.nan,
            }

        else:
            if best_fit['fit_func'].startswith('poly_'):
                deg = int(best_fit['fit_func'].split('_')[1][0])
                func = mtd.poly_func_generator(deg)
            elif best_fit['fit_func'] == 'exp':
                func = mtd.func_exp
            else:
                func = mtd.func_gauss
            fitted = func(np.arange(n_tp), *best_fit['fit_params'])

            features = mtd.poly_features_from_coeffs(best_fit['fit_params'], (0, n_tp - 1))

            # ----------------------------
            # Compute cost
            # ----------------------------
            z_scores = mtd.compute_z_value(
                fitted=fitted,
                feature=features,
                df_calib=exp_df,
                plot_path=os.path.join(output_dir, "z_score_plots", f"{simu}_{donor_name}_z_score.pdf") if plot else None,
            )


        # ----------------------------
        # Save results
        # ----------------------------
        res[simu].update(**best_fit, **features, **z_scores)

        if verbose:
            print(f"{simu} :: {donor_name} :: {best_fit['fit_func']}")

    # ---------------------------
    # Rank simulations
    # -----------------------------

    df_rank_inter = mtd.rank_simulations(
        res,
        criteria=[
            ('z_calibration', 'ascending'),
            ('fit_r2', 'descending'),
            ("fit_nmse", 'ascending'),
        ],
    )

    df_rank_inter.drop(columns="fit_params", inplace=True)

    # Save results
    filename = f"dlc_calibration_{donor_name}_z_scores.tsv"
    rank_path = os.path.join(output_dir, filename)
    df_rank_inter.to_csv(rank_path, sep='\t', index=True)

if __name__ == '__main__':
    root_dir = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-06-26-12-07-13/"

    # experimental point from WT DLC
    df_exp_dlc_1 = pd.DataFrame({
        "time": [0.125, 0.25, 0.5, 0.75, 1],
        "mean": [0.001305, 0.005641, 0.01078, 0.004597, 0.001573],
        "sd": [0.0009829, 0.002269, 0.004183, 0.002685, 0.0005268],
    })

    df_exp_dlc_2 = pd.DataFrame({
        "time": [0.25, 0.375, 0.5, 0.75],
        "mean": [0.0045334, 0.0063874, 0.005572, 0.002889],
        "sd": [0.001061, 0.0012735, 0.001736, 0.00073327],
    })

    df_exp_dlc_merged = pd.DataFrame({
        "time": [0.125, 0.25, 0.375, 0.5, 0.75, 1.0],
        "mean": [0.00105, 0.0045, 0.0064, 0.0056, 0.0029, 0.00096],
        "sd": [0.00098, 0.00106, 0.00127, 0.00174, 0.00073, 0.0005],
    })


    lys2 = (0, "lys2", df_exp_dlc_merged)


    calibrate_on_dlc(
        batch_dir=root_dir,
        donor_id=lys2[0],
        donor_name=lys2[1],
        exp_df=lys2[2],
        verbose=True,
        plot=True
    )
