# TODO : this is a temporary file, remove it when the analysis module is complete

import os

import numpy as np
import pandas as pd
import yaml

import genomatch.analysis.methods as mtd
import genomatch.utils as utils

donor_inter = "LYS2"
donor_inter_id = 0
donor_intra = "CAN1"
donor_intra_id = 1


def calibrate_on_dlc(batch_dir: str, yaml_path: str, calib_df: pd.DataFrame, verbose: bool = False, plot = False):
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

    params_of_interest = utils.get_variable_params_from_dict(params)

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
        s_params = {k: float(df[df['uid'] == simu][k].iloc[0]) for k in params_of_interest}

        res_inter[simu] = {**s_params}

        npz_path = os.path.join(batch_dir, str(simu), 'records', f"{filament_name}_aggregated.npz")
        data = np.load(npz_path)
        aggr_dlc = data[f'aggr_dlc']  # shape: (n_donors, n_timepoints)

        # ---------------------------
        # Compute best fit
        # -----------------------------
        mat = aggr_dlc[donor_inter_id]
        best_fit = mtd.find_best_fit(mat, kernel_size=default_kernel, plot=plot)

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
            z_scores = mtd.compute_z_value(fitted, features, calib_df, plot=plot)


        # ----------------------------
        # Save results
        # ----------------------------
        res_inter[simu].update(**best_fit, **features, **z_scores)

        if verbose:
            print(f"{simu} :: {donor_inter} :: {best_fit['fit_func']}")

    # ---------------------------
    # Rank simulations
    # -----------------------------

    df_rank_inter = mtd.rank_simulations(
        res_inter,
        criteria=[
            ('z_calibration', 'ascending'),
            ('fit_r2', 'descending'),
            ("fit_nmse", 'ascending'),
        ],
    )

    df_rank_inter.drop(columns="fit_params", inplace=True)

    # Save results
    filename = f"ranking_dlc_calibration_{donor_inter}.tsv"
    rank_path = os.path.join(batch_dir, filename)
    df_rank_inter.to_csv(rank_path, sep='\t', index=True)



def get_dloops_quantitative_infos(batch_dir: str, yaml_path: str, verbose: bool = False):
    # Load simulation identifiers
    params_tsv = os.path.join(batch_dir, 'parameters-space.tsv')
    params_tsv = os.path.join(batch_dir, 'parameters-space.tsv')
    df = pd.read_csv(params_tsv, sep='\t')
    all_uids = df['uid'].tolist()
    avail_uids = [int(d) for d in os.listdir(batch_dir) if os.path.isdir(os.path.join(batch_dir, d))]
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {len(set(all_uids)-set(avail_uids))})")

    # Load YAML configuration
    with open(yaml_path, 'r', encoding='utf-8') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    params = cfg['parameters']

    n_tp = params['n_timepoints']
    params_of_interest = utils.get_variable_params_from_dict(params)

    # Metadata
    filament_name = mtd.get_filament_info(cfg)['name']
    donors = mtd.get_donors_info(cfg)

    # Process each simulation dloop data
    res = {}
    for simu in avail_uids:
        s_params = {k: float(df[df['uid'] == simu][k].iloc[0]) for k in params_of_interest}
        res[simu] = {**s_params}

        stats_file = os.path.join(batch_dir, str(simu), "records", f'{filament_name}_stats.tsv')
        df_stats = pd.read_csv(stats_file, sep='\t', index_col=0, header=0)
        n_cells = df_stats.shape[1]

        # Get dloop data
        df_sub_stats = df_stats.loc[[c for c in df_stats.index if "dloop" in c]]
        df_sub_stats = df_sub_stats.loc[:, (df_sub_stats.loc["n_dloops"].astype(float) > 0)]
        df_sub_stats = df_sub_stats.astype(float)

        df_sub_stats.replace([np.inf, -np.inf, float('inf'), 'inf'], np.nan, inplace=True)

        cells_making_dloop = df_sub_stats.columns.tolist()
        cells_making_homo_dloop = df_sub_stats.loc[:, (df_sub_stats.loc["n_homologous_dloops"].astype(float) > 0)].columns.tolist()
        cells_making_hetero_dloop = df_sub_stats.loc[:, (df_sub_stats.loc["n_heterologous_dloops"].astype(float) > 0)].columns.tolist()

        n_cells_making_dloop = len(cells_making_dloop)
        n_cells_making_homo_dloop = len(cells_making_homo_dloop)
        n_cells_making_hetero_dloop = len(cells_making_hetero_dloop)

        if n_cells_making_dloop > 0:
            dloop_specs = {
                index : round(np.mean(df_sub_stats.loc[index, :]), 3) for index in df_sub_stats.index
            }

            dloop_specs.update({
                "dloop_rate" : round(n_cells_making_dloop / n_cells * 100, 3),
                "homo_dloop_rate_relative" : round(n_cells_making_homo_dloop /  n_cells_making_dloop * 100, 3),
                "hetero_dloop_rate_relative" : round(n_cells_making_hetero_dloop / n_cells_making_dloop * 100, 3),
                "homo_dloop_rate_absolute" : round(n_cells_making_homo_dloop / n_cells * 100, 3),
                "hetero_dloop_rate_absolute" : round(n_cells_making_hetero_dloop / n_cells * 100, 3),
            })

        else:
            dloop_specs = {
                index: 0. for index in df_sub_stats.index
            }

            dloop_specs.update({
                "dloop_rate": 0.,
                "homo_dloop_rate_relative": 0.,
                "hetero_dloop_rate_relative": 0.,
                "homo_dloop_rate_absolute": 0.,
                "hetero_dloop_rate_absolute": 0.,
            })


        res[simu].update(dloop_specs)

        # about recombinaison
        df_stats_re = df_stats.loc[[c for c in df_stats.index if "recomb" in c]]
        df_sub_stats.replace([np.inf, -np.inf, float('inf'), 'inf'], np.nan, inplace=True)
        cells_re = df_stats_re.loc[:, (df_stats_re.loc["t_recombination"].astype(float) > 0)].columns.tolist()
        n_cells_re = len(cells_re)

        cells_re_homo = df_stats_re.loc[:, (df_stats_re.loc["recomb_donor"].astype('string') !=  "H")].columns.tolist()
        n_cells_re_homo = len(cells_re_homo)

        re_specs = {
            "recomb_rate": n_cells_re / n_cells * 100,
            "recomb_rate_norm_by_dloop": n_cells_re / n_cells_making_dloop * 100,
            "recomb_rate_homo": n_cells_re_homo / n_cells * 100,
            "recomb_rate_home_norm_by_dloop": n_cells_re_homo / n_cells_making_homo_dloop * 100,
        }

        res[simu].update(re_specs)


        if verbose:
            print(f"{simu} :: successfully catched dloop data")

    df_dloop_specs = mtd.rank_simulations(
        res,
        criteria=[
            ("avg_dloop_size", "descending"),
            ("n_dloops", "descending")
        ]
    )

    # Save results
    filename = f"dloops_specs.tsv"
    rank_path = os.path.join(batch_dir, filename)
    df_dloop_specs.to_csv(rank_path, sep='\t', index=True)




if __name__ == '__main__':
    batch_dir = "/home/nicolas/Documents/projects-data/genomatch/IFB/2025-04-30-13-30-29"
    yml = batch_dir + "/Lys2-X.yaml"

    # experimental point from WT DLC

    df_calib_dlc_inter = pd.DataFrame({
        "time": [0.125, 0.25, 0.5, 0.75, 1],
        "mean": [0.001305, 0.005641, 0.01078, 0.004597, 0.001573],
        "sd": [0.0009829, 0.002269, 0.004183, 0.002685, 0.0005268],
    })

    df_calib_dlc_inter2 = pd.DataFrame({
        "time": [0.25, 0.375, 0.5, 0.75],
        "mean": [0.0045334, 0.0063874, 0.005572, 0.002889],
        "sd": [0.001061, 0.0012735, 0.001736, 0.00073327],
    })

    df_calib_dlc_inter2_ext = pd.DataFrame({
        "time": [0.125, 0.25, 0.375, 0.5, 0.75, 1.0],
        "mean": [0.00105, 0.0045, 0.0064, 0.0056, 0.0029, 0.00096],
        "sd": [0.00098, 0.00106, 0.00127, 0.00174, 0.00073, 0.0005],
    })

    calibrate_on_dlc(batch_dir, yml, df_calib_dlc_inter2_ext, verbose=True, plot=False)
    get_dloops_quantitative_infos(batch_dir, yml, verbose=True)
