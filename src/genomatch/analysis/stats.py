
import os

import numpy as np
import pandas as pd
import yaml

import genomatch.analysis.methods as mtd
import genomatch.utils as utils


def get_dloops_quantitative_infos(
        batch_dir: str,
        verbose: bool = False
):

    # Load simulation identifiers
    params_tsv = os.path.join(batch_dir, 'parameters-space.tsv')
    df = pd.read_csv(params_tsv, sep='\t')
    all_uids = df['uid'].tolist()
    avail_uids = [int(d) for d in os.listdir(batch_dir) if (os.path.isdir(os.path.join(batch_dir, d))) and (d.isdigit())]
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {len(set(all_uids)-set(avail_uids))})")

    # Load YAML configuration
    yaml_file = [f for f in os.listdir(batch_dir) if f.endswith('.yaml')][0]
    with open(os.path.join(batch_dir, yaml_file), 'r', encoding='utf-8') as f:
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

        df_sub_stats.replace([np.inf, -np.inf, float('inf'), 'inf', 0.], np.nan, inplace=True)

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
                "homo_dloop_rate_relative" : round(n_cells_making_homo_dloop / n_cells_making_dloop * 100, 3),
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
    batch_dir = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-06-26-12-07-13/"

    get_dloops_quantitative_infos(batch_dir,  verbose=True)
