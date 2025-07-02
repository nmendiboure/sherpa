
from __future__ import annotations

import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

import genomatch.utils as utils


def plot_metrics_heatmap(
    df: pd.DataFrame,
    output_dir: str,
    params: List[str],
    metrics: List[str],
    aggfunc: str = "mean",
    cmap: str = 'viridis',
):
    """
    Plot one heatmap per metric, showing how it varies over (x_param, y_param).
    """

    # check number of parameters to combine
    n_params = len(params)
    if n_params > 2:
        comb = [(params[i], params[j]) for i in range(n_params) for j in range(i + 1, n_params)]
    elif n_params < 2:
        raise ValueError("At least two parameters are required for 2D plotting.")
    else:
        comb = [(params[0], params[1])]

    # Prepare grid
    n = len(metrics)
    if n <= 3:
        ncols = n
        nrows = 1
    else:
        ncols = 3
        nrows = int(np.ceil(n / ncols))


    for i_pm, (x_param, y_param) in enumerate(comb):
        # Create figure
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6 * nrows))
        axes = axes.flatten()

        for ax, metric in zip(axes, metrics):
            # Pivot to grid
            pivot = df.pivot_table(
                index=y_param,
                columns=x_param,
                values=metric,
                aggfunc=aggfunc
            )

            # Plot
            im = ax.imshow(
                pivot.values,
                origin='lower',
                aspect='auto',
                cmap=cmap
            )

            for i in range(len(pivot.columns) + 1):
                ax.axvline(i - 0.5, color='black', linewidth=0.4)
            for j in range(len(pivot.index) + 1):
                ax.axhline(j - 0.5, color='black', linewidth=0.4)

            # 6) Axis ticks & labels
            ax.set_xticks(np.arange(len(pivot.columns)))
            ax.set_xticklabels(pivot.columns, rotation=90, fontsize=12)
            ax.set_yticks(np.arange(len(pivot.index)))
            ax.set_yticklabels(pivot.index, fontsize=12)
            ax.set_xlabel(x_param, fontsize=14)
            ax.set_ylabel(y_param, fontsize=14)
            ax.set_title(metric)
            # 7) Colorbar
            cb = fig.colorbar(im, ax=ax)
            cb.set_label(metric)

        fig.tight_layout()


        output_path = os.path.join(output_dir, f"heatmaps_dloop_specs_{x_param}_{y_param}.pdf")
        plt.savefig(output_path, bbox_inches='tight')

        print(f"Saved heatmaps to {output_path}")

        plt.close()



def main(batch_dir: str, metrics_to_plot: List[str], force: bool = True):

    # Load simulation identifiers
    params_tsv = os.path.join(batch_dir, 'parameters-space.tsv')
    df_params = pd.read_csv(params_tsv, sep='\t')
    all_uids = df_params['uid'].tolist()
    avail_uids = [int(d) for d in os.listdir(batch_dir) if (os.path.isdir(os.path.join(batch_dir, d))) and (d.isdigit())]
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {len(set(all_uids)-set(avail_uids))})")

    # prepare output directory
    output_dir = os.path.join(batch_dir, 'stats_analysis')
    os.makedirs(output_dir, exist_ok=True)
    df_output_name = f"summary_metrics_stats.tsv"

    # Load YAML configuration
    yaml_file = [f for f in os.listdir(batch_dir) if f.endswith('.yaml')][0]
    with open(os.path.join(batch_dir, yaml_file), 'r', encoding='utf-8') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    params = cfg['parameters']

    params_of_interest = utils.get_variable_params_from_dict(params)

    # Metadata
    filament_name = cfg["filament"]["name"]

    if os.path.exists(os.path.join(output_dir, df_output_name)) and not force:
        df_dloop_specs = pd.read_csv(os.path.join(output_dir, df_output_name), sep='\t', index_col=0)
        print(f"Results already exist at {os.path.join(output_dir, df_output_name)}. Use --force to overwrite.")
    else:
        print(f"Processing {len(avail_uids)} simulations to get d loops attributes...")

        # Process each simulation dloop data
        res = {}
        for simu in avail_uids:
            s_params = {k: float(df_params[df_params['uid'] == simu][k].iloc[0]) for k in params_of_interest}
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

            print(f"{simu} :: successfully catched dloop data")

        df_dloop_specs = utils.rank_simulations(
            res,
            criteria=[
                ("avg_dloop_size", "descending"),
                ("n_dloops", "descending")
            ]
        )

        # Save results
        rank_path = os.path.join(output_dir, df_output_name)
        df_dloop_specs.to_csv(rank_path, sep='\t', index=True)

    plot_metrics_heatmap(
        df=df_dloop_specs,
        output_dir=output_dir,
        params=list(params_of_interest.keys()),
        metrics=metrics_to_plot
    )


if __name__ == '__main__':
    batch_dir = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-06-26-12-07-13"
    metrics_list = [
        "avg_dloop_size",
        "n_dloops",
        "t_1st_dloop",
        "dloop_rate"
    ]

    main(batch_dir, metrics_list, force=True)
