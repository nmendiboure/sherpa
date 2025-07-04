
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
    metrics: List[str],
    category: str,
    k1: str,
    k2: str,
    k3: str = None,
    k3_val: float | int = None,
    calib_file_path: str = None,
    calib_rank_criteria: str = "z_calib_sum",
    top_n: int = 20,
    aggfunc: str = "mean",
    cmap: str = 'viridis',
):
    """
    Plot one heatmap per metric, showing how it varies over (x_param, y_param).
    """

    # Prepare grid
    n = len(metrics)
    if n <= 3:
        ncols = n
        nrows = 1
    else:
        ncols = 3
        nrows = int(np.ceil(n / ncols))

    # import calibration file if provided
    if calib_file_path and os.path.exists(calib_file_path):
        df_calib = pd.read_csv(calib_file_path, sep='\t', index_col=0)
        df_calib = df_calib.sort_values(by=calib_rank_criteria, ascending=True).iloc[:top_n, :]
        if k3 and k3_val is not None:
            # Filter calibration data by k3 and k3_val if provided
            df_calib = df_calib[df_calib[k3] == k3_val]
            if df_calib.empty:
                print(f"No calibration data found for {k3}={k3_val}. Skipping calibration filtering.")
                df_calib = None
    else:
        # No calibration data provided or file does not exist, so we skip calibration filtering.
        df_calib = None

    # Create figure
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6 * nrows))
    axes = axes.flatten()

    # Global title
    title = f"{k1} vs {k2} for {category.replace("_", " ")} metrics\n"
    if k3:
        title += f"(filtered by {k3}={k3_val})"

    fig.suptitle(title, fontsize=16)

    for ax, metric in zip(axes, metrics):
        # Pivot to grid
        pivot = df.pivot_table(
            index=k1,
            columns=k2,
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
        ax.set_xlabel(k2, fontsize=14)
        ax.set_ylabel(k1, fontsize=14)
        ax.set_title(metric)

        # 7) Adding white circles for top_n calibration points
        if df_calib is not None:
            # fetch (k1, k2) from top_n in the same order/type qthan index/columns of pivot
            coords = df_calib[[k1, k2]]
            for _, row in coords.iterrows():
                if row[k1] in pivot.index and row[k2] in pivot.columns:
                    # imshow: x=col, y=row ;  index are labels, must be converted in indexes (int)
                    x = list(pivot.columns).index(row[k2])
                    y = list(pivot.index).index(row[k1])
                    ax.scatter(x, y, color='white', s=70, marker='o', edgecolor='black', linewidths=1.2, zorder=10)

        # 8) Colorbar
        cb = fig.colorbar(im, ax=ax)
        cb.set_label(metric)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])  # Leave space for the suptitle

    output_path = os.path.join(output_dir, f"{category}_heatmap_{k1}_{k2}_for_{k3}_{k3_val}.pdf")
    plt.savefig(output_path, bbox_inches='tight')

    print(f"Saved heatmaps to {output_path}")

    plt.close()



def main(
        batch_dir: str,
        force: bool = True,
        calibration_file: str = None,
) -> None:

    # Load simulation identifiers
    params_tsv = os.path.join(batch_dir, 'parameters-space.tsv')
    df_params = pd.read_csv(params_tsv, sep='\t')
    all_uids = df_params['uid'].tolist()
    avail_uids = [int(d) for d in os.listdir(batch_dir) if (os.path.isdir(os.path.join(batch_dir, d))) and (d.isdigit())]
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {len(set(all_uids)-set(avail_uids))})")

    # prepare output directory
    output_dir = os.path.join(batch_dir, 'stats_analysis')
    os.makedirs(output_dir, exist_ok=True)
    df_dloop_output_name = "dloop_specs.tsv"
    df_recomb_output_name = "recomb_specs.tsv"

    # Load YAML configuration
    yaml_file = [f for f in os.listdir(batch_dir) if f.endswith('.yaml')][0]
    with open(os.path.join(batch_dir, yaml_file), 'r', encoding='utf-8') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    params = cfg['parameters']

    params_of_interest = utils.get_variable_params_from_dict(params)

    # Metadata
    filament_name = cfg["filament"]["name"]
    donors = [d["name"]  for d in cfg["donors"]]

    df_dloop_exist = os.path.exists(os.path.join(output_dir, df_dloop_output_name))
    df_recomb_exist = os.path.exists(os.path.join(output_dir, df_recomb_output_name))

    if df_dloop_exist and df_recomb_exist and not force:
        df_dloop_specs = pd.read_csv(os.path.join(output_dir, df_dloop_output_name), sep='\t', index_col=0)
        print(f"Results already exist at {os.path.join(output_dir, df_dloop_output_name)}. Use --force to overwrite.")

        df_recomb_specs = pd.read_csv(os.path.join(output_dir, df_recomb_output_name), sep='\t', index_col=0)
        print(f"Results already exist at {os.path.join(output_dir, df_recomb_output_name)}. Use --force to overwrite.")

    else:
        print(f"Processing {len(avail_uids)} simulations to get d loops attributes...")

        # Process each simulation dloop data
        dloop_res = {}
        recomb_res = {}
        for simu in avail_uids:
            s_params = {k: float(df_params[df_params['uid'] == simu][k].iloc[0]) for k in params_of_interest}
            dloop_res[simu] = {**s_params}
            recomb_res[simu] = {**s_params}

            stats_file = os.path.join(batch_dir, str(simu), "records", f'{filament_name}_stats.tsv')
            df_stats = pd.read_csv(stats_file, sep='\t', index_col=0, header=0)
            n_cells = df_stats.shape[1]

            # ----------------
            # Get dloop stats
            # ----------------

            df_dloops = df_stats.loc[[c for c in df_stats.index if "dloop" in c]]
            df_dloops = df_dloops.astype(float)
            df_dloops.replace([np.inf, -np.inf, float('inf'), 'inf', 0.], np.nan, inplace=True)

            cells_making_dloop = df_dloops.loc[:, (df_dloops.loc["n_dloops"].astype(float) > 0)].columns.tolist()
            n_cells_making_dloop = len(cells_making_dloop)
            cells_making_hom_dloop = df_dloops.loc[:, (df_dloops.loc["n_homologous_dloops"].astype(float) > 0)].columns.tolist()
            n_cells_making_hom_dloop = len(cells_making_hom_dloop)
            cells_making_het_dloop = df_dloops.loc[:, (df_dloops.loc["n_heterologous_dloops"].astype(float) > 0)].columns.tolist()
            n_cells_making_het_dloop = len(cells_making_het_dloop)

            n_dloops = np.sum(df_dloops.loc["n_dloops", :])
            n_hom_dloops = np.sum(df_dloops.loc["n_homologous_dloops", :])
            n_het_dloops = np.sum(df_dloops.loc["n_heterologous_dloops", :])

            if n_cells_making_dloop > 0:
                dloop_specs = {
                    "n_dloops": n_dloops,
                    "n_hom_dloops": n_hom_dloops,
                    "n_het_dloops": n_het_dloops,
                    "n_hom_dloops_rate": round(n_hom_dloops / n_dloops * 100, 5),
                    "n_het_dloops_rate": round(n_het_dloops / n_dloops * 100, 5),
                    "n_cells_making_dloop": n_cells_making_dloop,
                    "n_cells_making_hom_dloop": n_cells_making_hom_dloop,
                    "n_cells_making_het_dloop": n_cells_making_het_dloop,
                    "avg_n_dloop_per_cell": round(n_dloops / n_cells, 5),
                    "avg_n_dloop_per_cell_norm": round(n_dloops / n_cells_making_dloop, 5),
                    "avg_n_hom_dloop_per_cell": round(n_hom_dloops / n_cells, 5),
                    "avg_n_hom_dloop_per_cell_norm": round(n_hom_dloops / n_cells_making_dloop, 5),
                    "avg_n_het_dloop_per_cell": round(n_het_dloops / n_cells, 5),
                    "avg_n_het_dloop_per_cell_norm": round(n_het_dloops / n_cells_making_dloop, 5),
                    "cell_making_dloop_rate": round(n_cells_making_dloop / n_cells * 100, 5),
                    "cell_making_hom_dloop_rate": round(n_cells_making_hom_dloop / n_cells * 100, 5),
                    "cell_making_hom_dloop_rate_norm" : round(n_cells_making_hom_dloop / n_cells_making_dloop * 100, 5),
                    "cell_making_het_dloop_rate": round(n_cells_making_het_dloop / n_cells * 100, 5),
                    "cell_making_het_dloop_rate_norm": round(n_cells_making_het_dloop / n_cells_making_dloop * 100, 5),
                    "avg_dloop_size": round(np.mean(df_dloops.loc["avg_dloop_size", :]), 5),
                    "avg_hom_dloop_size": round(np.mean(df_dloops.loc["avg_homologous_dloop_size", :]), 5),
                    "avg_het_dloop_size": round(np.mean(df_dloops.loc["avg_heterologous_dloop_size", :]), 5),
                    "avg_dloop_stay": round(np.mean(df_dloops.loc["avg_dloop_stay", :]), 5),
                    "t_1st_dloop": round(np.mean(df_dloops.loc["t_1st_dloop", :]), 5),
                    "t_1st_hom_dloop": round(np.mean(df_dloops.loc["t_1st_homologous_dloop", :]), 5),
                    "t_1st_het_dloop": round(np.mean(df_dloops.loc["t_1st_heterologous_dloop", :]), 5),
                }

                for d in donors:
                    n_dloops_on_d = np.sum(df_dloops.loc[f"{d}_n_dloops", :].astype(float))
                    cells_making_dloop_on_d = df_dloops.loc[:, df_dloops.loc[f"{d}_n_dloops"].astype(float) > 0].columns.tolist()
                    n_cells_making_dloop_on_d = len(cells_making_dloop_on_d)

                    dloop_specs[f"{d}_n_dloops"] = np.sum(df_dloops.loc[f"{d}_n_dloops", :])
                    dloop_specs[f"{d}_n_dloops_rate"] = round(n_dloops_on_d / n_dloops * 100, 3)
                    dloop_specs[f"{d}_cell_making_dloop_rate"] = round(n_cells_making_dloop_on_d / n_cells * 100, 3)
                    dloop_specs[f"{d}_cell_making_dloop_rate_norm"] = round(n_cells_making_dloop_on_d / n_cells_making_dloop * 100, 3)
                    dloop_specs[f"{d}_avg_dloop_size"] = round(np.mean(df_dloops.loc[f"{d}_avg_dloop_size", :]), 3)


            else:
                dloop_specs = {}

            dloop_res[simu].update(dloop_specs)

            # ----------------
            # Get recombination stats
            # ----------------

            if n_cells_making_dloop != 0:

                df_recomb = df_stats.loc[[c for c in df_stats.index if "recom" in c]]
                df_recomb.replace([np.inf, -np.inf, float('inf'), 'inf', 0.], np.nan, inplace=True)

                if not df_recomb.loc["t_recombination"].astype(float).isnull().all():
                    cells_do_recomb = df_recomb.loc[:, (df_recomb.loc["t_recombination"].astype(float) > 0)].columns.tolist()
                    n_cells_do_recomb = len(cells_do_recomb)
                    cell_do_het_recomb = df_recomb.loc[:, df_recomb.loc["recomb_donor"] == "H"].columns.tolist()
                    n_cells_do_het_recomb = len(cell_do_het_recomb)
                    n_cells_do_hom_recomb = n_cells_do_recomb - n_cells_do_het_recomb


                    recomb_specs = {
                        "n_recomb_rate": round(n_cells_do_recomb / n_cells * 100, 5),
                        "n_recomb_norm": round(n_cells_do_recomb / n_cells_making_dloop * 100, 5),
                        "n_hom_recomb_rate": round(n_cells_do_hom_recomb / n_cells * 100, 5),
                        "n_hom_recomb_rate_norm": round(n_cells_do_hom_recomb / n_cells_making_dloop * 100, 5),
                        "n_het_recomb_rate": round(n_cells_do_het_recomb / n_cells * 100, 5),
                        "n_het_recomb_rate_norm": round(n_cells_do_het_recomb / n_cells_making_dloop * 100, 5),
                        "avg_t_recomb": round(np.mean(df_recomb.loc["t_recombination", :].astype(float)), 5),
                    }

                    for d in donors:
                        cell_recomb_on_d = df_recomb.loc[:, df_recomb.loc["recomb_donor"] == d].columns.tolist()
                        n_cells_recomb_on_d = len(cell_recomb_on_d)
                        recomb_specs[f"{d}_recomb_rate"] = round(n_cells_recomb_on_d / n_cells * 100, 3)
                        recomb_specs[f"{d}_recomb_rate_norm"] = round(n_cells_recomb_on_d / n_cells_making_dloop * 100, 3)

                else:
                    recomb_specs = {}
            else:
                recomb_specs = {}

            recomb_res[simu].update(recomb_specs)

            print(f"Processed simulation {simu} ({len(dloop_res)}/{len(avail_uids)})")

        df_dloop_specs = utils.rank_simulations(
            dloop_res,
            criteria=[
                ("n_dloops", "descending")
            ]
        )

        df_recomb_specs = utils.rank_simulations(
            recomb_res,
            criteria=[
                ("n_recomb_rate", "descending"),
            ]
        )

        # Save results
        df_dloop_full_path = os.path.join(output_dir, df_dloop_output_name)
        df_recomb_full_path = os.path.join(output_dir, df_recomb_output_name)
        df_dloop_specs.to_csv(df_dloop_full_path, sep='\t', index=True)
        df_recomb_specs.to_csv(df_recomb_full_path, sep='\t', index=True)

    # ----------------------
    # Plot heatmaps
    # ----------------------

    heatmaps_dir = os.path.join(output_dir, "heatmaps")
    os.makedirs(heatmaps_dir, exist_ok=True)
    category_metrics = {
        "dloop_count": ["n_dloops", "n_hom_dloops", "n_het_dloops", "n_hom_dloops_rate", "n_het_dloops_rate", "n_cells_making_dloop", "n_cells_making_hom_dloop", "n_cells_making_het_dloop"],
        "avg_dloop_per_cell": ["avg_n_dloop_per_cell", "avg_n_dloop_per_cell_norm", "avg_n_hom_dloop_per_cell", "avg_n_hom_dloop_per_cell_norm", "avg_n_het_dloop_per_cell", "avg_n_het_dloop_per_cell_norm"],
        "cell_making_dloop_rate": ["cell_making_dloop_rate", "cell_making_hom_dloop_rate", "cell_making_hom_dloop_rate_norm", "cell_making_het_dloop_rate", "cell_making_het_dloop_rate_norm"],
        "dloop_size": ["avg_dloop_size", "avg_hom_dloop_size", "avg_het_dloop_size"],
        "dloop_time": ["avg_dloop_stay", "t_1st_dloop", "t_1st_hom_dloop", "t_1st_het_dloop"]
    }

    n_params = len(params_of_interest)
    if n_params > 3:
        print("Cannot plot z_score fitting results if there are more than 3 parameters of interest"
              "cause of too many combinations to compute.")

    elif n_params < 2:
        print("Not enough parameters of interest to plot z_score fitting results.")

    else:
        if n_params == 2:
            k1, k2 = list(params_of_interest.keys())
            for cat, met in category_metrics.items():
                plot_metrics_heatmap(
                    df=df_dloop_specs,
                    output_dir=heatmaps_dir,
                    calib_file_path=calibration_file,
                    k1=k1,
                    k2=k2,
                    metrics=met,
                    category=cat,
                )

        else:
            p = list(params_of_interest.keys())
            comb = [(p[i], p[j]) for i in range(n_params) for j in range(i + 1, n_params)]
            for k1, k2 in comb:
                k3 = [k for k in p if k not in (k1, k2)][0] if n_params == 3 else None
                for k3_val in sorted(df_dloop_specs[k3].unique()):
                    for cat, met in category_metrics.items():
                        plot_metrics_heatmap(
                            df=df_dloop_specs,
                            output_dir=heatmaps_dir,
                            calib_file_path=calibration_file,
                            k1=k1,
                            k2=k2,
                            k3=k3,
                            k3_val=k3_val,
                            metrics=met,
                            category=cat,
                        )


if __name__ == '__main__':
    root_dir = "/mnt/ssd1to/projects/genomatch-data/IFB/2025-06-26-12-07-13"
    donor_name = "lys2"

    main(
        batch_dir=root_dir,
        force=False,
        calibration_file=os.path.join(root_dir, "dlc_calibration", f"dlc_calibration_{donor_name}_z_scores.tsv")
    )
