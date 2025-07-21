
from __future__ import annotations

import os
from typing import Dict, Any, Tuple
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import genomatch.utils as utils


def plot_metrics_heatmap(
    df: pd.DataFrame,
    output_dir: str,
    metrics: List[str],
    category: str,
    k1: str,
    k2: str = None,
    k3: str = None,
    k3_val: float | int = None,
    aggfunc: str = "mean",
    cmap: str = 'viridis',
):
    """
    Plot heatmaps or line plots for metrics depending on the number of parameters.

    - 1 param: line plot (metric vs k1)
    - 2 params: heatmap (k1 vs k2)
    - 3 params: heatmap (k1 vs k2), sliced by k3 == k3_val
    """
    n = len(metrics)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    axes = np.atleast_1d(axes).flatten()

    if k2 is None:
        title = f"{k1} vs metric for {category}"
    else:
        title = f"{k1} vs {k2} for {category}"
        if k3:
            title += f"\n(filtered by {k3}={k3_val})"

    fig.suptitle(title, fontsize=16)

    for ax, metric in zip(axes, metrics):
        if k2 is None:
            # Line plot
            grouped = df.groupby(k1)[metric].agg(aggfunc)
            ax.plot(grouped.index, grouped.values, marker='o')
            ax.set_xlabel(k1)
            ax.set_ylabel(metric)
            ax.set_title(metric)
        else:
            # Heatmap
            pivot = df.pivot_table(index=k1, columns=k2, values=metric, aggfunc=aggfunc)
            im = ax.imshow(pivot.values, origin='lower', aspect='auto', cmap=cmap)

            ax.set_xticks(np.arange(len(pivot.columns)))
            ax.set_xticklabels(pivot.columns, rotation=90, fontsize=12)
            ax.set_yticks(np.arange(len(pivot.index)))
            ax.set_yticklabels(pivot.index, fontsize=12)
            ax.set_xlabel(k2)
            ax.set_ylabel(k1)
            ax.set_title(metric)

            # Grid lines
            for i in range(len(pivot.columns) + 1):
                ax.axvline(i - 0.5, color='black', linewidth=0.4)
            for j in range(len(pivot.index) + 1):
                ax.axhline(j - 0.5, color='black', linewidth=0.4)

            cb = fig.colorbar(im, ax=ax)
            cb.set_label(metric)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    fname = f"{category}_heatmap"
    if k2:
        fname += f"_{k1}_{k2}"
    else:
        fname += f"_{k1}"
    if k3:
        fname += f"_for_{k3}_{k3_val}"
    fname += ".pdf"

    output_path = os.path.join(output_dir, fname)
    plt.savefig(output_path, bbox_inches='tight')
    print(f"Saved heatmaps to {output_path}")
    plt.close()



def main(
        stats_df_list: List[Tuple[int, pd.DataFrame]],
        n_cells: int,
        donors: List[str],
        changing_params: Dict[str, List[float]],
        output_dir: str,
        df_params: pd.DataFrame,
) -> None:


    df_dloop_output_name = "dloop_summary.tsv"
    df_recomb_output_name = "recomb_summary.tsv"

    # Process each simulation dloop data
    dloop_res = {}
    recomb_res = {}
    for simu, df_stats in stats_df_list:
        s_params = {k: float(df_params[df_params['uid'] == simu][k].iloc[0]) for k in changing_params}
        dloop_res[simu] = {**s_params}
        recomb_res[simu] = {**s_params}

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
            dloop_summary = {
                "n_dloops": n_dloops,
                "n_hom_dloops": n_hom_dloops,
                "n_het_dloops": n_het_dloops,
                "n_cells_making_dloop": n_cells_making_dloop,
                "n_cells_making_hom_dloop": n_cells_making_hom_dloop,
                "n_cells_making_het_dloop": n_cells_making_het_dloop,
                "rate_n_hom_dloops": round(n_hom_dloops / n_dloops * 100, 5),
                "rate_n_het_dloops": round(n_het_dloops / n_dloops * 100, 5),
                "avg_n_dloop_per_cell": round(n_dloops / n_cells, 5),
                "avg_n_dloop_per_cell_norm": round(n_dloops / n_cells_making_dloop, 5),
                "avg_n_hom_dloop_per_cell": round(n_hom_dloops / n_cells, 5),
                "avg_n_hom_dloop_per_cell_norm": round(n_hom_dloops / n_cells_making_dloop, 5),
                "avg_n_het_dloop_per_cell": round(n_het_dloops / n_cells, 5),
                "avg_n_het_dloop_per_cell_norm": round(n_het_dloops / n_cells_making_dloop, 5),
                "rate_cell_making_dloop": round(n_cells_making_dloop / n_cells * 100, 5),
                "rate_cell_making_hom_dloop": round(n_cells_making_hom_dloop / n_cells * 100, 5),
                "rate_cell_making_hom_dloop_norm" : round(n_cells_making_hom_dloop / n_cells_making_dloop * 100, 5),
                "rate_cell_making_het_dloop": round(n_cells_making_het_dloop / n_cells * 100, 5),
                "rate_cell_making_het_dloop_norm": round(n_cells_making_het_dloop / n_cells_making_dloop * 100, 5),
                "avg_dloop_size": round(np.mean(df_dloops.loc["avg_dloop_size", :]), 5),
                "avg_hom_dloop_size": round(np.mean(df_dloops.loc["avg_homologous_dloop_size", :]), 5),
                "avg_het_dloop_size": round(np.mean(df_dloops.loc["avg_heterologous_dloop_size", :]), 5),
                "avg_dloop_stay": round(np.mean(df_dloops.loc["avg_dloop_stay", :]), 5),
                "avg_t_1st_dloop": round(np.mean(df_dloops.loc["t_1st_dloop", :]), 5),
                "avg_t_1st_hom_dloop": round(np.mean(df_dloops.loc["t_1st_homologous_dloop", :]), 5),
                "avg_t_1st_het_dloop": round(np.mean(df_dloops.loc["t_1st_heterologous_dloop", :]), 5),
                "std_n_dloop_per_cell": round(np.std(df_dloops.loc["n_dloops", :].astype(float)), 5),
                "std_n_hom_dloop_per_cell": round(np.std(df_dloops.loc["n_homologous_dloops", :].astype(float)), 5),
                "std_n_het_dloop_per_cell": round(np.std(df_dloops.loc["n_heterologous_dloops", :].astype(float)), 5),
                "std_dloop_size": round(np.std(df_dloops.loc["avg_dloop_size", :].astype(float)), 5),
                "std_hom_dloop_size": round(np.std(df_dloops.loc["avg_homologous_dloop_size", :].astype(float)), 5),
                "std_het_dloop_size": round(np.std(df_dloops.loc["avg_heterologous_dloop_size", :].astype(float)), 5),
                "std_dloop_stay": round(np.std(df_dloops.loc["avg_dloop_stay", :].astype(float)), 5),
                "std_t_1st_dloop": round(np.std(df_dloops.loc["t_1st_dloop", :].astype(float)), 5),
                "std_t_1st_hom_dloop": round(np.std(df_dloops.loc["t_1st_homologous_dloop", :].astype(float)), 5),
                "std_t_1st_het_dloop": round(np.std(df_dloops.loc["t_1st_heterologous_dloop", :].astype(float)), 5),
                "median_n_dloop_per_cell": round(np.nanmedian(df_dloops.loc["n_dloops", :].astype(float)), 5),
                "median_n_hom_dloop_per_cell": round(np.nanmedian(df_dloops.loc["n_homologous_dloops", :].astype(float)), 5),
                "median_n_het_dloop_per_cell": round(np.nanmedian(df_dloops.loc["n_heterologous_dloops", :].astype(float)), 5),
                "median_dloop_size": round(np.nanmedian(df_dloops.loc["avg_dloop_size", :].astype(float)), 5),
                "median_hom_dloop_size": round(np.nanmedian(df_dloops.loc["avg_homologous_dloop_size", :].astype(float)), 5),
                "median_het_dloop_size": round(np.nanmedian(df_dloops.loc["avg_heterologous_dloop_size", :].astype(float)), 5),
                "median_dloop_stay": round(np.nanmedian(df_dloops.loc["avg_dloop_stay", :].astype(float)), 5),
                "median_t_1st_dloop": round(np.nanmedian(df_dloops.loc["t_1st_dloop", :].astype(float)), 5),
                "median_t_1st_hom_dloop": round(np.nanmedian(df_dloops.loc["t_1st_homologous_dloop", :].astype(float)), 5),
                "median_t_1st_het_dloop": round(np.nanmedian(df_dloops.loc["t_1st_heterologous_dloop", :].astype(float)), 5)
            }

            for d in donors:
                n_dloops_on_d = np.sum(df_dloops.loc[f"{d}_n_dloops", :].astype(float))
                cells_making_dloop_on_d = df_dloops.loc[:, df_dloops.loc[f"{d}_n_dloops"].astype(float) > 0].columns.tolist()
                n_cells_making_dloop_on_d = len(cells_making_dloop_on_d)
                dloop_summary[f"{d}_n_dloops"] = np.sum(df_dloops.loc[f"{d}_n_dloops", :])
                dloop_summary[f"{d}_rate_n_dloops"] = round(n_dloops_on_d / n_dloops * 100, 3)
                dloop_summary[f"{d}_rate_cell_making_dloop"] = round(n_cells_making_dloop_on_d / n_cells * 100, 3)
                dloop_summary[f"{d}_rate_cell_making_dloop_norm"] = round(n_cells_making_dloop_on_d / n_cells_making_dloop * 100, 3)
                dloop_summary[f"{d}_avg_dloop_size"] = round(np.mean(df_dloops.loc[f"{d}_avg_dloop_size", :]), 3)
                dloop_summary[f"{d}_avg_t_1st_dloop"] = round(np.mean(df_dloops.loc[f"{d}_t_1st_dloop", :]), 3)
                dloop_summary[f"{d}_std_dloop_size"] = round(np.std(df_dloops.loc[f"{d}_avg_dloop_size", :]), 3)
                dloop_summary[f"{d}_std_t_1st_dloop"] = round(np.std(df_dloops.loc[f"{d}_t_1st_dloop", :]), 3)
                dloop_summary[f"{d}_std_n_dloop_per_cell"] = round(np.std(df_dloops.loc[f"{d}_n_dloops", :]), 3)
                dloop_summary[f"{d}_median_n_dloop_per_cell"] = round(np.nanmedian(df_dloops.loc[f"{d}_n_dloops", :]), 3)
                dloop_summary[f"{d}_median_dloop_size"] = round(np.nanmedian(df_dloops.loc[f"{d}_avg_dloop_size", :]), 3)
                dloop_summary[f"{d}_median_t_1st_dloop"] = round(np.nanmedian(df_dloops.loc[f"{d}_t_1st_dloop", :]), 3)

        else:
            dloop_summary = {}

        dloop_res[simu].update(dloop_summary)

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


                recomb_summary = {
                    "n_recomb": n_cells_do_recomb,
                    "n_recomb_norm": round(n_cells_do_recomb / n_cells_making_dloop * 100, 5),
                    "rate_n_recomb": round(n_cells_do_recomb / n_cells * 100, 5),
                    "rate_n_hom_recomb": round(n_cells_do_hom_recomb / n_cells * 100, 5),
                    "rate_n_hom_recomb_norm": round(n_cells_do_hom_recomb / n_cells_making_dloop * 100, 5),
                    "rate_n_het_recomb": round(n_cells_do_het_recomb / n_cells * 100, 5),
                    "rate_n_het_recomb_norm": round(n_cells_do_het_recomb / n_cells_making_dloop * 100, 5),
                    "avg_t_recomb": round(np.mean(df_recomb.loc["t_recombination", :].astype(float)), 5),
                    "std_t_recomb": round(np.std(df_recomb.loc["t_recombination", :].astype(float)), 5),
                    "median_t_recomb": round(np.nanmedian(df_recomb.loc["t_recombination", :].astype(float)), 5),
                }

                for d in donors:
                    cell_recomb_on_d = df_recomb.loc[:, df_recomb.loc["recomb_donor"] == d].columns.tolist()
                    n_cells_recomb_on_d = len(cell_recomb_on_d)
                    recomb_summary[f"{d}_recomb_rate"] = round(n_cells_recomb_on_d / n_cells * 100, 3)
                    recomb_summary[f"{d}_recomb_rate_norm"] = round(n_cells_recomb_on_d / n_cells_making_dloop * 100, 3)

            else:
                recomb_summary = {}
        else:
            recomb_summary = {}

        recomb_res[simu].update(recomb_summary)

        print(f"[Stats] Processed simulation {simu} ({len(dloop_res)}/{len(stats_df_list)})")

    df_dloop_summary = utils.rank_simulations(
        dloop_res,
        criteria=[
            ("n_dloops", "descending")
        ]
    )

    df_recomb_summary = utils.rank_simulations(
        recomb_res,
        criteria=[
            ("rate_n_recomb", "descending"),
        ]
    )

    # Save results
    df_dloop_full_path = os.path.join(output_dir, df_dloop_output_name)
    df_recomb_full_path = os.path.join(output_dir, df_recomb_output_name)
    df_dloop_summary.to_csv(df_dloop_full_path, sep='\t', index=True)
    df_recomb_summary.to_csv(df_recomb_full_path, sep='\t', index=True)

    # ----------------------
    # Plot heatmaps for dloop metrics
    # ----------------------
    shared_cols = df_dloop_summary.columns.intersection(df_recomb_summary.columns)
    df_all = pd.concat([df_dloop_summary, df_recomb_summary.drop(columns=shared_cols)], axis=1)

    heatmaps_dir = os.path.join(output_dir, "heatmaps")
    os.makedirs(heatmaps_dir, exist_ok=True)
    category_metrics = {
        "N": [c for c in df_all.columns if c.startswith("n_")],
        "Rate": [c for c in df_all.columns if c.startswith("rate_")],
        "Avg": [c for c in df_all.columns if c.startswith("avg_")],
        "Std": [c for c in df_all.columns if c.startswith("std_")],
        "Med": [c for c in df_all.columns if c.startswith("median_")],
        "Size": [c for c in df_all.columns if "size" in c],
        "Time": [c for c in df_all.columns if "_t_" in c],
    }

    for d in donors:
        category_metrics[f"{d}"] = [c for c in df_all.columns if d in c]

    n_params = len(changing_params)
    if n_params > 3:
        print("Cannot plot score fitting results if there are more than 3 parameters of interest.")
    elif n_params == 1:
        k1 = list(changing_params.keys())[0]
        for cat, met in category_metrics.items():
            plot_metrics_heatmap(
                df=df_all,
                output_dir=heatmaps_dir,
                k1=k1,
                metrics=met,
                category=cat,
            )
    elif n_params == 2:
        k1, k2 = list(changing_params.keys())
        for cat, met in category_metrics.items():
            plot_metrics_heatmap(
                df=df_all,
                output_dir=heatmaps_dir,
                k1=k1,
                k2=k2,
                metrics=met,
                category=cat,
            )
    else:
        p = list(changing_params.keys())
        comb = [(p[i], p[j]) for i in range(n_params) for j in range(i + 1, n_params)]
        for k1, k2 in comb:
            k3 = [k for k in p if k not in (k1, k2)][0]
            for k3_val in sorted(df_dloop_summary[k3].unique()):
                for cat, met in category_metrics.items():
                    df_filtered = df_all[df_all[k3] == k3_val]
                    plot_metrics_heatmap(
                        df=df_filtered,
                        output_dir=heatmaps_dir,
                        k1=k1,
                        k2=k2,
                        k3=k3,
                        k3_val=k3_val,
                        metrics=met,
                        category=cat,
                    )