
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
    plot_format: str = 'pdf'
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
    fname += '.' + plot_format

    output_path = os.path.join(output_dir, fname)
    plt.savefig(output_path, bbox_inches='tight')
    print(f"Saved heatmaps to {output_path}")
    plt.close()



def main(
        stats_df_list: List[Tuple[int, pd.DataFrame, pd.DataFrame]],
        n_cells: int,
        donors: List[str],
        changing_params: Dict[str, List[float]],
        output_dir: str,
        df_params: pd.DataFrame,
        plot_format: str
) -> None:


    df_dloop_output_name = "dloop_summary.tsv"
    df_recomb_output_name = "recomb_summary.tsv"

    # Process each simulation dloop data
    dloop_res = {}
    recomb_res = {}
    for simu, df_stats, df_dloops_details in stats_df_list:
        s_params = {k: float(df_params[df_params['uid'] == simu][k].iloc[0]) for k in changing_params}
        dloop_res[simu] = {**s_params}
        recomb_res[simu] = {**s_params}

        # ----------------
        # Get dloop stats
        # ----------------

        df_dloops_aggr = df_stats.loc[[c for c in df_stats.index if "dloop" in c]]
        df_dloops_aggr = df_dloops_aggr.astype(float)
        df_dloops_aggr.replace([np.inf, -np.inf, float('inf'), 'inf', 0.], np.nan, inplace=True)

        cells_making_dloop = df_dloops_aggr.loc[:, (df_dloops_aggr.loc["n_dloops"].astype(float) > 0)].columns.tolist()
        cells_making_hom_dloop = df_dloops_aggr.loc[:, (df_dloops_aggr.loc["n_homologous_dloops"].astype(float) > 0)].columns.tolist()
        cells_making_het_dloop = df_dloops_aggr.loc[:, (df_dloops_aggr.loc["n_heterologous_dloops"].astype(float) > 0)].columns.tolist()

        df_dloops_details_hom = df_dloops_details.loc[df_dloops_details['donor'] != 'H']
        df_dloops_details_het = df_dloops_details.loc[df_dloops_details['donor'] == 'H']

        n_cells_making_dloop = len(cells_making_dloop)

        if n_cells_making_dloop > 0:
            # Quantities
            n_cells_making_hom_dloop = len(cells_making_hom_dloop)
            n_cells_making_het_dloop = len(cells_making_het_dloop)
            n_dloops = np.sum( df_dloops_aggr.loc["n_dloops", :])
            n_hom_dloops = np.sum( df_dloops_aggr.loc["n_homologous_dloops", :])
            n_het_dloops = np.sum( df_dloops_aggr.loc["n_heterologous_dloops", :])

            # Rates

            rate_n_hom_dloops = n_hom_dloops / n_dloops * 100 if n_dloops > 0 else 0
            rate_n_het_dloops = n_het_dloops / n_dloops * 100 if n_dloops > 0 else 0
            rate_cell_making_dloop = n_cells_making_dloop / n_cells * 100 if n_cells > 0 else 0
            rate_cell_making_hom_dloop = n_cells_making_hom_dloop / n_cells * 100 if n_cells > 0 else 0
            rate_cell_making_het_dloop = n_cells_making_het_dloop / n_cells * 100 if n_cells > 0 else 0

            # Averages
            avg_dloop_size = np.nanmean(df_dloops_details['size'])
            avg_hom_dloop_size = np.nanmean(df_dloops_details_hom['size'])
            avg_het_dloop_size = np.nan
            avg_dloop_stay = np.nanmean(df_dloops_details['period'])
            avg_t_1st_dloop = np.nanmean(df_dloops_aggr.loc['t_1st_dloop', :])
            avg_t_1st_hom_dloop = np.nanmean(df_dloops_aggr.loc['t_1st_homologous_dloop', :])
            avg_t_1st_het_dloop =  np.nan
            if n_cells_making_het_dloop > 0:
                avg_het_dloop_size = np.nanmean(df_dloops_details_het['size'])
                avg_t_1st_het_dloop = np.nanmean(df_dloops_aggr.loc['t_1st_heterologous_dloop', :])


            # Average dloop per cell
            avg_n_dloop_per_cell = n_dloops / n_cells
            avg_n_hom_dloop_per_cell = n_hom_dloops / n_cells
            avg_n_het_dloop_per_cell = n_het_dloops / n_cells

            # Standard Deviations
            std_n_dloop_per_cell = np.nanstd(df_dloops_aggr.loc["n_dloops", :])
            std_n_hom_dloop_per_cell = np.nanstd(df_dloops_aggr.loc["n_homologous_dloops", :])
            std_n_het_dloop_per_cell = np.nan
            std_dloop_size = np.nanstd(df_dloops_details['size'])
            std_hom_dloop_size = np.nanstd(df_dloops_details_hom['size'])
            std_het_dloop_size =  np.nan
            std_dloop_stay = np.nanstd(df_dloops_details['period'])
            std_t_1st_dloop = np.nanstd(df_dloops_aggr.loc['t_1st_dloop', :])
            std_t_1st_hom_dloop = np.nanstd(df_dloops_aggr.loc['t_1st_homologous_dloop', :])
            std_t_1st_het_dloop = np.nan

            if n_cells_making_het_dloop > 0:
                std_n_het_dloop_per_cell = np.nanstd(df_dloops_aggr.loc["n_heterologous_dloops", :])
                std_het_dloop_size = np.nanstd(df_dloops_details_het['size'])
                std_t_1st_het_dloop = np.nanstd(df_dloops_aggr.loc['t_1st_heterologous_dloop', :])

            # Medians
            median_n_dloop_per_cell = np.nanmedian(df_dloops_aggr.loc["n_dloops", :])
            median_n_hom_dloop_per_cell = np.nanmedian(df_dloops_aggr.loc["n_homologous_dloops", :])
            median_n_het_dloop_per_cell = np.nan
            median_dloop_size = np.nanmedian(df_dloops_details['size'])
            median_hom_dloop_size = np.nanmedian(df_dloops_details_hom['size'])
            median_het_dloop_size = np.nan
            median_dloop_stay = np.nanmedian(df_dloops_details['period'])
            median_t_1st_dloop = np.nanmedian(df_dloops_aggr.loc['t_1st_dloop', :])
            median_t_1st_hom_dloop = np.nanmedian(df_dloops_aggr.loc['t_1st_homologous_dloop', :])
            median_t_1st_het_dloop = np.nan

            if n_cells_making_het_dloop > 0:
                median_n_het_dloop_per_cell = np.nanmedian(df_dloops_aggr.loc["n_heterologous_dloops", :])
                median_het_dloop_size = np.nanmedian(df_dloops_details_het['size'])
                median_t_1st_het_dloop = np.nanmedian(df_dloops_aggr.loc['t_1st_heterologous_dloop', :])


            dloop_summary = {
                "n_dloops":                         n_dloops,
                "n_hom_dloops":                     n_hom_dloops,
                "n_het_dloops":                     n_het_dloops,
                "n_cells_making_dloop":             n_cells_making_dloop,
                "n_cells_making_hom_dloop":         n_cells_making_hom_dloop,
                "n_cells_making_het_dloop":         n_cells_making_het_dloop,
                "rate_n_hom_dloops":                rate_n_hom_dloops,
                "rate_n_het_dloops":                rate_n_het_dloops,
                "avg_n_dloop_per_cell":             avg_n_dloop_per_cell,
                "avg_n_hom_dloop_per_cell":         avg_n_hom_dloop_per_cell,
                "avg_n_het_dloop_per_cell":         avg_n_het_dloop_per_cell,
                "rate_cell_making_dloop":           rate_cell_making_dloop,
                "rate_cell_making_hom_dloop":       rate_cell_making_hom_dloop,
                "rate_cell_making_het_dloop":       rate_cell_making_het_dloop,
                "avg_dloop_size":                   avg_dloop_size,
                "avg_hom_dloop_size":               avg_hom_dloop_size,
                "avg_het_dloop_size":               avg_het_dloop_size,
                "avg_dloop_stay":                   avg_dloop_stay,
                "avg_t_1st_dloop":                  avg_t_1st_dloop,
                "avg_t_1st_hom_dloop":              avg_t_1st_hom_dloop,
                "avg_t_1st_het_dloop":              avg_t_1st_het_dloop,
                "std_n_dloop_per_cell":             std_n_dloop_per_cell,
                "std_n_hom_dloop_per_cell":         std_n_hom_dloop_per_cell,
                "std_n_het_dloop_per_cell":         std_n_het_dloop_per_cell,
                "std_dloop_size":                   std_dloop_size,
                "std_hom_dloop_size":               std_hom_dloop_size,
                "std_het_dloop_size":               std_het_dloop_size,
                "std_dloop_stay":                   std_dloop_stay,
                "std_t_1st_dloop":                  std_t_1st_dloop,
                "std_t_1st_hom_dloop":              std_t_1st_hom_dloop,
                "std_t_1st_het_dloop":              std_t_1st_het_dloop,
                "median_n_dloop_per_cell":          median_n_dloop_per_cell,
                "median_n_hom_dloop_per_cell":      median_n_hom_dloop_per_cell,
                "median_n_het_dloop_per_cell":      median_n_het_dloop_per_cell,
                "median_dloop_size":                median_dloop_size,
                "median_hom_dloop_size":            median_hom_dloop_size,
                "median_het_dloop_size":            median_het_dloop_size,
                "median_dloop_stay":                median_dloop_stay,
                "median_t_1st_dloop":               median_t_1st_dloop,
                "median_t_1st_hom_dloop":           median_t_1st_hom_dloop,
                "median_t_1st_het_dloop":           median_t_1st_het_dloop,
            }

            for d in donors:
                sub_df = df_dloops_details.loc[df_dloops_details['donor'] == d]
                cells_making_dloop_on_d = df_dloops_aggr.loc[:, df_dloops_aggr.loc[f"{d}_n_dloops", :].astype(float) > 0].columns.tolist()

                # Quantities
                n_dloops_on_d = np.sum(df_dloops_aggr.loc[f"{d}_n_dloops", :].astype(float))
                n_cells_making_dloop_on_d = len(cells_making_dloop_on_d)

                # Rates
                d_rate_n_dloops =             n_dloops_on_d / n_dloops * 100
                d_rate_cell_making_dloop =    n_cells_making_dloop_on_d / n_cells * 100

                # Averages
                d_avg_dloop_size =              np.nanmean(sub_df['size'])
                d_avg_t_1st_dloop =             np.nanmean(df_dloops_aggr.loc[f"{d}_t_1st_dloop", :].astype(float))

                # Standard Deviations
                d_std_dloop_size =              np.nanstd(sub_df['size'])
                d_std_t_1st_dloop =             np.nanstd(df_dloops_aggr.loc[f"{d}_t_1st_dloop", :].astype(float))

                # Medians
                d_median_dloop_size =           np.nanmedian(sub_df['size'])
                d_median_t_1st_dloop =          np.nanmedian(df_dloops_aggr.loc[f"{d}_t_1st_dloop", :].astype(float))


                dloop_summary[f"{d}_n_dloops"] =                    n_dloops_on_d
                dloop_summary[f"{d}_rate_n_dloops"] =               d_rate_n_dloops
                dloop_summary[f"{d}_rate_cell_making_dloop"] =      d_rate_cell_making_dloop
                dloop_summary[f"{d}_avg_dloop_size"] =              d_avg_dloop_size
                dloop_summary[f"{d}_avg_t_1st_dloop"] =             d_avg_t_1st_dloop
                dloop_summary[f"{d}_std_dloop_size"] =              d_std_dloop_size
                dloop_summary[f"{d}_std_t_1st_dloop"] =             d_std_t_1st_dloop
                dloop_summary[f"{d}_median_dloop_size"] =           d_median_dloop_size
                dloop_summary[f"{d}_median_t_1st_dloop"] =          d_median_t_1st_dloop

                for k, v in dloop_summary.items():
                    if isinstance(v, float):
                        dloop_summary[k] = round(v, 5)

        else:
            dloop_summary = {}

        dloop_res[simu].update(dloop_summary)

        # ----------------
        # Get recombination stats
        # ----------------

        if n_cells_making_dloop != 0:

            df_recomb_aggr = df_stats.loc[[c for c in df_stats.index if "recom" in c]]
            df_recomb_aggr.replace([np.inf, -np.inf, float('inf'), 'inf', 0.], np.nan, inplace=True)

            if not df_recomb_aggr.loc["t_recombination"].astype(float).isnull().all():
                cells_do_recomb = df_recomb_aggr.loc[:, (df_recomb_aggr.loc["t_recombination"].astype(float) > 0)].columns.tolist()
                n_cells_do_recomb = len(cells_do_recomb)
                cell_do_het_recomb = df_recomb_aggr.loc[:, df_recomb_aggr.loc["recomb_donor"] == "H"].columns.tolist()
                n_cells_do_het_recomb = len(cell_do_het_recomb)
                n_cells_do_hom_recomb = n_cells_do_recomb - n_cells_do_het_recomb

                recomb_summary = {
                    "n_recomb": n_cells_do_recomb,
                    "rate_n_recomb": round(n_cells_do_recomb / n_cells * 100, 5),
                    "rate_n_hom_recomb": round(n_cells_do_hom_recomb / n_cells * 100, 5),
                    "rate_n_het_recomb": round(n_cells_do_het_recomb / n_cells * 100, 5),
                    "avg_t_recomb": round(np.mean(df_recomb_aggr.loc["t_recombination", :].astype(float)), 5),
                    "std_t_recomb": round(np.std(df_recomb_aggr.loc["t_recombination", :].astype(float)), 5),
                    "median_t_recomb": round(np.nanmedian(df_recomb_aggr.loc["t_recombination", :].astype(float)), 5),
                }

                for d in donors:
                    cell_recomb_on_d = df_recomb_aggr.loc[:, df_recomb_aggr.loc["recomb_donor"] == d].columns.tolist()
                    n_cells_recomb_on_d = len(cell_recomb_on_d)
                    recomb_summary[f"{d}_recomb_rate"] = round(n_cells_recomb_on_d / n_cells * 100, 3)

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
        "Time": [c for c in df_all.columns if "_t_" in c or "stay" in c],
        "Recomb": [c for c in df_all.columns if "recomb" in c]
    }

    for d in donors:
        category_metrics[f"{d}"] = [c for c in df_all.columns if d in c]

    n_params = len(changing_params)
    param_keys = list(changing_params.keys())

    if n_params > 5:
        print("Cannot plot score fitting results with more than 5 parameters due to combinatorial complexity.")

    else:
        from itertools import combinations, product

        def get_param_combos(n_total, n_fixed):
            varying_combos = list(combinations(range(n_total), 2))
            result = []
            for i1, i2 in varying_combos:
                fixed_idxs = [i for i in range(n_total) if i not in (i1, i2)]
                if len(fixed_idxs) < n_fixed:
                    continue
                fixed_sets = list(combinations(fixed_idxs, n_fixed))
                for fixed_set in fixed_sets:
                    result.append(((i1, i2), fixed_set))
            return result

        if n_params == 1:
            k1 = param_keys[0]
            for cat, met in category_metrics.items():
                plot_metrics_heatmap(
                    df=df_all,
                    output_dir=heatmaps_dir,
                    k1=k1,
                    metrics=met,
                    category=cat,
                    plot_format=plot_format
                )

        elif n_params == 2:
            k1, k2 = param_keys
            for cat, met in category_metrics.items():
                plot_metrics_heatmap(
                    df=df_all,
                    output_dir=heatmaps_dir,
                    k1=k1,
                    k2=k2,
                    metrics=met,
                    category=cat,
                    plot_format=plot_format
                )

        else:
            n_fixed = n_params - 2
            combos = get_param_combos(n_params, n_fixed)

            for (i1, i2), fixed_idxs in combos:
                k1, k2 = param_keys[i1], param_keys[i2]
                fixed_keys = [param_keys[i] for i in fixed_idxs]
                fixed_vals_combos = product(*[sorted(df_all[k].unique()) for k in fixed_keys])

                for fixed_vals in fixed_vals_combos:
                    df_filtered = df_all.copy()
                    fname_part = ""
                    for k_fixed, v_fixed in zip(fixed_keys, fixed_vals):
                        df_filtered = df_filtered[df_filtered[k_fixed] == v_fixed]
                        fname_part += f"_for_{k_fixed}_{v_fixed}"

                    if df_filtered.empty:
                        continue

                    for cat, met in category_metrics.items():
                        plot_metrics_heatmap(
                            df=df_filtered,
                            output_dir=heatmaps_dir,
                            k1=k1,
                            k2=k2,
                            metrics=met,
                            category=cat + fname_part,
                            plot_format=plot_format
                        )