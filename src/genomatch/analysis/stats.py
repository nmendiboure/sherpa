
from __future__ import annotations

import os
from typing import Dict,  Tuple
from typing import List
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from tqdm import tqdm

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
    # Filter by k3 if needed
    if k3 and k3_val is not None:
        df = df[df[k3] == k3_val]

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
            # Line plot (1D)
            grouped = df.groupby(k1)[metric].agg(aggfunc)
            ax.plot(grouped.index, grouped.values, marker='o')
            ax.set_xlabel(k1)
            ax.set_ylabel(metric)
            ax.set_title(metric)
        else:
            # Heatmap (2D)
            pivot = df.pivot_table(index=k1, columns=k2, values=metric, aggfunc=aggfunc)

            if pivot.shape[0] < 2 or pivot.shape[1] < 2:
                ax.text(0.5, 0.5, "Insufficient data for heatmap",
                        ha='center', va='center', fontsize=12, transform=ax.transAxes)
                ax.set_title(metric)
                ax.axis('off')
                continue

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

    # Adjust layout
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # Construct output filename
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
    plt.close()


def process_single_stats(
    simu_data: Tuple[int, pd.DataFrame, pd.DataFrame],
    df_params: pd.DataFrame,
    changing_params: Dict[str, List[float]],
    donors: List[str],
    n_cells: int
) -> Tuple[int, dict, dict]:
    simu, df_stats, df_dloops_details = simu_data

    s_params = {k: float(df_params[df_params['uid'] == simu][k].iloc[0]) for k in changing_params}
    dloop_res = {**s_params}
    recomb_res = {**s_params}

    # ----------------
    # Get dloop stats
    # ----------------

    df_dloops_aggr = df_stats.loc[[c for c in df_stats.index if "dloop" in c]]
    df_dloops_aggr = df_dloops_aggr.astype(float)
    df_dloops_aggr.replace([np.inf, -np.inf, float('inf'), 'inf', 0.], np.nan, inplace=True)

    cells_making_dloop = df_dloops_aggr.loc[:, (df_dloops_aggr.loc["n_dloops"].astype(float) > 0)].columns.tolist()
    cells_making_homologous_dloop = df_dloops_aggr.loc[:,
                             (df_dloops_aggr.loc["n_homologous_dloops"].astype(float) > 0)].columns.tolist()
    cells_making_heterologous_dloop = df_dloops_aggr.loc[:,
                             (df_dloops_aggr.loc["n_heterologous_dloops"].astype(float) > 0)].columns.tolist()

    df_dloops_details_hom = df_dloops_details.loc[df_dloops_details['donor'] != 'H']
    df_dloops_details_het = df_dloops_details.loc[df_dloops_details['donor'] == 'H']

    n_cells_making_dloop = len(cells_making_dloop)

    if n_cells_making_dloop > 0:
        # Quantities
        n_cells_making_homologous_dloop = len(cells_making_homologous_dloop)
        n_cells_making_heterologous_dloop = len(cells_making_heterologous_dloop)
        n_dloops = np.sum(df_dloops_aggr.loc["n_dloops", :])
        n_homologous_dloops = np.sum(df_dloops_aggr.loc["n_homologous_dloops", :])
        n_heterologous_dloops = np.sum(df_dloops_aggr.loc["n_heterologous_dloops", :])

        # Rates

        rate_n_homologous_dloops = n_homologous_dloops / n_dloops * 100 if n_dloops > 0 else 0
        rate_n_heterologous_dloops = n_heterologous_dloops / n_dloops * 100 if n_dloops > 0 else 0
        rate_cell_making_dloop = n_cells_making_dloop / n_cells * 100 if n_cells > 0 else 0
        rate_cell_making_homologous_dloop = n_cells_making_homologous_dloop / n_cells * 100 if n_cells > 0 else 0
        rate_cell_making_heterologous_dloop = n_cells_making_heterologous_dloop / n_cells * 100 if n_cells > 0 else 0

        # Averages
        avg_dloop_size = np.nanmean(df_dloops_details['size'])
        avg_homologous_dloop_size = np.nanmean(df_dloops_details_hom['size'])
        avg_heterologous_dloop_size = np.nan
        avg_dloop_stay = np.nanmean(df_dloops_details['period'])
        avg_t_1st_dloop = np.nanmean(df_dloops_aggr.loc['t_1st_dloop', :])
        avg_t_1st_homologous_dloop = np.nanmean(df_dloops_aggr.loc['t_1st_homologous_dloop', :])
        avg_t_1st_heterologous_dloop = np.nan
        if n_cells_making_heterologous_dloop > 0:
            avg_heterologous_dloop_size = np.nanmean(df_dloops_details_het['size'])
            avg_t_1st_heterologous_dloop = np.nanmean(df_dloops_aggr.loc['t_1st_heterologous_dloop', :])

        # Average dloop per cell
        avg_n_dloop_per_cell = n_dloops / n_cells
        avg_n_homologous_dloop_per_cell = n_homologous_dloops / n_cells
        avg_n_heterologous_dloop_per_cell = n_heterologous_dloops / n_cells

        # Standard Deviations
        std_n_dloop_per_cell = np.nanstd(df_dloops_aggr.loc["n_dloops", :])
        std_n_homologous_dloop_per_cell = np.nanstd(df_dloops_aggr.loc["n_homologous_dloops", :])
        std_n_heterologous_dloop_per_cell = np.nan
        std_dloop_size = np.nanstd(df_dloops_details['size'])
        std_homologous_dloop_size = np.nanstd(df_dloops_details_hom['size'])
        std_heterologous_dloop_size = np.nan
        std_dloop_stay = np.nanstd(df_dloops_details['period'])
        std_t_1st_dloop = np.nanstd(df_dloops_aggr.loc['t_1st_dloop', :])
        std_t_1st_homologous_dloop = np.nanstd(df_dloops_aggr.loc['t_1st_homologous_dloop', :])
        std_t_1st_heterologous_dloop = np.nan

        if n_cells_making_heterologous_dloop > 0:
            std_n_heterologous_dloop_per_cell = np.nanstd(df_dloops_aggr.loc["n_heterologous_dloops", :])
            std_heterologous_dloop_size = np.nanstd(df_dloops_details_het['size'])
            std_t_1st_heterologous_dloop = np.nanstd(df_dloops_aggr.loc['t_1st_heterologous_dloop', :])

        # Medians
        median_n_dloop_per_cell = np.nanmedian(df_dloops_aggr.loc["n_dloops", :])
        median_n_homologous_dloop_per_cell = np.nanmedian(df_dloops_aggr.loc["n_homologous_dloops", :])
        median_n_heterologous_dloop_per_cell = np.nan
        median_dloop_size = np.nanmedian(df_dloops_details['size'])
        median_homologous_dloop_size = np.nanmedian(df_dloops_details_hom['size'])
        median_heterologous_dloop_size = np.nan
        median_dloop_stay = np.nanmedian(df_dloops_details['period'])
        median_t_1st_dloop = np.nanmedian(df_dloops_aggr.loc['t_1st_dloop', :])
        median_t_1st_homologous_dloop = np.nanmedian(df_dloops_aggr.loc['t_1st_homologous_dloop', :])
        median_t_1st_heterologous_dloop = np.nan

        if n_cells_making_heterologous_dloop > 0:
            median_n_heterologous_dloop_per_cell = np.nanmedian(df_dloops_aggr.loc["n_heterologous_dloops", :])
            median_heterologous_dloop_size = np.nanmedian(df_dloops_details_het['size'])
            median_t_1st_heterologous_dloop = np.nanmedian(df_dloops_aggr.loc['t_1st_heterologous_dloop', :])

        dloop_summary = {
            "n_dloops": n_dloops,
            "n_homologous_dloops": n_homologous_dloops,
            "n_heterologous_dloops": n_heterologous_dloops,
            "n_cells_making_dloop": n_cells_making_dloop,
            "n_cells_making_homologous_dloop": n_cells_making_homologous_dloop,
            "n_cells_making_heterologous_dloop": n_cells_making_heterologous_dloop,
            "rate_n_homologous_dloops": rate_n_homologous_dloops,
            "rate_n_heterologous_dloops": rate_n_heterologous_dloops,
            "avg_n_dloop_per_cell": avg_n_dloop_per_cell,
            "avg_n_homologous_dloop_per_cell": avg_n_homologous_dloop_per_cell,
            "avg_n_heterologous_dloop_per_cell": avg_n_heterologous_dloop_per_cell,
            "rate_cell_making_dloop": rate_cell_making_dloop,
            "rate_cell_making_homologous_dloop": rate_cell_making_homologous_dloop,
            "rate_cell_making_heterologous_dloop": rate_cell_making_heterologous_dloop,
            "avg_dloop_size": avg_dloop_size,
            "avg_homologous_dloop_size": avg_homologous_dloop_size,
            "avg_heterologous_dloop_size": avg_heterologous_dloop_size,
            "avg_dloop_stay": avg_dloop_stay,
            "avg_t_1st_dloop": avg_t_1st_dloop,
            "avg_t_1st_homologous_dloop": avg_t_1st_homologous_dloop,
            "avg_t_1st_heterologous_dloop": avg_t_1st_heterologous_dloop,
            "std_n_dloop_per_cell": std_n_dloop_per_cell,
            "std_n_homologous_dloop_per_cell": std_n_homologous_dloop_per_cell,
            "std_n_heterologous_dloop_per_cell": std_n_heterologous_dloop_per_cell,
            "std_dloop_size": std_dloop_size,
            "std_homologous_dloop_size": std_homologous_dloop_size,
            "std_heterologous_dloop_size": std_heterologous_dloop_size,
            "std_dloop_stay": std_dloop_stay,
            "std_t_1st_dloop": std_t_1st_dloop,
            "std_t_1st_homologous_dloop": std_t_1st_homologous_dloop,
            "std_t_1st_heterologous_dloop": std_t_1st_heterologous_dloop,
            "median_n_dloop_per_cell": median_n_dloop_per_cell,
            "median_n_homologous_dloop_per_cell": median_n_homologous_dloop_per_cell,
            "median_n_heterologous_dloop_per_cell": median_n_heterologous_dloop_per_cell,
            "median_dloop_size": median_dloop_size,
            "median_homologous_dloop_size": median_homologous_dloop_size,
            "median_heterologous_dloop_size": median_heterologous_dloop_size,
            "median_dloop_stay": median_dloop_stay,
            "median_t_1st_dloop": median_t_1st_dloop,
            "median_t_1st_homologous_dloop": median_t_1st_homologous_dloop,
            "median_t_1st_heterologous_dloop": median_t_1st_heterologous_dloop,
        }

        for d in donors:
            sub_df = df_dloops_details.loc[df_dloops_details['donor'] == d]
            cells_making_dloop_on_d = df_dloops_aggr.loc[:,
                                      df_dloops_aggr.loc[f"{d}_n_dloops", :].astype(float) > 0].columns.tolist()

            # Quantities
            n_dloops_on_d = np.sum(df_dloops_aggr.loc[f"{d}_n_dloops", :].astype(float))
            n_cells_making_dloop_on_d = len(cells_making_dloop_on_d)

            # Rates
            d_rate_n_dloops = n_dloops_on_d / n_dloops * 100
            d_rate_cell_making_dloop = n_cells_making_dloop_on_d / n_cells * 100

            # Averages
            d_avg_dloop_size = np.nanmean(sub_df['size'])
            d_avg_t_1st_dloop = np.nanmean(df_dloops_aggr.loc[f"{d}_t_1st_dloop", :].astype(float))

            # Standard Deviations
            d_std_dloop_size = np.nanstd(sub_df['size'])
            d_std_t_1st_dloop = np.nanstd(df_dloops_aggr.loc[f"{d}_t_1st_dloop", :].astype(float))

            # Medians
            d_median_dloop_size = np.nanmedian(sub_df['size'])
            d_median_t_1st_dloop = np.nanmedian(df_dloops_aggr.loc[f"{d}_t_1st_dloop", :].astype(float))

            dloop_summary[f"{d}_n_dloops"] = n_dloops_on_d
            dloop_summary[f"{d}_rate_n_dloops"] = d_rate_n_dloops
            dloop_summary[f"{d}_rate_cell_making_dloop"] = d_rate_cell_making_dloop
            dloop_summary[f"avg_{d}_dloop_size"] = d_avg_dloop_size
            dloop_summary[f"avg_{d}_t_1st_dloop"] = d_avg_t_1st_dloop
            dloop_summary[f"std_{d}_dloop_size"] = d_std_dloop_size
            dloop_summary[f"std_{d}_t_1st_dloop"] = d_std_t_1st_dloop
            dloop_summary[f"median_{d}_dloop_size"] = d_median_dloop_size
            dloop_summary[f"median_{d}_t_1st_dloop"] = d_median_t_1st_dloop

            dloop_res.update({k: round(v, 5) if isinstance(v, float) else v for k, v in dloop_summary.items()})

    else:
        dloop_res.update({})

    # ----------------
    # Get recombination stats
    # ----------------

    recomb_summary = {}
    if n_cells_making_dloop != 0:
        df_recomb_aggr = df_stats.loc[[c for c in df_stats.index if "recom" in c]]
        df_recomb_aggr.replace([np.inf, -np.inf, float('inf'), 'inf', 0.], np.nan, inplace=True)

        if not df_recomb_aggr.loc["t_recombination"].astype(float).isnull().all():
            cells_do_recomb = df_recomb_aggr.loc[:,
                              (df_recomb_aggr.loc["t_recombination"].astype(float) > 0)].columns.tolist()
            n_cells_do_recomb = len(cells_do_recomb)
            cell_do_heterologous_recomb = df_recomb_aggr.loc[:, df_recomb_aggr.loc["recomb_donor"] == "H"].columns.tolist()
            n_cells_do_heterologous_recomb = len(cell_do_heterologous_recomb)
            n_cells_do_homologous_recomb = n_cells_do_recomb - n_cells_do_heterologous_recomb

            recomb_summary = {
                "n_recomb": n_cells_do_recomb,
                "rate_n_recomb": n_cells_do_recomb / n_cells * 100,
                "rate_n_homologous_recomb": n_cells_do_homologous_recomb / n_cells * 100,
                "rate_n_heterologous_recomb": n_cells_do_heterologous_recomb / n_cells * 100,
                "avg_t_recomb": np.mean(df_recomb_aggr.loc["t_recombination", :].astype(float)),
                "std_t_recomb": np.std(df_recomb_aggr.loc["t_recombination", :].astype(float)),
                "median_t_recomb": np.nanmedian(df_recomb_aggr.loc["t_recombination", :].astype(float)),
            }

            for d in donors:
                cell_recomb_on_d = df_recomb_aggr.loc[:, df_recomb_aggr.loc["recomb_donor"] == d].columns.tolist()
                n_cells_recomb_on_d = len(cell_recomb_on_d)
                recomb_summary[f"{d}_recomb_rate"] = n_cells_recomb_on_d / n_cells * 100

    recomb_res.update({k: round(v, 5) if isinstance(v, float) else v for k, v in recomb_summary.items()})
    return simu, dloop_res, recomb_res


def worker_plot_heatmap(args: Tuple[pd.DataFrame, str, List[str], str, str, str, float | int, str, str]):
    df, output_dir, metrics, category, k1, k2, k3_val, k3, plot_format = args
    plot_metrics_heatmap(
        df=df,
        output_dir=output_dir,
        metrics=metrics,
        category=category,
        k1=k1,
        k2=k2,
        k3_val=k3_val,
        k3=k3,
        plot_format=plot_format
    )


def main(
        list_of_df: List[Tuple[int, pd.DataFrame, pd.DataFrame]],
        n_cells: int,
        donors: List[str],
        changing_params: Dict[str, List[float]],
        output_dir: str,
        df_params: pd.DataFrame,
        num_workers: int,
        plot_format: str
) -> None:

    df_dloop_output_name = "dloop_summary.tsv"
    df_recomb_output_name = "recomb_summary.tsv"

    res_dloop = {}
    res_recomb = {}

    fn = partial(
        process_single_stats,
        df_params=df_params,
        changing_params=changing_params,
        donors=donors,
        n_cells=n_cells,
    )

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(fn, data) for data in list_of_df]
        for f in tqdm(as_completed(futures), total=len(futures),
                      desc=f"[STATISTICS]".ljust(18), colour="blue", ncols=120):
            simu, dloop_dict, recomb_dict = f.result()
            res_dloop[simu] = dloop_dict
            res_recomb[simu] = recomb_dict

    df_dloop_summary = utils.rank_simulations(
        res_dloop,
        criteria=[
            ("n_dloops", "descending")
        ]
    )

    df_recomb_summary = utils.rank_simulations(
        res_recomb,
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
        "N":        [c for c in df_all.columns if c.startswith("n_")],
        "Rate":     [c for c in df_all.columns if c.startswith("rate_")],
        "Avg":      [c for c in df_all.columns if c.startswith("avg_")],
        "Std":      [c for c in df_all.columns if c.startswith("std_")],
        "Med":      [c for c in df_all.columns if c.startswith("median_")],
    }

    for d in donors:
        category_metrics[f"{d}"] = [c for c in df_all.columns if d in c]

    n_params = len(changing_params)
    param_keys = list(changing_params.keys())

    # Build all plotting jobs
    jobs = []
    if n_params > 4:
        print("Too many parameters for heatmap plotting.")
    else:
        from itertools import combinations, product

        if n_params == 1:
            k1 = param_keys[0]
            for cat, met in category_metrics.items():
                jobs.append((df_all, heatmaps_dir, met, cat, k1, None, None, None, plot_format))

        elif n_params == 2:
            k1, k2 = param_keys
            for cat, met in category_metrics.items():
                jobs.append((df_all, heatmaps_dir, met, cat, k1, k2, None, None, plot_format))

        elif n_params == 3:
            for k1, k2 in combinations(param_keys, 2):
                for cat, met in category_metrics.items():
                    jobs.append((df_all, heatmaps_dir, met, cat, k1, k2, None, None, plot_format))

        else:
            # Fix all parameters beyond the first 2 to their median value
            k1, k2 = param_keys[0], param_keys[1]
            fixed_keys = param_keys[2:]
            fixed_vals = {k: df_all[k].median() for k in fixed_keys}
            df_filtered = df_all.copy()
            suffix = ""
            for k, v in fixed_vals.items():
                df_filtered = df_filtered[df_filtered[k] == v]
                suffix += f"_fixed_{k}_{v:.3g}"

            if not df_filtered.empty:
                for cat, met in category_metrics.items():
                    jobs.append((df_filtered, heatmaps_dir, met, cat + suffix, k1, k2, None, None, plot_format))


    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(worker_plot_heatmap, job) for job in jobs]
        for _ in tqdm(as_completed(futures), total=len(futures),
                      desc=f"[HEATMAPS]".ljust(18), colour="magenta", ncols=120):
            pass