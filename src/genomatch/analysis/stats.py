
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Tuple
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

import genomatch.utils as utils


def _get_vals(df, key: str) -> np.ndarray:
    if key in df.index:
        return pd.to_numeric(df.loc[key, :], errors="coerce").to_numpy(dtype=float)
    return np.array([], dtype=float)

def _safe_stat(arr, fn):
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0 or np.isnan(arr).all():
        return np.nan
    return fn(arr)

def _safe_sum(arr) -> float:
    arr = np.asarray(arr, dtype=float)
    return float(np.nansum(arr)) if arr.size else 0.0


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

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, fname)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()


def process_single_stats(
    uid: int,
    df_stats: pd.DataFrame,
    df_dloops_details: pd.DataFrame,
    df_params: pd.DataFrame,
    changing_params: Dict[str, List[float]],
    donors: List[str],
    n_cells: int
) -> Tuple[int, dict, dict]:

    s_params = {k: float(df_params[df_params['uid'] == uid][k].iloc[0]) for k in changing_params}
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
        vals_n_dloops                           = _get_vals(df_dloops_aggr, "n_dloops")
        vals_n_hom_dloops                       = _get_vals(df_dloops_aggr, "n_homologous_dloops")
        vals_n_het_dloops                       = _get_vals(df_dloops_aggr, "n_heterologous_dloops")

        n_dloops                                = _safe_sum(vals_n_dloops)
        n_homologous_dloops                     = _safe_sum(vals_n_hom_dloops)
        n_heterologous_dloops                   = _safe_sum(vals_n_het_dloops)

        n_cells_making_homologous_dloop         = len(cells_making_homologous_dloop)
        n_cells_making_heterologous_dloop       = len(cells_making_heterologous_dloop)

        # Rates
        rate_n_homologous_dloops                = (n_homologous_dloops / n_dloops * 100) if n_dloops > 0 else 0.0
        rate_n_heterologous_dloops              = (n_heterologous_dloops / n_dloops * 100) if n_dloops > 0 else 0.0
        rate_cell_making_dloop                  = (n_cells_making_dloop / n_cells * 100) if n_cells > 0 else 0.0
        rate_cell_making_homologous_dloop       = (n_cells_making_homologous_dloop / n_cells * 100) if n_cells > 0 else 0.0
        rate_cell_making_heterologous_dloop     = (n_cells_making_heterologous_dloop / n_cells * 100) if n_cells > 0 else 0.0

        # Averages
        avg_dloop_size                          = _safe_stat(df_dloops_details.get('size', []), np.nanmean)
        avg_homologous_dloop_size               = _safe_stat(df_dloops_details_hom.get('size', []), np.nanmean)
        avg_heterologous_dloop_size             = _safe_stat(df_dloops_details_het.get('size', []), np.nanmean)

        avg_dloop_stay                          = _safe_stat(df_dloops_details.get('period', []), np.nanmean)
        avg_t_1st_dloop                         = _safe_stat(_get_vals(df_dloops_aggr, 't_1st_dloop'), np.nanmean)
        avg_t_1st_homologous_dloop              = _safe_stat(_get_vals(df_dloops_aggr, 't_1st_homologous_dloop'), np.nanmean)
        avg_t_1st_heterologous_dloop            = _safe_stat(_get_vals(df_dloops_aggr, 't_1st_heterologous_dloop'), np.nanmean)

        # Average dloop per cell
        avg_n_dloop_per_cell                    = (n_dloops / n_cells) if n_cells > 0 else 0.0
        avg_n_homologous_dloop_per_cell         = (n_homologous_dloops / n_cells) if n_cells > 0 else 0.0
        avg_n_heterologous_dloop_per_cell       = (n_heterologous_dloops / n_cells) if n_cells > 0 else 0.0

        # Standard Deviations
        std_n_dloop_per_cell                    = _safe_stat(vals_n_dloops, np.nanstd)
        std_n_homologous_dloop_per_cell         = _safe_stat(vals_n_hom_dloops, np.nanstd)
        std_n_heterologous_dloop_per_cell       = _safe_stat(vals_n_het_dloops, np.nanstd)

        std_dloop_size                          = _safe_stat(df_dloops_details.get('size', []), np.nanstd)
        std_homologous_dloop_size               = _safe_stat(df_dloops_details_hom.get('size', []), np.nanstd)
        std_heterologous_dloop_size             = _safe_stat(df_dloops_details_het.get('size', []), np.nanstd)

        std_dloop_stay                          = _safe_stat(df_dloops_details.get('period', []), np.nanstd)
        std_t_1st_dloop                         = _safe_stat(_get_vals(df_dloops_aggr, 't_1st_dloop'), np.nanstd)
        std_t_1st_homologous_dloop              = _safe_stat(_get_vals(df_dloops_aggr, 't_1st_homologous_dloop'), np.nanstd)
        std_t_1st_heterologous_dloop            = _safe_stat(_get_vals(df_dloops_aggr, 't_1st_heterologous_dloop'), np.nanstd)

        # Medians
        median_n_dloop_per_cell                 = _safe_stat(vals_n_dloops, np.nanmedian)
        median_n_homologous_dloop_per_cell      = _safe_stat(vals_n_hom_dloops, np.nanmedian)
        median_n_heterologous_dloop_per_cell    =  _safe_stat(vals_n_het_dloops, np.nanmedian)

        median_dloop_size                       = _safe_stat(df_dloops_details.get('size', []), np.nanmedian)
        median_homologous_dloop_size            = _safe_stat(df_dloops_details_hom.get('size', []), np.nanmedian)
        median_heterologous_dloop_size          = _safe_stat(df_dloops_details_het.get('size', []), np.nanmedian)

        median_dloop_stay                       = _safe_stat(df_dloops_details.get('period', []), np.nanmedian)
        median_t_1st_dloop                      = _safe_stat(_get_vals(df_dloops_aggr, 't_1st_dloop'), np.nanmedian)
        median_t_1st_homologous_dloop           = _safe_stat(_get_vals(df_dloops_aggr, 't_1st_homologous_dloop'), np.nanmedian)
        median_t_1st_heterologous_dloop         = _safe_stat(_get_vals(df_dloops_aggr, 't_1st_heterologous_dloop'), np.nanmedian)

        dloop_summary = {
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

        # --- Per-donor summary (safe) ---
        for d in donors:
            sub_df = df_dloops_details.loc[df_dloops_details['donor'] == d]
            vals_d_n = _get_vals(df_dloops_aggr, f"{d}_n_dloops")
            vals_d_t1 = _get_vals(df_dloops_aggr, f"{d}_t_1st_dloop")

            # Quantities
            n_dloops_on_d = _safe_sum(vals_d_n)
            n_cells_making_dloop_on_d = int(np.count_nonzero(vals_d_n > 0))

            # Rates (keep 0.0 if denominator is 0 for backward-compat)
            d_rate_n_dloops = (n_dloops_on_d / n_dloops * 100) if n_dloops > 0 else 0.0
            d_rate_cell_making_dloop = (n_cells_making_dloop_on_d / n_cells * 100) if n_cells > 0 else 0.0

            # Averages
            d_avg_dloop_size = _safe_stat(sub_df.get('size', []), np.nanmean)
            d_avg_t_1st_dloop = _safe_stat(vals_d_t1, np.nanmean)

            # Standard Deviations
            d_std_dloop_size = _safe_stat(sub_df.get('size', []), np.nanstd)
            d_std_t_1st_dloop = _safe_stat(vals_d_t1, np.nanstd)

            # Medians
            d_median_dloop_size = _safe_stat(sub_df.get('size', []), np.nanmedian)
            d_median_t_1st_dloop = _safe_stat(vals_d_t1, np.nanmedian)

            # Fill summary dict
            dloop_summary[f"{d}_n_dloops"] = n_dloops_on_d
            dloop_summary[f"{d}_rate_n_dloops"] = d_rate_n_dloops
            dloop_summary[f"{d}_rate_cell_making_dloop"] = d_rate_cell_making_dloop
            dloop_summary[f"avg_{d}_dloop_size"] = d_avg_dloop_size
            dloop_summary[f"avg_{d}_t_1st_dloop"] = d_avg_t_1st_dloop
            dloop_summary[f"std_{d}_dloop_size"] = d_std_dloop_size
            dloop_summary[f"std_{d}_t_1st_dloop"] = d_std_t_1st_dloop
            dloop_summary[f"median_{d}_dloop_size"] = d_median_dloop_size
            dloop_summary[f"median_{d}_t_1st_dloop"] = d_median_t_1st_dloop

        # Do the rounding once, outside the loop
        dloop_res.update({
            k: (round(v, 5) if isinstance(v, float) and not np.isnan(v) else v)
            for k, v in dloop_summary.items()
        })

    else:
        dloop_res.update({})

    # ----------------
    # Get recombination stats
    # ----------------

    recomb_summary = {}
    if n_cells_making_dloop != 0:
        # rows whose name contains "recom"
        df_recomb_aggr = df_stats.loc[[c for c in df_stats.index if "recom" in c]]
        df_recomb_aggr = df_recomb_aggr.copy()
        df_recomb_aggr.replace([np.inf, -np.inf, float('inf'), 'inf', 0.], np.nan, inplace=True)

        # Pull values safely
        t_recomb_vals = _get_vals(df_recomb_aggr, "t_recombination")

        # cells that actually recombined (t > 0)
        cells_do_recomb_mask = (t_recomb_vals > 0)
        n_cells_do_recomb = int(np.count_nonzero(cells_do_recomb_mask))

        # donor identity row (may be absent / non-numeric)
        donor_row = df_recomb_aggr.loc["recomb_donor", :] if "recomb_donor" in df_recomb_aggr.index else None
        if donor_row is not None:
            donor_row = donor_row.astype(str)
            cell_do_heterologous_mask = (donor_row.values == "H")
            n_cells_do_heterologous_recomb = int(np.count_nonzero(cell_do_heterologous_mask))
        else:
            n_cells_do_heterologous_recomb = 0

        # NOTE: original logic defines homologous = total recomb − heterologous
        n_cells_do_homologous_recomb = max(n_cells_do_recomb - n_cells_do_heterologous_recomb, 0)

        # Summary (keep 0 if n_cells == 0 for backward-compat)
        recomb_summary = {
            "n_recomb": n_cells_do_recomb,
            "rate_n_recomb": (n_cells_do_recomb / n_cells * 100) if n_cells > 0 else 0.0,
            "rate_n_homologous_recomb": (n_cells_do_homologous_recomb / n_cells * 100) if n_cells > 0 else 0.0,
            "rate_n_heterologous_recomb": (n_cells_do_heterologous_recomb / n_cells * 100) if n_cells > 0 else 0.0,
            "avg_t_recomb": _safe_stat(t_recomb_vals, np.nanmean),
            "std_t_recomb": _safe_stat(t_recomb_vals, np.nanstd),
            "median_t_recomb": _safe_stat(t_recomb_vals, np.nanmedian),
        }

        # Per-donor recomb rates (match your original semantics:
        # count cells with recomb_donor == d, irrespective of t_recomb)
        if donor_row is not None:
            for d in donors:
                n_cells_recomb_on_d = int(np.count_nonzero(donor_row.values == str(d)))
                recomb_summary[f"{d}_recomb_rate"] = (n_cells_recomb_on_d / n_cells * 100) if n_cells > 0 else 0.0
        else:
            for d in donors:
                recomb_summary[f"{d}_recomb_rate"] = 0.0

    # Round once at the end
    recomb_res.update({
        k: (round(v, 5) if isinstance(v, float) and not np.isnan(v) else v)
        for k, v in recomb_summary.items()
    })
    return uid, dloop_res, recomb_res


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
        stats_dict:  dict[int, pd.DataFrame],
        dloops_dict: dict[int, pd.DataFrame],
        n_cells: int,
        donors: List[str],
        changing_params: Dict[str, List[float]],
        output_dir: str,
        df_params: pd.DataFrame,
        num_workers: int,
        plot_format: str,
        df_dloop_output_name: str,
        df_recomb_output_name: str
) -> None:
    # --- align by uid ---
    k_stats = set(stats_dict.keys())
    k_dloops = set(dloops_dict.keys())
    common_uids = sorted(k_stats & k_dloops)

    missing_in_dloops = sorted(k_stats - k_dloops)
    missing_in_stats = sorted(k_dloops - k_stats)

    if missing_in_dloops:
        print(f"[WARN] {len(missing_in_dloops)} uid(s) missing in dloops: {missing_in_dloops[:5]}...", flush=True)
    if missing_in_stats:
        print(f"[WARN] {len(missing_in_stats)} uid(s) missing in stats : {missing_in_stats[:5]}...", flush=True)
    if not common_uids:
        print("[ERROR] No common uid between stats_dict and dloops_dict.", flush=True)
        return

    # Initialize dictionaries to store the results.
    res_dloop: Dict[int, dict] = {}
    res_recomb: Dict[int, dict] = {}

    # Use ProcessPoolExecutor for parallel execution.
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit all jobs to the pool. Each job will process one simulation.
        futures = [
            executor.submit(
                process_single_stats,  # The new worker that reads files
                uid,
                stats_dict[uid],
                dloops_dict[uid],
                df_params,
                changing_params,
                donors,
                n_cells
            ) for uid in common_uids
        ]

        # Create a progress bar with tqdm and process results as they are completed.
        for future in tqdm(as_completed(futures), total=len(futures), desc="[STATS]".ljust(18), colour="blue", ncols=120):
            try:
                # Retrieve the result from the completed future.
                uid, rec_dloop, rec_recomb = future.result()

                # Store the results in the dictionaries.
                if rec_dloop is not None:
                    res_dloop[uid] = rec_dloop
                if rec_recomb is not None:
                    res_recomb[uid] = rec_recomb
            except Exception as e:
                # It's good practice to handle potential errors from the worker processes.
                print(f"A simulation failed to process with error: {e}")

    # After all simulations are processed, create summary DataFrames by ranking the results.
    df_dloop_summary = utils.rank_simulations(
        records=res_dloop,
        criteria=[
            ("avg_n_dloop_per_cell", "descending")
        ]
    )

    df_recomb_summary = utils.rank_simulations(
        records=res_recomb,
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
        from itertools import combinations

        heatmaps_dir = os.path.join(output_dir, "stats_heatmaps")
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