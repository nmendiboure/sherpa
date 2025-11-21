
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Tuple
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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

def detect_metric_columns(df: pd.DataFrame, df_params: pd.DataFrame, donors: list[str], on: list[str] = ["avg", "n", "rate"]) -> List[str]:
    """
    Detect metric columns by excluding known simulation parameter columns
    and the UID/index column.

    You can adjust `param_cols` below if you change your table structure.
    """
    # All parameter columns (including uid if present) should not be considered metrics
    param_cols = set(df_params.columns)

    # Additional columns that are never treated as metrics
    reserved_cols = {"uid", "Unnamed: 0", df.index.name} if df.index.name is not None else {"uid", "Unnamed: 0"}

    # Columns to exclude from metric detection
    non_metric_cols = param_cols | reserved_cols

    # Precompute prefixes as tuples for efficient str.startswith checks
    donor_prefixes = tuple(f"{d}_" for d in donors)
    metric_prefixes = tuple(f"{p}_" for p in on)

    metric_cols: list[str] = []

    for col in df.columns:
        # Skip known non-metric columns
        if col in non_metric_cols:
            continue

        # Keep columns that match either metric prefix or donor prefix
        if col.startswith(metric_prefixes) or col.startswith(donor_prefixes):
            metric_cols.append(col)

    # Remove potential duplicates (defensive) and keep a stable order
    seen = set()
    unique_metric_cols: list[str] = []
    for c in metric_cols:
        if c not in seen:
            seen.add(c)
            unique_metric_cols.append(c)

    return unique_metric_cols



def make_heatmaps_for_metric(
    df: pd.DataFrame,
    metric: str,
    param_pairs: List[Tuple[str, str]],
    out_dir: str,
    dpi: int = 150,
    plot_format: str = "png",
) -> None:
    """
    For a single metric, create one figure containing a grid of heatmaps
    (one per parameter pair).

    Parameters
    ----------
    df : pd.DataFrame
        Input summary dataframe.
    metric : str
        Name of the metric column to plot.
    param_pairs : list of (str, str)
        List of (param_x, param_y) tuples defining the heatmaps.
    out_dir : str
        Output directory where figures will be saved.
    dpi : int
        Resolution of saved figures.
    plot_format : str
        File extension for saved figures (e.g. 'png', 'pdf').
    """
    # Make sure output directory exists
    os.makedirs(out_dir, exist_ok=True)

    # Global color scale for this metric (so all subplots are comparable)
    metric_min = df[metric].min()
    metric_max = df[metric].max()

    n_pairs = len(param_pairs)

    # Here we know there are 4 pairs, so 2x2 is fine.
    # If you change the number of pairs, you can generalize this layout.
    n_cols = math.ceil(math.sqrt(n_pairs))
    n_rows = math.ceil(n_pairs / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
        constrained_layout=True,
    )
    axes = np.array(axes).ravel()

    for ax, (p_x, p_y) in zip(axes, param_pairs):
        # Select the relevant columns and aggregate by mean over (p_x, p_y)
        sub = df[[p_x, p_y, metric]].copy()
        grouped = sub.groupby([p_x, p_y], as_index=False)[metric].mean()

        # Pivot to a matrix: columns = p_x (x-axis), index = p_y (y-axis)
        pivot = grouped.pivot(index=p_y, columns=p_x, values=metric)

        # Sort axes for nicer structure
        pivot = pivot.sort_index(axis=0).sort_index(axis=1)

        # Build the heatmap
        sns.heatmap(
            pivot,
            ax=ax,
            cmap="viridis",
            vmin=metric_min,
            vmax=metric_max,
            cbar=True,
            cbar_kws={"shrink": 0.7},
        )

        ax.set_title(f"{metric}\n{p_x} vs {p_y}", fontsize=10)
        ax.set_xlabel(p_x)
        ax.set_ylabel(p_y)

        # Improve tick label readability
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    # If there are fewer pairs than axes (not the case here), remove extras
    for idx in range(len(param_pairs), len(axes)):
        fig.delaxes(axes[idx])

    fig.suptitle(metric, fontsize=14)

    # Safe filename (no spaces or slashes)
    safe_metric_name = metric.replace("/", "_").replace(" ", "_")
    out_path = os.path.join(out_dir, f"heatmaps_{safe_metric_name}.{plot_format}")
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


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
        df_recomb_output_name: str,
        pairs_to_plot: List[Tuple[str, str]] | None = None,
        heatmap_output_dir: str | None = None,
        heatmap_dpi: int = 200,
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
    # Plot heatmaps
    # ----------------------
    # If pairs_to_plot is None, we consider that the user disabled heatmap generation.
    if pairs_to_plot is None:
        return  # No heatmaps to plot

    # If an empty list was provided, fall back to a default set of parameter pairs.
    if len(pairs_to_plot) == 0:
        pairs_to_plot = [
            ("kre", "koff2"),
            ("kon", "koff1"),
            ("n_rad54", "n_rdh54"),
            ("rad54_footprint", "mismatch_gap"),
        ]

    # Default directory for dloop heatmaps if none is provided.
    if heatmap_output_dir is None:
        heatmap_output_dir = os.path.join(output_dir, "plots", "stats_heatmaps")

    # Define the datasets to process in a unified loop:
    #   - df_dloop_summary  -> "dloop"          -> heatmap_output_dir
    #   - df_recomb_summary -> "recombination"  -> separate subdirectory
    datasets_for_heatmaps = [
        (
            df_dloop_summary,
            "dloop",
            heatmap_output_dir,
        ),
        (
            df_recomb_summary,
            "recombination",
            heatmap_output_dir,
        ),
    ]

    for df_summary, label, out_dir in datasets_for_heatmaps:
        # Detect metrics for the current summary dataframe
        metrics_to_plot = detect_metric_columns(df=df_summary, df_params=df_params, donors=donors)

        if not metrics_to_plot:
            print(
                f"[WARN] No {label} metrics selected for heatmap plotting; skipping {label} heatmaps.",
                flush=True,
            )
            continue

        # Create the output directory for this dataset if needed
        os.makedirs(out_dir, exist_ok=True)

        print(
            f"[INFO] Generating heatmaps for {len(metrics_to_plot)} {label} metric(s).",
            flush=True,
        )
        print(
            f"[INFO] Parameter pairs used for {label} heatmaps: {pairs_to_plot}",
            flush=True,
        )

        # Loop over all metrics for this dataset and generate heatmaps
        for metric in metrics_to_plot:
            print(f"[INFO]   -> Heatmaps for {label} metric: {metric}", flush=True)
            try:
                make_heatmaps_for_metric(
                    df=df_summary,
                    metric=metric,
                    param_pairs=pairs_to_plot,
                    out_dir=out_dir,
                    dpi=heatmap_dpi,
                    plot_format=plot_format,
                )
            except KeyError as e:
                # This usually means one of the parameter columns is missing in df_summary.
                print(
                    f"[WARN] Skipping {label} metric '{metric}' due to missing parameter column: {e}",
                    flush=True,
                )
