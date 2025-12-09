from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple, Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

import genomatch.analysis.loader as loader
import genomatch.utils as utils


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------


def _get_vals(df: pd.DataFrame, key: str) -> np.ndarray:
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


def build_shuffled_df(
    stats_dict: dict[int, pd.DataFrame],
    changing_params: Iterable[str],
    df_params: pd.DataFrame,
    n_sample: int | None = None,
) -> pd.DataFrame:
    """
    Build a long-format shuffled dataframe of per-cell dloop metrics
    across all simulations, with parameters broadcast to each row.

    Note: this function focuses on rows whose index contains 'dloop'.
    """
    # Prepare a fast lookup of parameters per uid
    param_cols = list(changing_params)
    params_lookup = (
        df_params[["uid", *param_cols]]
        .assign(uid=lambda d: d["uid"].astype(int))
        .drop_duplicates("uid")
        .set_index("uid")
    )

    frames: list[pd.DataFrame] = []

    for uid, df in stats_dict.items():
        # Keep only rows whose index contains 'dloop'
        if df.index.dtype == object:
            mask = pd.Series(df.index, index=df.index, dtype="object").str.contains("dloop", na=False)
            sub = df.loc[mask]
        else:
            # Fallback if index is not object-like
            sub = df.loc[[i for i in df.index if isinstance(i, str) and "dloop" in i]]

        if sub.empty:
            continue

        # Clean inf to NaN (columnwise ops are fast)
        sub = sub.replace([np.inf, -np.inf, float("inf"), "inf"], np.nan)

        # Transpose once: cells become rows, metrics become columns
        sub = sub.T  # index = cell_id, columns = metrics

        # Optional cell subsampling
        if n_sample is not None and len(sub) > n_sample:
            sub = sub.sample(n=n_sample, random_state=42)

        # Add uid and cell_id as regular columns
        sub = sub.reset_index().rename(columns={"index": "cell_id"})
        sub.insert(0, "uid", int(uid))

        # Broadcast parameters to all rows of this uid
        if uid in params_lookup.index:
            row_params = params_lookup.loc[[uid]].astype(float)
            for c in param_cols:
                sub[c] = float(row_params.at[uid, c])
        else:
            # If this uid is missing from df_params, skip gracefully
            continue

        frames.append(sub)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)

    # Convert any leftover object columns to numeric when possible (non-destructive)
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = pd.to_numeric(out[c])

    return out


# ---------------------------------------------------------------------
# Core per-UID stats
# ---------------------------------------------------------------------


def process_single_stats(
    uid: int,
    df_stats: pd.DataFrame,
    df_dloops_details: pd.DataFrame,
    df_params: pd.DataFrame,
    changing_params: Dict[str, List[float]],
    donors: List[str],
    n_cells: int,
) -> Tuple[int, dict, dict]:
    """
    Compute dloop and recombination summary statistics for one simulation UID.
    """

    s_params = {k: float(df_params[df_params["uid"] == uid][k].iloc[0]) for k in changing_params}
    dloop_res = {**s_params}
    recomb_res = {**s_params}

    # ----------------
    # Get dloop stats
    # ----------------

    df_dloops_aggr = df_stats.loc[[c for c in df_stats.index if "dloop" in c]]
    df_dloops_aggr = df_dloops_aggr.astype(float)
    df_dloops_aggr.replace([np.inf, -np.inf, float("inf"), "inf", 0.0], np.nan, inplace=True)

    cells_making_dloop = df_dloops_aggr.loc[:, (df_dloops_aggr.loc["n_dloops"].astype(float) > 0)].columns.tolist()
    cells_making_homologous_dloop = df_dloops_aggr.loc[
        :, (df_dloops_aggr.loc["n_homologous_dloops"].astype(float) > 0)
    ].columns.tolist()
    cells_making_heterologous_dloop = df_dloops_aggr.loc[
        :, (df_dloops_aggr.loc["n_heterologous_dloops"].astype(float) > 0)
    ].columns.tolist()

    df_dloops_details_hom = df_dloops_details.loc[df_dloops_details["donor"] != "H"]
    df_dloops_details_het = df_dloops_details.loc[df_dloops_details["donor"] == "H"]

    n_cells_making_dloop = len(cells_making_dloop)

    if n_cells_making_dloop > 0:
        # Quantities
        vals_n_dloops = _get_vals(df_dloops_aggr, "n_dloops")
        vals_n_hom_dloops = _get_vals(df_dloops_aggr, "n_homologous_dloops")
        vals_n_het_dloops = _get_vals(df_dloops_aggr, "n_heterologous_dloops")

        n_dloops = _safe_sum(vals_n_dloops)
        n_homologous_dloops = _safe_sum(vals_n_hom_dloops)
        n_heterologous_dloops = _safe_sum(vals_n_het_dloops)

        n_cells_making_homologous_dloop = len(cells_making_homologous_dloop)
        n_cells_making_heterologous_dloop = len(cells_making_heterologous_dloop)

        # Rates
        rate_n_homologous_dloops = (n_homologous_dloops / n_dloops * 100) if n_dloops > 0 else 0.0
        rate_n_heterologous_dloops = (n_heterologous_dloops / n_dloops * 100) if n_dloops > 0 else 0.0
        rate_cell_making_dloop = (n_cells_making_dloop / n_cells * 100) if n_cells > 0 else 0.0
        rate_cell_making_homologous_dloop = (n_cells_making_homologous_dloop / n_cells * 100) if n_cells > 0 else 0.0
        rate_cell_making_heterologous_dloop = (
            n_cells_making_heterologous_dloop / n_cells * 100
        ) if n_cells > 0 else 0.0

        # Averages
        avg_dloop_size = _safe_stat(df_dloops_details.get("size", []), np.nanmean)
        avg_homologous_dloop_size = _safe_stat(df_dloops_details_hom.get("size", []), np.nanmean)
        avg_heterologous_dloop_size = _safe_stat(df_dloops_details_het.get("size", []), np.nanmean)

        avg_dloop_stay = _safe_stat(df_dloops_details.get("period", []), np.nanmean)
        avg_t_1st_dloop = _safe_stat(_get_vals(df_dloops_aggr, "t_1st_dloop"), np.nanmean)
        avg_t_1st_homologous_dloop = _safe_stat(
            _get_vals(df_dloops_aggr, "t_1st_homologous_dloop"),
            np.nanmean,
        )
        avg_t_1st_heterologous_dloop = _safe_stat(
            _get_vals(df_dloops_aggr, "t_1st_heterologous_dloop"),
            np.nanmean,
        )

        # Average dloop per cell
        avg_n_dloop_per_cell = (n_dloops / n_cells) if n_cells > 0 else 0.0
        avg_n_homologous_dloop_per_cell = (n_homologous_dloops / n_cells) if n_cells > 0 else 0.0
        avg_n_heterologous_dloop_per_cell = (n_heterologous_dloops / n_cells) if n_cells > 0 else 0.0

        # Standard deviations
        std_n_dloop_per_cell = _safe_stat(vals_n_dloops, np.nanstd)
        std_n_homologous_dloop_per_cell = _safe_stat(vals_n_hom_dloops, np.nanstd)
        std_n_heterologous_dloop_per_cell = _safe_stat(vals_n_het_dloops, np.nanstd)

        std_dloop_size = _safe_stat(df_dloops_details.get("size", []), np.nanstd)
        std_homologous_dloop_size = _safe_stat(df_dloops_details_hom.get("size", []), np.nanstd)
        std_heterologous_dloop_size = _safe_stat(df_dloops_details_het.get("size", []), np.nanstd)

        std_dloop_stay = _safe_stat(df_dloops_details.get("period", []), np.nanstd)
        std_t_1st_dloop = _safe_stat(_get_vals(df_dloops_aggr, "t_1st_dloop"), np.nanstd)
        std_t_1st_homologous_dloop = _safe_stat(
            _get_vals(df_dloops_aggr, "t_1st_homologous_dloop"),
            np.nanstd,
        )
        std_t_1st_heterologous_dloop = _safe_stat(
            _get_vals(df_dloops_aggr, "t_1st_heterologous_dloop"),
            np.nanstd,
        )

        # Medians
        median_n_dloop_per_cell = _safe_stat(vals_n_dloops, np.nanmedian)
        median_n_homologous_dloop_per_cell = _safe_stat(vals_n_hom_dloops, np.nanmedian)
        median_n_heterologous_dloop_per_cell = _safe_stat(vals_n_het_dloops, np.nanmedian)

        median_dloop_size = _safe_stat(df_dloops_details.get("size", []), np.nanmedian)
        median_homologous_dloop_size = _safe_stat(df_dloops_details_hom.get("size", []), np.nanmedian)
        median_heterologous_dloop_size = _safe_stat(df_dloops_details_het.get("size", []), np.nanmedian)

        median_dloop_stay = _safe_stat(df_dloops_details.get("period", []), np.nanmedian)
        median_t_1st_dloop = _safe_stat(_get_vals(df_dloops_aggr, "t_1st_dloop"), np.nanmedian)
        median_t_1st_homologous_dloop = _safe_stat(
            _get_vals(df_dloops_aggr, "t_1st_homologous_dloop"),
            np.nanmedian,
        )
        median_t_1st_heterologous_dloop = _safe_stat(
            _get_vals(df_dloops_aggr, "t_1st_heterologous_dloop"),
            np.nanmedian,
        )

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
            sub_df = df_dloops_details.loc[df_dloops_details["donor"] == d]
            vals_d_n = _get_vals(df_dloops_aggr, f"{d}_n_dloops")
            vals_d_t1 = _get_vals(df_dloops_aggr, f"{d}_t_1st_dloop")

            # Quantities
            n_dloops_on_d = _safe_sum(vals_d_n)
            n_cells_making_dloop_on_d = int(np.count_nonzero(vals_d_n > 0))

            # Rates
            d_rate_n_dloops = (n_dloops_on_d / n_dloops * 100) if n_dloops > 0 else 0.0
            d_rate_cell_making_dloop = (n_cells_making_dloop_on_d / n_cells * 100) if n_cells > 0 else 0.0

            # Averages
            d_avg_dloop_size = _safe_stat(sub_df.get("size", []), np.nanmean)
            d_avg_t_1st_dloop = _safe_stat(vals_d_t1, np.nanmean)

            # Standard deviations
            d_std_dloop_size = _safe_stat(sub_df.get("size", []), np.nanstd)
            d_std_t_1st_dloop = _safe_stat(vals_d_t1, np.nanstd)

            # Medians
            d_median_dloop_size = _safe_stat(sub_df.get("size", []), np.nanmedian)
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
        dloop_res.update(
            {
                k: (round(v, 5) if isinstance(v, float) and not np.isnan(v) else v)
                for k, v in dloop_summary.items()
            }
        )
    else:
        dloop_res.update({})

    # ----------------
    # Get recombination stats
    # ----------------

    recomb_summary: Dict[str, float] = {}
    if n_cells_making_dloop != 0:
        # rows whose name contains "recom"
        df_recomb_aggr = df_stats.loc[[c for c in df_stats.index if "recom" in c]]
        df_recomb_aggr = df_recomb_aggr.copy()
        df_recomb_aggr.replace([np.inf, -np.inf, float("inf"), "inf", 0.0], np.nan, inplace=True)

        # Pull values safely
        t_recomb_vals = _get_vals(df_recomb_aggr, "t_recombination")

        # cells that actually recombined (t > 0)
        cells_do_recomb_mask = t_recomb_vals > 0
        n_cells_do_recomb = int(np.count_nonzero(cells_do_recomb_mask))

        # donor identity row (may be absent / non-numeric)
        donor_row = (
            df_recomb_aggr.loc["recomb_donor", :] if "recomb_donor" in df_recomb_aggr.index else None
        )
        if donor_row is not None:
            donor_row = donor_row.astype(str)
            cell_do_heterologous_mask = donor_row.values == "H"
            n_cells_do_heterologous_recomb = int(np.count_nonzero(cell_do_heterologous_mask))
        else:
            n_cells_do_heterologous_recomb = 0

        # homologous = total recomb − heterologous
        n_cells_do_homologous_recomb = max(n_cells_do_recomb - n_cells_do_heterologous_recomb, 0)

        # Summary
        recomb_summary = {
            "n_recomb": n_cells_do_recomb,
            "rate_n_recomb": (n_cells_do_recomb / n_cells * 100) if n_cells > 0 else 0.0,
            "rate_n_homologous_recomb": (n_cells_do_homologous_recomb / n_cells * 100) if n_cells > 0 else 0.0,
            "rate_n_heterologous_recomb": (
                n_cells_do_heterologous_recomb / n_cells * 100
            ) if n_cells > 0 else 0.0,
            "avg_t_recomb": _safe_stat(t_recomb_vals, np.nanmean),
            "std_t_recomb": _safe_stat(t_recomb_vals, np.nanstd),
            "median_t_recomb": _safe_stat(t_recomb_vals, np.nanmedian),
        }

        # Per-donor recomb rates (count cells with recomb_donor == d)
        if donor_row is not None:
            for d in donors:
                n_cells_recomb_on_d = int(np.count_nonzero(donor_row.values == str(d)))
                recomb_summary[f"{d}_recomb_rate"] = (
                    n_cells_recomb_on_d / n_cells * 100
                ) if n_cells > 0 else 0.0
        else:
            for d in donors:
                recomb_summary[f"{d}_recomb_rate"] = 0.0

    recomb_res.update(
        {
            k: (round(v, 5) if isinstance(v, float) and not np.isnan(v) else v)
            for k, v in recomb_summary.items()
        }
    )

    return uid, dloop_res, recomb_res


# ---------------------------------------------------------------------
# Heatmap helpers
# ---------------------------------------------------------------------


def detect_metric_columns(
    df: pd.DataFrame,
    df_params: pd.DataFrame,
    donors: list[str],
    on: list[str] = ["avg", "n", "rate"],
) -> List[str]:
    """
    Detect metric columns by excluding known simulation parameter columns
    and the UID/index column.
    """
    # All parameter columns (including uid if present) should not be considered metrics
    param_cols = set(df_params.columns)

    # Additional columns that are never treated as metrics
    reserved_cols = {"uid", "Unnamed: 0", df.index.name} if df.index.name is not None else {"uid", "Unnamed: 0"}

    # Columns to exclude from metric detection
    non_metric_cols = param_cols | reserved_cols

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

    # Deduplicate while preserving order
    seen: set[str] = set()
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
    """
    os.makedirs(out_dir, exist_ok=True)

    # Global color scale for this metric (so all subplots are comparable)
    metric_min = df[metric].min()
    metric_max = df[metric].max()

    n_pairs = len(param_pairs)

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
        sub = df[[p_x, p_y, metric]].copy()
        grouped = sub.groupby([p_x, p_y], as_index=False)[metric].mean()

        pivot = grouped.pivot(index=p_y, columns=p_x, values=metric)
        pivot = pivot.sort_index(axis=0).sort_index(axis=1)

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

        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    for idx in range(len(param_pairs), len(axes)):
        fig.delaxes(axes[idx])

    fig.suptitle(metric, fontsize=14)

    safe_metric_name = metric.replace("/", "_").replace(" ", "_")
    out_path = os.path.join(out_dir, f"heatmaps_{safe_metric_name}.{plot_format}")
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------
# Core stats aggregation (from already loaded dicts)
# ---------------------------------------------------------------------


def compute_stats_from_dicts(
    stats_dict: dict[int, pd.DataFrame],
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
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Main stats routine that expects pre-loaded stats and dloops dictionaries.
    """

    # --- align by uid ---
    k_stats = set(stats_dict.keys())
    k_dloops = set(dloops_dict.keys())
    common_uids = sorted(k_stats & k_dloops)

    missing_in_dloops = sorted(k_stats - k_dloops)
    missing_in_stats = sorted(k_dloops - k_stats)

    if missing_in_dloops:
        print(
            f"[WARN] {len(missing_in_dloops)} uid(s) missing in dloops: {missing_in_dloops[:5]}...",
            flush=True,
        )
    if missing_in_stats:
        print(
            f"[WARN] {len(missing_in_stats)} uid(s) missing in stats : {missing_in_stats[:5]}...",
            flush=True,
        )
    if not common_uids:
        print("[ERROR] No common uid between stats_dict and dloops_dict.", flush=True)
        return pd.DataFrame(), pd.DataFrame()

    # Initialize dictionaries to store the results.
    res_dloop: Dict[int, dict] = {}
    res_recomb: Dict[int, dict] = {}

    # Use ProcessPoolExecutor for parallel execution.
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(
                process_single_stats,
                uid,
                stats_dict[uid],
                dloops_dict[uid],
                df_params,
                changing_params,
                donors,
                n_cells,
            )
            for uid in common_uids
        ]

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="[STATS]".ljust(18),
            colour="blue",
            ncols=120,
        ):
            try:
                uid, rec_dloop, rec_recomb = future.result()
                if rec_dloop is not None:
                    res_dloop[uid] = rec_dloop
                if rec_recomb is not None:
                    res_recomb[uid] = rec_recomb
            except Exception as e:
                print(f"[STATS] A simulation failed to process with error: {e}")

    # Rank and build summary dataframes
    df_dloop_summary = utils.rank_simulations(
        records=res_dloop,
        criteria=[
            ("avg_n_dloop_per_cell", "descending"),
        ],
    )

    df_recomb_summary = utils.rank_simulations(
        records=res_recomb,
        criteria=[
            ("rate_n_recomb", "descending"),
        ],
    )

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    df_dloop_full_path = os.path.join(output_dir, df_dloop_output_name)
    df_recomb_full_path = os.path.join(output_dir, df_recomb_output_name)
    df_dloop_summary.to_csv(df_dloop_full_path, sep="\t", index=True)
    df_recomb_summary.to_csv(df_recomb_full_path, sep="\t", index=True)

    # ----------------------
    # Plot heatmaps
    # ----------------------
    if not pairs_to_plot:
        return df_dloop_summary, df_recomb_summary

    if heatmap_output_dir is None:
        heatmap_output_dir = os.path.join(output_dir, "plots", "stats_heatmaps")

    datasets_for_heatmaps = [
        (df_dloop_summary, "dloop", heatmap_output_dir),
        (df_recomb_summary, "recombination", heatmap_output_dir),
    ]

    for df_summary, label, out_dir in datasets_for_heatmaps:
        metrics_to_plot = detect_metric_columns(df=df_summary, df_params=df_params, donors=donors)

        if not metrics_to_plot:
            print(
                f"[WARN] No {label} metrics selected for heatmap plotting; skipping {label} heatmaps.",
                flush=True,
            )
            continue

        os.makedirs(out_dir, exist_ok=True)

        print(
            f"[INFO] Generating heatmaps for {len(metrics_to_plot)} {label} metric(s).",
            flush=True,
        )
        print(
            f"[INFO] Parameter pairs used for {label} heatmaps: {pairs_to_plot}",
            flush=True,
        )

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
                print(
                    f"[WARN] Skipping {label} metric '{metric}' due to missing parameter column: {e}",
                    flush=True,
                )

    return df_dloop_summary, df_recomb_summary


# ---------------------------------------------------------------------
# High-level batch entry point (uses loader.load: stats + dloops only)
# ---------------------------------------------------------------------


def main(
    batch_dir: str,
    *,
    output_dir: Optional[str] = None,
    n_threads: int = 4,
    figure_format: str = "pdf",
    do_heatmaps: bool = True,
    pairs_to_plot: Optional[List[Tuple[str, str]]] = None,
    heatmap_dpi: int = 200,
) -> None:
    """
    High-level entry point to compute dloop and recombination stats for one batch.

    - Uses loader.load to read ONLY "stats" and "dloops".
    - Computes summary tables.
    - Optionally generates parameter × parameter heatmaps.
    """

    batch_dir_path = Path(batch_dir).expanduser().resolve()
    if not batch_dir_path.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir_path}")

    print(f"[STATS] Batch dir  : {batch_dir_path}")
    print(f"[STATS] Threads    : {n_threads}/{os.cpu_count()}")

    # Decide what to load
    what: List[loader.ResourceKind] = ["stats", "dloops"]
    print(f"[STATS] Loading resources: {what}")

    meta, _all_dlc, _all_ecdf, all_stats, all_dloops, load_results = loader.load(
        batch_dir=batch_dir_path,
        what=what,
        strict=True,
        workers=int(n_threads),
        limit=None,
        use_cache=True,
        show_progress=True,
    )

    # Diagnostics
    n_ok = sum(int(ok) for _, ok, _ in load_results) if load_results else len(meta.get("sim_ids", []))
    print(f"[STATS] Loaded {n_ok} simulations with stats + dloops.")

    # Parameters / donors / metadata
    params_path = Path(meta["params_path"])
    df_params = pd.read_csv(params_path, sep="\t")

    n_timepoints = int(meta["n_timepoints"])
    n_cells = int(meta["n_cells"])
    donors: List[str] = list(meta["donors"])

    print(f"[STATS] n_timepoints: {n_timepoints}")
    print(f"[STATS] n_cells     : {n_cells}")
    print(f"[STATS] donors      : {donors}")

    # Parameters that actually vary in the grid
    ignore_keys = ["uid", "n_cells", "capture_every"]
    changing_params: Dict[str, List[float]] = {
        col: sorted(df_params[col].dropna().unique().tolist())
        for col in df_params.columns
        if df_params[col].nunique(dropna=True) > 1 and col not in ignore_keys
    }

    # Output layout
    analysis_dir = Path(output_dir) if output_dir is not None else (batch_dir_path / "statistics")
    plots_dir = analysis_dir / "plots"

    analysis_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    df_stats_dloops_name = "stats_dloop_summary.tsv"
    df_stats_recomb_name = "stats_recomb_summary.tsv"

    # Default pairs if heatmaps requested but none provided
    if do_heatmaps and not pairs_to_plot:
        pairs_to_plot = [
            ("kon", "koff1"),
            ("kre", "koff2"),
            ("kjump", "reset_lvl"),
            ("n_rad54", "n_rdh54"),
        ]

    if not do_heatmaps:
        pairs_for_core = None
    else:
        pairs_for_core = pairs_to_plot

    print("[STATS] Computing dloop and recombination summaries...")
    compute_stats_from_dicts(
        stats_dict=all_stats,
        dloops_dict=all_dloops,
        n_cells=n_cells,
        donors=donors,
        changing_params=changing_params,
        output_dir=str(analysis_dir),
        df_params=df_params,
        num_workers=n_threads,
        plot_format=figure_format,
        df_dloop_output_name=df_stats_dloops_name,
        df_recomb_output_name=df_stats_recomb_name,
        pairs_to_plot=pairs_for_core,
        heatmap_output_dir=str(plots_dir),
        heatmap_dpi=heatmap_dpi,
    )

    print("[STATS] Done.")


# ---------------------------------------------------------------------
# Simple script usage
# ---------------------------------------------------------------------

if __name__ == "__main__":
    # Example usage: edit these constants and run the script.
    BATCH_DIR = "/home/adminico/Documents/projects-data/genomatch/HPC/2025-12-08-15-00-28"

    OUTPUT_DIR = None  # or e.g. "/path/to/output_dir"
    FIGURE_FORMAT = "pdf"
    N_THREADS = 8

    DO_HEATMAPS = True
    PAIRS_TO_PLOT = [
        ("kon", "koff1"),
        ("kre", "koff2"),
        ("kjump", "reset_lvl"),
        ("n_rad54", "n_rdh54"),
        ("rad54_footprint", "mismatch_gap"),
        ("rad54_footprint", "n_rad54"),
        ("rad54_footprint", "n_rdh54"),
    ]

    main(
        batch_dir=BATCH_DIR,
        output_dir=OUTPUT_DIR,
        n_threads=N_THREADS,
        figure_format=FIGURE_FORMAT,
        do_heatmaps=DO_HEATMAPS,
        pairs_to_plot=PAIRS_TO_PLOT,
        heatmap_dpi=200,
    )

    # ---------------------------------------------------------------------
    # Shuffled long-format dataframe builder
    # ---------------------------------------------------------------------
    #TODO : USE THE FUNCTION ABOVE.


