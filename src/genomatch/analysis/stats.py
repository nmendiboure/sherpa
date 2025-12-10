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


def _compute_subsample_size(
    n_sims: int,
    user_n: Optional[int],
    max_total_cells: int = 1_000_000,
    max_per_uid: int = 200,
) -> int:
    """
    Decide how many cells to subsample per UID.

    - First compute an automatic cap so that n_sims * s <= max_total_cells,
      but not more than max_per_uid.
    - Then, if user_n is provided, we take min(user_n, auto_cap).
    """
    n_sims = max(1, int(n_sims))

    # Automatic protective cap per UID
    auto_cap = max(1, min(int(max_total_cells / n_sims), max_per_uid))

    if user_n is None:
        return auto_cap

    # Respect both user's wish and the protective cap
    return max(1, min(int(user_n), auto_cap))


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
    *,
    n_sample: int | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Build a long-format dataframe of per-cell metrics across all simulations,
    with parameters broadcast to each row.

    Behaviour:
    - Use ALL rows from each stats dataframe (no row keyword filter).
    - Optionally subsample cells (columns) per UID.
    - Concatenate all UIDs.
    - Keep only columns that are genuinely numeric, allowing NaN/±inf.
      Columns that are pure strings (e.g. 'recomb_donor', 'cell_id') are dropped.
    """

    # Prepare a fast lookup of parameters per uid
    param_cols = list(changing_params)
    params_lookup = (
        df_params[["uid", *param_cols]]
        .assign(uid=lambda d: d["uid"].astype(int))
        .drop_duplicates("uid")
        .set_index("uid")
    )

    rng = np.random.default_rng(random_state)
    frames: list[pd.DataFrame] = []

    for uid, df in stats_dict.items():
        if df.empty:
            continue

        # Work on a copy; we will keep ALL rows (all metrics)
        sub = df.copy()

        # Clean inf to NaN (columnwise ops are fast)
        sub = sub.replace([np.inf, -np.inf, float("inf"), "inf"], np.nan)

        # Optional subsampling on *columns* (cells) before transpose
        cols = sub.columns.to_numpy()
        n_cells_uid = cols.size

        if n_sample is not None and n_cells_uid > n_sample:
            # Sample columns (cells) without replacement
            idx_keep = rng.choice(n_cells_uid, size=n_sample, replace=False)
            cols_keep = cols[idx_keep]
            sub = sub.loc[:, cols_keep]

        # Transpose once: cells become rows, metrics become columns
        sub = sub.T  # index = cell_id, columns = metrics

        # Add uid and cell_id as regular columns
        sub = sub.reset_index().rename(columns={"index": "cell_id"})
        sub.insert(0, "uid", int(uid))

        # Broadcast parameters to all rows of this uid
        if uid not in params_lookup.index:
            # If this uid is missing from df_params, skip gracefully
            continue

        row_params = params_lookup.loc[[uid]]
        for c in param_cols:
            val = float(row_params[c].iloc[0])
            sub[c] = val

        frames.append(sub)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)

    # ------------------------------------------------------------------
    # Keep only columns with numeric content (NaN/inf allowed)
    # ------------------------------------------------------------------
    cols_keep: list[str] = []
    for c in out.columns:
        s = out[c]

        # Try a numeric conversion; non-numeric entries -> NaN
        try:
            converted = pd.to_numeric(s, errors="coerce")
        except Exception:
            # Conversion itself exploded → drop the column
            continue

        # If there is at least one non-NaN value after conversion,
        # we consider this column numeric and keep it.
        if converted.notna().any():
            out[c] = converted
            cols_keep.append(c)
        # Sinon: tout NaN après conversion (donc colonne textuelle / inutile) → on ne la garde pas.

    if not cols_keep:
        # Nothing numeric left; return empty dataframe with original index length
        return pd.DataFrame(index=out.index)

    return out[cols_keep]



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
    df_summary_output_name: str,
    pairs_to_plot: List[Tuple[str, str]] | None = None,
    heatmap_output_dir: str | None = None,
    heatmap_dpi: int = 200,
) -> pd.DataFrame:
    """
    Main stats routine that expects pre-loaded stats and dloops dictionaries.

    It computes dloop and recombination summary metrics per UID, merges them
    into a single record per UID, and writes a unified stats_summary table.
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
        return pd.DataFrame()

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

    # ------------------------------------------------------------------
    # Merge dloop + recomb summaries into a single record per UID
    # ------------------------------------------------------------------
    res_all: Dict[int, dict] = {}
    for uid in common_uids:
        combined: dict = {}
        # Parameters + dloop metrics
        if uid in res_dloop:
            combined.update(res_dloop[uid])
        # Recomb metrics (keys are distinct from dloop metrics)
        if uid in res_recomb:
            combined.update(res_recomb[uid])

        if combined:
            res_all[uid] = combined

    if not res_all:
        print("[STATS] No summary records were produced.", flush=True)
        return pd.DataFrame()

    # Rank simulations using a primary criterion (dloop-based by default)
    df_summary = utils.rank_simulations(
        records=res_all,
        criteria=[
            ("avg_n_dloop_per_cell", "descending"),
        ],
    )

    # Save unified summary table
    os.makedirs(output_dir, exist_ok=True)
    df_summary_full_path = os.path.join(output_dir, df_summary_output_name)
    df_summary.to_csv(df_summary_full_path, sep="\t", index=True)
    print(f"[STATS] Wrote unified stats summary: {df_summary_full_path}", flush=True)

    # ----------------------
    # Plot heatmaps (from unified summary)
    # ----------------------
    if not pairs_to_plot:
        return df_summary

    if heatmap_output_dir is None:
        heatmap_output_dir = os.path.join(output_dir, "plots", "stats_heatmaps")

    metrics_to_plot = detect_metric_columns(df=df_summary, df_params=df_params, donors=donors)

    if not metrics_to_plot:
        print(
            "[WARN] No metrics selected for heatmap plotting; skipping stats heatmaps.",
            flush=True,
        )
        return df_summary

    os.makedirs(heatmap_output_dir, exist_ok=True)

    print(
        f"[INFO] Generating heatmaps for {len(metrics_to_plot)} metric(s).",
        flush=True,
    )
    print(
        f"[INFO] Parameter pairs used for stats heatmaps: {pairs_to_plot}",
        flush=True,
    )

    for metric in metrics_to_plot:
        print(f"[INFO]   -> Heatmaps for metric: {metric}", flush=True)
        try:
            make_heatmaps_for_metric(
                df=df_summary,
                metric=metric,
                param_pairs=pairs_to_plot,
                out_dir=heatmap_output_dir,
                dpi=heatmap_dpi,
                plot_format=plot_format,
            )
        except KeyError as e:
            print(
                f"[WARN] Skipping metric '{metric}' due to missing parameter column: {e}",
                flush=True,
            )

    return df_summary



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

    # --- Individual-cell subsampling for ANOVA ---
    do_subsample_individual: bool = False,
    anova_n_samples: Optional[int] = None,
    anova_max_total_cells: int = 1_000_000,
    anova_max_per_uid: int = 200,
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

    df_stats_summary_name = "stats_summary.tsv"

    # Default pairs if heatmaps requested but none provided
    if do_heatmaps and not pairs_to_plot:
        pairs_to_plot = []

    if not do_heatmaps:
        pairs_for_core = None
    else:
        pairs_for_core = pairs_to_plot

    print("[STATS] Computing dloop and recombination summaries...")
    print("[STATS] Computing unified dloop + recombination summaries...")
    df_summary = compute_stats_from_dicts(
        stats_dict=all_stats,
        dloops_dict=all_dloops,
        n_cells=n_cells,
        donors=donors,
        changing_params=changing_params,
        output_dir=str(analysis_dir),
        df_params=df_params,
        num_workers=n_threads,
        plot_format=figure_format,
        df_summary_output_name=df_stats_summary_name,
        pairs_to_plot=pairs_for_core,
        heatmap_output_dir=str(plots_dir),
        heatmap_dpi=heatmap_dpi,
    )

    print("[STATS] Done.")

    # ------------------------------------------------------------------
    # Optional: build sub-sampled individual-cell dataframe for ANOVA
    # ------------------------------------------------------------------
    if do_subsample_individual:
        n_sims_loaded = len(all_stats)
        if n_sims_loaded == 0:
            print("[STATS] Subsampling skipped: no stats loaded.", flush=True)
        else:
            s = _compute_subsample_size(
                n_sims=n_sims_loaded,
                user_n=anova_n_samples,
                max_total_cells=anova_max_total_cells,
                max_per_uid=anova_max_per_uid,
            )

            print(
                f"[STATS] Building sub-sampled individual-cell table "
                f"(~{s} cells per simulation, {n_sims_loaded} sims)…",
                flush=True,
            )

            sub_path = analysis_dir / f"subsampled_{s}_individual_stats.tsv"

            df_sub = build_shuffled_df(
                stats_dict=all_stats,
                changing_params=changing_params.keys(),
                df_params=df_params,
                n_sample=s,
                random_state=42,
            )

            if df_sub.empty:
                print("[STATS] WARNING: sub-sampled dataframe is empty.", flush=True)
            else:
                df_sub.to_csv(sub_path, sep="\t", index=False)
                print(f"[STATS] Wrote {len(df_sub):,} rows to {sub_path}", flush=True)

# ---------------------------------------------------------------------
# Simple script usage
# ---------------------------------------------------------------------

if __name__ == "__main__":
    # Example usage: edit these constants and run the script.
    BATCH_DIR = "/home/adminico/Documents/projects-data/genomatch/HPC/2025-12-08-15-00-28"

    OUTPUT_DIR = BATCH_DIR + "/analysis/statistics"
    FIGURE_FORMAT = "png"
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

    # For ANOVA: target ~70 cells per UID, but capped automatically
    DO_SUBSAMPLE_INDIVIDUAL = True
    ANOVA_N_SAMPLES = 50

    main(
        batch_dir=BATCH_DIR,
        output_dir=OUTPUT_DIR,
        n_threads=N_THREADS,
        figure_format=FIGURE_FORMAT,
        do_heatmaps=DO_HEATMAPS,
        pairs_to_plot=PAIRS_TO_PLOT,
        heatmap_dpi=200,
        do_subsample_individual=DO_SUBSAMPLE_INDIVIDUAL,
        anova_n_samples=ANOVA_N_SAMPLES,
        anova_max_total_cells=1_000_000,
        anova_max_per_uid=200,
    )

    # ---------------------------------------------------------------------
    # Shuffled long-format dataframe builder
    # ---------------------------------------------------------------------
    #TODO : USE THE FUNCTION ABOVE.


