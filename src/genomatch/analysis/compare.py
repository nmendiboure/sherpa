from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HEADER = "[CMP] :: "

def _print(level: str, msg: str) -> None:
    tag = f"[{level.upper():<5}]"
    print(f"{HEADER}{tag} : {msg}", flush=True)


# ----------------
# Shared helpers (match stats.py signatures/behavior)
# ----------------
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


# ----------------
# Layout discovery
# ----------------
def _discover_subbatches(batch_root: Path) -> List[Path]:
    """
    Return sub-batch directories matching the pattern YYYY-MM-DD-<label>
    """
    pat = re.compile(r"^\d{4}-\d{2}-\d{2}-.+")
    subs = [p for p in batch_root.iterdir() if p.is_dir() and pat.match(p.name)]
    subs.sort()
    return subs


def _infer_filament_and_records_dir(subbatch: Path) -> Tuple[Optional[str], Optional[Path]]:
    """
    Given a sub-batch directory, find the single simulation UID dir and records/ path.
    Infer filament name by looking for *_summary_stats.tsv in records.
    """
    uid_dirs = [d for d in subbatch.iterdir() if d.is_dir() and d.name.isdigit()]
    if not uid_dirs:
        return None, None
    sim_dir = sorted(uid_dirs)[0]
    rec_dir = sim_dir / "records"
    if not rec_dir.exists():
        return None, None

    cand = list(rec_dir.glob("*_summary_stats.tsv"))
    if not cand:
        return None, None
    fname = cand[0].name
    filament = fname.replace("_summary_stats.tsv", "")
    return filament, rec_dir


# ----------------
# Stats extraction (similar to stats.process_single_stats, but simplified)
# ----------------
def _process_single_stats_like(
    df_stats: pd.DataFrame,
    df_dloops_details: pd.DataFrame,
    n_cells: int
) -> Dict[str, float]:
    """
    Compute dloop + recombination metrics using the same formulas/names as in stats.process_single_stats,
    but without parameters. Donor list is inferred from df_dloops_details['donor'] if present.
    """
    # Ensure proper dtypes / indices
    df_stats = df_stats.copy()
    df_stats.index = df_stats.index.astype(str)
    df_dloops_details = df_dloops_details.copy()

    # infer donors list (keep ordering but ensure strings)
    donors: List[str] = []
    if 'donor' in df_dloops_details.columns:
        donors = [str(d) for d in pd.unique(df_dloops_details['donor']) if pd.notna(d)]
        # Stable sort but keep 'H' last to match usual semantics, if present
        donors = sorted(donors, key=lambda x: (x == 'H', x))

    # --- DLOOPS ---
    res: Dict[str, float] = {}

    df_dloops_aggr = df_stats.loc[[c for c in df_stats.index if "dloop" in c]]
    df_dloops_aggr = df_dloops_aggr.astype(float)
    df_dloops_aggr.replace([np.inf, -np.inf, float('inf'), 'inf', 0.], np.nan, inplace=True)

    cells_making_dloop = df_dloops_aggr.loc[:, (df_dloops_aggr.loc["n_dloops"].astype(float) > 0)].columns.tolist() if "n_dloops" in df_dloops_aggr.index else []
    cells_making_homologous_dloop = df_dloops_aggr.loc[:, (df_dloops_aggr.loc["n_homologous_dloops"].astype(float) > 0)].columns.tolist() if "n_homologous_dloops" in df_dloops_aggr.index else []
    cells_making_heterologous_dloop = df_dloops_aggr.loc[:, (df_dloops_aggr.loc["n_heterologous_dloops"].astype(float) > 0)].columns.tolist() if "n_heterologous_dloops" in df_dloops_aggr.index else []

    n_cells_making_dloop = len(cells_making_dloop)

    if n_cells_making_dloop > 0:
        vals_n_dloops      = _get_vals(df_dloops_aggr, "n_dloops")
        vals_n_hom_dloops  = _get_vals(df_dloops_aggr, "n_homologous_dloops")
        vals_n_het_dloops  = _get_vals(df_dloops_aggr, "n_heterologous_dloops")

        n_dloops           = _safe_sum(vals_n_dloops)
        n_homologous_dloops = _safe_sum(vals_n_hom_dloops)
        n_heterologous_dloops = _safe_sum(vals_n_het_dloops)

        n_cells_making_homologous_dloop = len(cells_making_homologous_dloop)
        n_cells_making_heterologous_dloop = len(cells_making_heterologous_dloop)

        # Rates
        rate_n_homologous_dloops   = (n_homologous_dloops / n_dloops * 100) if n_dloops > 0 else 0.0
        rate_n_heterologous_dloops = (n_heterologous_dloops / n_dloops * 100) if n_dloops > 0 else 0.0
        rate_cell_making_dloop = (n_cells_making_dloop / n_cells * 100) if n_cells > 0 else 0.0
        rate_cell_making_homologous_dloop = (n_cells_making_homologous_dloop / n_cells * 100) if n_cells > 0 else 0.0
        rate_cell_making_heterologous_dloop = (n_cells_making_heterologous_dloop / n_cells * 100) if n_cells > 0 else 0.0

        # Averages
        avg_dloop_size  = _safe_stat(df_dloops_details.get('size', []), np.nanmean)
        avg_dloop_stay  = _safe_stat(df_dloops_details.get('period', []), np.nanmean)
        avg_t_1st_dloop = _safe_stat(_get_vals(df_dloops_aggr, 't_1st_dloop'), np.nanmean)
        avg_t_1st_homologous_dloop = _safe_stat(_get_vals(df_dloops_aggr, 't_1st_homologous_dloop'), np.nanmean)
        avg_t_1st_heterologous_dloop = _safe_stat(_get_vals(df_dloops_aggr, 't_1st_heterologous_dloop'), np.nanmean)

        # Per-cell averages
        avg_n_dloop_per_cell = (n_dloops / n_cells) if n_cells > 0 else 0.0
        avg_n_homologous_dloop_per_cell = (n_homologous_dloops / n_cells) if n_cells > 0 else 0.0
        avg_n_heterologous_dloop_per_cell = (n_heterologous_dloops / n_cells) if n_cells > 0 else 0.0

        # Fill results (same keys as stats.process_single_stats output for dloops)
        res.update({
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
            "avg_dloop_stay": avg_dloop_stay,
            "avg_t_1st_dloop": avg_t_1st_dloop,
            "avg_t_1st_homologous_dloop": avg_t_1st_homologous_dloop,
            "avg_t_1st_heterologous_dloop": avg_t_1st_heterologous_dloop,
        })

        # Per-donor additions (optional; only if donors exist)
        if donors:
            df_hom = df_dloops_details.loc[df_dloops_details['donor'] != 'H'] if 'donor' in df_dloops_details.columns else pd.DataFrame()
            df_het = df_dloops_details.loc[df_dloops_details['donor'] == 'H'] if 'donor' in df_dloops_details.columns else pd.DataFrame()

            for d in donors:
                sub_df = df_dloops_details.loc[df_dloops_details['donor'] == d] if 'donor' in df_dloops_details.columns else pd.DataFrame()
                vals_d_n = _get_vals(df_dloops_aggr, f"{d}_n_dloops")
                vals_d_t1 = _get_vals(df_dloops_aggr, f"{d}_t_1st_dloop")

                n_dloops_on_d = _safe_sum(vals_d_n)
                n_cells_making_dloop_on_d = int(np.count_nonzero(vals_d_n > 0))

                d_rate_n_dloops = (n_dloops_on_d / n_dloops * 100) if n_dloops > 0 else 0.0
                d_rate_cell_making_dloop = (n_cells_making_dloop_on_d / n_cells * 100) if n_cells > 0 else 0.0

                res[f"{d}_n_dloops"] = n_dloops_on_d
                res[f"{d}_rate_n_dloops"] = d_rate_n_dloops
                res[f"{d}_rate_cell_making_dloop"] = d_rate_cell_making_dloop
                res[f"avg_{d}_dloop_size"] = _safe_stat(sub_df.get('size', []), np.nanmean)
                res[f"avg_{d}_t_1st_dloop"] = _safe_stat(vals_d_t1, np.nanmean)

    # --- RECOMBINATION ---
    recomb_summary: Dict[str, float] = {}
    if n_cells_making_dloop > 0:
        df_recomb_aggr = df_stats.loc[[c for c in df_stats.index if "recom" in c]]
        df_recomb_aggr = df_recomb_aggr.copy()
        df_recomb_aggr.replace([np.inf, -np.inf, float('inf'), 'inf', 0.], np.nan, inplace=True)

        t_recomb_vals = _get_vals(df_recomb_aggr, "t_recombination")

        cells_do_recomb_mask = (t_recomb_vals > 0)
        n_cells_do_recomb = int(np.count_nonzero(cells_do_recomb_mask))

        donor_row = df_recomb_aggr.loc["recomb_donor", :] if "recomb_donor" in df_recomb_aggr.index else None
        if donor_row is not None:
            donor_row = donor_row.astype(str)
            cell_do_heterologous_mask = (donor_row.values == "H")
            n_cells_do_heterologous_recomb = int(np.count_nonzero(cell_do_heterologous_mask))
        else:
            n_cells_do_heterologous_recomb = 0

        n_cells_do_homologous_recomb = max(n_cells_do_recomb - n_cells_do_heterologous_recomb, 0)

        recomb_summary = {
            "n_recomb": n_cells_do_recomb,
            "rate_n_recomb": (n_cells_do_recomb / n_cells * 100) if n_cells > 0 else 0.0,
            "rate_n_homologous_recomb": (n_cells_do_homologous_recomb / n_cells * 100) if n_cells > 0 else 0.0,
            "rate_n_heterologous_recomb": (n_cells_do_heterologous_recomb / n_cells * 100) if n_cells > 0 else 0.0,
            "avg_t_recomb": _safe_stat(t_recomb_vals, np.nanmean),
        }

        if donor_row is not None and donors:
            for d in donors:
                n_cells_recomb_on_d = int(np.count_nonzero(donor_row.values == str(d)))
                recomb_summary[f"{d}_recomb_rate"] = (n_cells_recomb_on_d / n_cells * 100) if n_cells > 0 else 0.0

    res.update(recomb_summary)
    # Final rounding for floats
    res = {k: (round(v, 5) if isinstance(v, float) and not np.isnan(v) else v) for k, v in res.items()}
    return res


# ----------------
# Plotting
# ----------------
def _variant_label_from_dirname(dirname: str) -> str:
    m = re.match(r"^\\d{4}-\\d{2}-\\d{2}-(.+)$", dirname)
    return m.group(1) if m else dirname


def _plot_bars(df: pd.DataFrame, outdir: Path, fmt: str = "png", width: float = 0.8) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    variants = df.index.tolist()

    for metric in df.columns:
        vals = df[metric].to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(variants)), 5.0))
        ax.bar(np.arange(len(variants)), vals, width=width)
        ax.set_xticks(np.arange(len(variants)))
        ax.set_xticklabels(variants, rotation=45, ha="right")
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(metric.replace("_", " "))
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
        fig.tight_layout()
        outpath = outdir / f"{metric}.{fmt}"
        fig.savefig(outpath, bbox_inches="tight")
        plt.close(fig)


# ----------------
# Main run
# ----------------
def run(
    batch_root_dir: str,
    *,
    output_dir: Optional[str] = None,
    figure_format: str = "png",
    metrics_to_plot: Optional[List[str]] = None
) -> Dict[str, str]:
    """
    Compare single-simulation sub-batches inside a batch root directory.

    This version computes metrics using the same formulas and naming as stats.process_single_stats,
    but without parameters and with donors inferred from data.
    """
    batch_root = Path(batch_root_dir).resolve()
    if not batch_root.exists():
        raise FileNotFoundError(f"Batch root not found: {batch_root}")

    outdir = Path(output_dir) if output_dir else (batch_root / "comparison")
    outdir.mkdir(parents=True, exist_ok=True)

    _print("INFO", f"Scanning sub-batches in: {batch_root}")
    subbatches = _discover_subbatches(batch_root)
    if not subbatches:
        _print("WARN", "No sub-batches matching 'YYYY-MM-DD-*' were found.")
        return {}

    table: Dict[str, Dict[str, float]] = {}

    for sb in subbatches:
        label = _variant_label_from_dirname(sb.name)
        filament, rec_dir = _infer_filament_and_records_dir(sb)
        if filament is None or rec_dir is None:
            _print("WARN", f"Skipping {sb.name}: could not find records and filament.")
            continue

        stats_path  = rec_dir / f"{filament}_summary_stats.tsv"
        dloops_path = rec_dir / f"{filament}_dloops.tsv"

        if not stats_path.exists() or not dloops_path.exists():
            _print("WARN", f"Skipping {sb.name}: missing {stats_path.name} or {dloops_path.name}.")
            continue

        try:
            df_stats  = pd.read_csv(stats_path, sep="\t", low_memory=True, index_col=0)
            df_dloops = pd.read_csv(dloops_path, sep="\t", low_memory=True)
        except Exception as e:
            _print("ERROR", f"Failed reading TSVs for {sb.name}: {e}")
            continue

        # Infer n_cells (from stats, else columns count)
        if "n_cells" in df_stats.index:
            n_cells = int(_safe_stat(_get_vals(df_stats, "n_cells"), np.nanmax))
        else:
            n_cells = len(df_stats.columns)

        metrics = _process_single_stats_like(df_stats, df_dloops, n_cells=n_cells)
        table[label] = metrics

        _print("INFO", f"Loaded {label} (filament={filament}).")

    if not table:
        _print("WARN", "No comparable variants collected.")
        return {}

    df_cmp = pd.DataFrame.from_dict(table, orient="index").sort_index()
    cmp_tsv = outdir / "comparison_metrics.tsv"
    df_cmp.to_csv(cmp_tsv, sep="\t")
    _print("DONE", f"Wrote table: {cmp_tsv}")


    # Default subset aligned with stats naming
    default_subset = [
        "rate_cell_making_dloop",
        "rate_cell_making_homologous_dloop",
        "rate_cell_making_heterologous_dloop",
        "rate_n_homologous_dloops",
        "rate_n_heterologous_dloops",
        "avg_n_dloop_per_cell",
        "avg_n_homologous_dloop_per_cell",
        "avg_n_heterologous_dloop_per_cell",
        "avg_dloop_size",
        "avg_dloop_stay",
        "avg_t_1st_dloop",
        "avg_t_1st_homologous_dloop",
        "avg_t_1st_heterologous_dloop",
        "rate_n_recomb",
        "rate_n_homologous_recomb",
        "rate_n_heterologous_recomb",
        "avg_t_recomb",
    ]
    subset = metrics_to_plot or [m for m in default_subset if m in df_cmp.columns]

    if subset:
        _plot_bars(df_cmp.loc[:, subset], outdir=outdir, fmt=figure_format)
        _print("DONE", f"Generated {len(subset)} bar plots in: {outdir}")

    return {
        "table": str(cmp_tsv),
        "plots_dir": str(outdir),
    }

