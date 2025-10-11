

from pathlib import Path
from typing import Dict, List, Tuple, Optional
import re
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


HEADER = "[CMP] :: "

def _print(level: str, msg: str) -> None:
    tag = f"[{level.upper():<5}]"
    print(f"{HEADER}{tag} : {msg}", flush=True)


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
    # find UID directory (digits)
    uid_dirs = [d for d in subbatch.iterdir() if d.is_dir() and d.name.isdigit()]
    if not uid_dirs:
        return None, None
    # prefer first if multiple (shouldn't happen, but be robust)
    sim_dir = sorted(uid_dirs)[0]
    rec_dir = sim_dir / "records"
    if not rec_dir.exists():
        return None, None

    # infer filament by scanning *_summary_stats.tsv
    cand = list(rec_dir.glob("*_summary_stats.tsv"))
    if not cand:
        return None, None
    fname = cand[0].name
    # e.g., LY_summary_stats.tsv -> LY
    filament = fname.replace("_summary_stats.tsv", "")
    return filament, rec_dir


def _compute_metrics_from_records(df_stats: pd.DataFrame, df_dloops: pd.DataFrame, n_cells: Optional[int] = None) -> Dict[str, float]:
    """
    Compute a compact, comparable set of metrics for a variant.

    We intentionally compute metrics similar to those produced in analysis.stats.process_single_stats(),
    but in a single-variant (already aggregated) context.

    Returned keys are stable snake_case names suitable for columns and plot filenames.
    """
    # Sanitize indexes as in other modules (rows are metrics, columns are cells)
    df_stats = df_stats.copy()
    df_stats.index = df_stats.index.astype(str)

    # Cells count (fallback to max column index + 1 if not provided)
    if n_cells is None:
        try:
            # Some tables have "n_cells" recorded in stats; if not, infer from columns
            if "n_cells" in df_stats.index:
                n_cells = int(_safe_stat(_get_vals(df_stats, "n_cells"), np.nanmax))
            else:
                n_cells = len(df_stats.columns)
        except Exception:
            n_cells = len(df_stats.columns)

    # Select useful aggregates
    # Quantities
    vals_n_dloops      = _get_vals(df_stats, "n_dloops")
    vals_n_hom_dloops  = _get_vals(df_stats, "n_homologous_dloops")
    vals_n_het_dloops  = _get_vals(df_stats, "n_heterologous_dloops")

    n_dloops           = _safe_sum(vals_n_dloops)
    n_hom_dloops       = _safe_sum(vals_n_hom_dloops)
    n_het_dloops       = _safe_sum(vals_n_het_dloops)

    # Per-cell rates
    cells_making_dloop            = (pd.to_numeric(df_stats.loc["n_dloops"], errors="coerce") > 0).sum() if "n_dloops" in df_stats.index else 0
    cells_making_homologous_dloop = (pd.to_numeric(df_stats.loc["n_homologous_dloops"], errors="coerce") > 0).sum() if "n_homologous_dloops" in df_stats.index else 0
    cells_making_heterologous_dloop = (pd.to_numeric(df_stats.loc["n_heterologous_dloops"], errors="coerce") > 0).sum() if "n_heterologous_dloops" in df_stats.index else 0

    rate_cell_making_dloop            = (cells_making_dloop / n_cells * 100) if n_cells > 0 else np.nan
    rate_cell_making_homologous_dloop = (cells_making_homologous_dloop / n_cells * 100) if n_cells > 0 else np.nan
    rate_cell_making_heterologous_dloop = (cells_making_heterologous_dloop / n_cells * 100) if n_cells > 0 else np.nan

    # Ratios
    rate_n_homologous_dloops = (n_hom_dloops / n_dloops * 100) if n_dloops > 0 else np.nan
    rate_n_heterologous_dloops = (n_het_dloops / n_dloops * 100) if n_dloops > 0 else np.nan

    # Averages from df_dloops (row-wise table with columns 'size', 'period', 'donor', ...)
    df_dloops = df_dloops.copy()
    # Keep numeric, ignore NaNs
    avg_dloop_size            = _safe_stat(df_dloops.get("size", []), np.nanmean)
    avg_dloop_stay            = _safe_stat(df_dloops.get("period", []), np.nanmean)
    # First-event times (from df_stats rows)
    avg_t_1st_dloop           = _safe_stat(_get_vals(df_stats, "t_1st_dloop"), np.nanmean)
    avg_t_1st_homologous      = _safe_stat(_get_vals(df_stats, "t_1st_homologous_dloop"), np.nanmean)
    avg_t_1st_heterologous    = _safe_stat(_get_vals(df_stats, "t_1st_heterologous_dloop"), np.nanmean)

    # Per-cell averages
    avg_n_dloop_per_cell      = (n_dloops / n_cells) if n_cells > 0 else np.nan
    avg_n_hom_dloop_per_cell  = (n_hom_dloops / n_cells) if n_cells > 0 else np.nan
    avg_n_het_dloop_per_cell  = (n_het_dloops / n_cells) if n_cells > 0 else np.nan

    return {
        "cells_making_dloop_%":               float(rate_cell_making_dloop),
        "cells_making_homologous_%":          float(rate_cell_making_homologous_dloop),
        "cells_making_heterologous_%":        float(rate_cell_making_heterologous_dloop),
        "homologous_share_%":                 float(rate_n_homologous_dloops),
        "heterologous_share_%":               float(rate_n_heterologous_dloops),
        "avg_dloops_per_cell":                float(avg_n_dloop_per_cell),
        "avg_homologous_dloops_per_cell":     float(avg_n_hom_dloop_per_cell),
        "avg_heterologous_dloops_per_cell":   float(avg_n_het_dloop_per_cell),
        "avg_dloop_size_bp":                  float(avg_dloop_size),
        "avg_dloop_period_t":                 float(avg_dloop_stay),
        "avg_t_first_dloop":                  float(avg_t_1st_dloop),
        "avg_t_first_homologous":             float(avg_t_1st_homologous),
        "avg_t_first_heterologous":           float(avg_t_1st_heterologous),
        # Raw totals for context
        "total_dloops":                       float(n_dloops),
        "total_homologous_dloops":            float(n_hom_dloops),
        "total_heterologous_dloops":          float(n_het_dloops),
        "n_cells":                             int(n_cells),
    }


def _variant_label_from_dirname(dirname: str) -> str:
    """Strip YYYY-MM-DD- prefix"""
    m = re.match(r"^\d{4}-\d{2}-\d{2}-(.+)$", dirname)
    return m.group(1) if m else dirname


def _plot_bars(df: pd.DataFrame, outdir: Path, fmt: str = "png", width: float = 0.8) -> None:
    """
    One bar plot per metric (rows), variants on x-axis.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    # Ensure a stable variant order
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


def run(
    batch_root_dir: str,
    *,
    output_dir: Optional[str] = None,
    figure_format: str = "png",
    metrics_to_plot: Optional[List[str]] = None
) -> Dict[str, str]:
    """
    Compare single-simulation sub-batches inside a batch root directory.

    Parameters
    ----------
    batch_root_dir : str
        Path to the directory containing sub-batches like 'YYYY-MM-DD-Genome-Filament'.
    output_dir : str, optional
        Output directory for the comparison artifacts. Defaults to '<batch_root_dir>/comparison'.
    figure_format : str
        Matplotlib savefig format (e.g., 'png', 'pdf').
    metrics_to_plot : list of str, optional
        Subset of metric names to plot. By default, a sensible subset is used.

    Returns
    -------
    Dict[str, str]
        Paths of the primary artifacts generated.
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

    variants = []
    records  = []
    meta     = {}

    # Collect per-variant metrics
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

        metrics = _compute_metrics_from_records(df_stats, df_dloops, n_cells=None)
        table[label] = metrics

        variants.append(label)
        records.append(str(rec_dir))
        # store light meta
        meta[label] = {
            "subbatch": sb.name,
            "filament": filament,
            "records_dir": str(rec_dir),
        }
        _print("INFO", f"Loaded {label} (filament={filament}).")

    if not table:
        _print("WARN", "No comparable variants collected.")
        return {}

    # Build DataFrame (variants as rows)
    df_cmp = pd.DataFrame.from_dict(table, orient="index")
    # Save TSV
    cmp_tsv = outdir / "comparison_metrics.tsv"
    df_cmp.to_csv(cmp_tsv, sep="\t")
    _print("DONE", f"Wrote table: {cmp_tsv}")

    # Save meta
    meta_json = outdir / "comparison_meta.json"
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    _print("DONE", f"Wrote meta:  {meta_json}")

    # Choose default metrics subset for plotting
    default_subset = [
        "cells_making_dloop_%",
        "cells_making_homologous_%",
        "cells_making_heterologous_%",
        "homologous_share_%",
        "heterologous_share_%",
        "avg_dloops_per_cell",
        "avg_homologous_dloops_per_cell",
        "avg_heterologous_dloops_per_cell",
        "avg_dloop_size_bp",
        "avg_dloop_period_t",
        "avg_t_first_dloop",
        "avg_t_first_homologous",
        "avg_t_first_heterologous",
    ]
    subset = metrics_to_plot or [m for m in default_subset if m in df_cmp.columns]

    # Plot bars
    if subset:
        _plot_bars(df_cmp.loc[:, subset], outdir=outdir, fmt=figure_format)
        _print("DONE", f"Generated {len(subset)} bar plots in: {outdir}")

    return {
        "table": str(cmp_tsv),
        "meta": str(meta_json),
        "plots_dir": str(outdir),
    }

