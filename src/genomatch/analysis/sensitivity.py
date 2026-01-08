from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap, BoundaryNorm

import genomatch.analysis.regression as reg
import genomatch.analysis.rf_importance as rf
import genomatch.analysis.sobol as sobol


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------


def _detect_changing_params(df_params: pd.DataFrame) -> Dict[str, List[float]]:
    """
    Detect parameters that actually vary in the design.

    We ignore columns that are purely metadata / fixed:
    - uid
    - n_cells
    - capture_every
    """
    ignore_keys = ["uid", "n_cells", "capture_every", "seed_zero"]

    changing_params: Dict[str, List[float]] = {
        col: sorted(df_params[col].dropna().unique().tolist())
        for col in df_params.columns
        if df_params[col].nunique(dropna=True) > 1 and col not in ignore_keys
    }

    return changing_params


def _pick_metrics(
    df_stats: pd.DataFrame,
    df_params: pd.DataFrame
) -> List[str]:
    """
    Select metric columns from the unified stats_summary dataframe.

    A metric column:
      - is not one of the parameter columns,
      - is not 'uid',
      - does not contain any token from aggr_to_exclude in its name
        (e.g. 'median', 'std').

    This is used to decide which outputs to feed into RF and Sobol.
    """
    excluded_cols = set(df_params.columns) | {"uid"}

    metrics: List[str] = []
    for c in df_stats.columns:
        if c in excluded_cols:
            continue
        metrics.append(c)

    return metrics


def _find_subsample_file(stats_dir: Path) -> Tuple[Optional[Path], Optional[int]]:
    """
    Find a sub-sampled long-format file produced by stats.py.

    Expected pattern:
        subsampled_{s}_individual_stats.tsv

    where:
        - {s} is an integer (approx. cells per UID).

    Returns
    -------
    path : Path | None
        First matching file, or None if not found.
    s    : int | None
        Parsed sub-sample size if it can be extracted from filename,
        otherwise None.
    """
    pattern = "subsampled_*_individual_stats.tsv"
    matches = sorted(stats_dir.glob(pattern))
    if not matches:
        return None, None

    path = matches[0]
    name = path.name

    # Expected: subsampled_{s}_individual_stats.tsv
    parts = name.split("_")
    s_val: Optional[int] = None
    if len(parts) >= 2:
        try:
            s_val = int(parts[1])
        except ValueError:
            s_val = None

    return path, s_val

def _summarize_top_parameters_simple(
    rf_df_or_path,
    sensitivity_df_or_path,
    gam_df_or_path=None,
    ulm_df_or_path=None,
    output_path: str | None = None,
    top_n: int = 5,
    aggr_to_exclude: List[str] = None,
    overwrite: bool = False,
    n_methods_min: int = 4,
) -> bool:
    """
    Minimal consensus summary across methods.
    - RF:    importance_rel         -> 'rf'
    - Sobol: sobol_first_order_index-> 'sobol'
    - Delta: delta_borgonovo        -> 'delta'
    - Range: range_ratio            -> 'range'
    - GAM:   share_var or share_delta_r2 -> 'gam' (prefer share_var)
    - ULM:   r2_adj                 -> 'ulm'
    """

    def _load(obj, name):
        if obj is None:
            return None
        if isinstance(obj, pd.DataFrame):
            return obj.copy()
        p = Path(str(obj))
        if not p.exists():
            print(f"[WARN] {name} not found: {p}")
            return None
        try:
            return pd.read_csv(p, sep="\t")
        except Exception as e:
            print(f"[WARN] Could not read {name} at {p}: {e}")
            return None

    def _get_top_params(df, method_col, value_col, ascending=False):
        top_records = []
        for metric, group in df.groupby("metric"):
            sorted_group = group.sort_values(by=value_col, ascending=ascending).head(top_n)
            for _, row in sorted_group.iterrows():
                top_records.append((metric, row["param"], row[value_col]))
        return pd.DataFrame(top_records, columns=["metric", "param", method_col])

    rf   = _load(rf_df_or_path, "RF")
    sens = _load(sensitivity_df_or_path, "Sensitivity")
    gam  = _load(gam_df_or_path, "GAM")
    ulm  = _load(ulm_df_or_path, "ULM")

    # --- Extract top N by method ---
    rf_top      = _get_top_params(rf,   "rf_importance", "importance_rel")
    sobol_top   = _get_top_params(sens, "sobol", "sobol_first_order_index")
    delta_top   = _get_top_params(sens, "delta", "delta_borgonovo")
    range_top   = _get_top_params(sens, "range_ratio", "range_ratio")
    gam_top     = _get_top_params(gam,  "gam_var", "share_var" if "share_var" in gam.columns else "share_delta_r2")
    ulm_top     = _get_top_params(ulm,  "ulm_r2_adj", "r2_adj" if "r2_adj" in ulm.columns else "r2")

    # --- Merge all ---
    df_all = rf_top.merge(sobol_top,    on=["metric", "param"], how="outer")
    df_all = df_all.merge(delta_top,    on=["metric", "param"], how="outer")
    df_all = df_all.merge(range_top,    on=["metric", "param"], how="outer")
    df_all = df_all.merge(gam_top,      on=["metric", "param"], how="outer")
    df_all = df_all.merge(ulm_top,      on=["metric", "param"], how="outer")

    metrics_col = [c for c in df_all.columns if c not in ("metric", "param")]

    if aggr_to_exclude is not None and len(aggr_to_exclude) > 0:
        # Exclude unwanted aggregate metrics
        df_all = df_all[~df_all["metric"].str.contains('|'.join(aggr_to_exclude))]

    df_all = (
        df_all
        .groupby(["metric", "param"], as_index=False)
        .agg({
            "rf_importance":    "max",
            "sobol":            "max",
            "delta":            "max",
            "range_ratio":      "max",
            "gam_var":          "max",
            "ulm_r2_adj":       "max"
        })
    )

    # Count how many methods contributed
    df_all["n_methods"] = df_all[metrics_col].notna().sum(axis=1)
    df_all = df_all[df_all["n_methods"] > n_methods_min]

    # Rename column for consistency
    df_all.rename(columns={"metric_normalized": "metric"}, inplace=True)

    # Sort by metric then by consensus rank
    df_all = df_all.sort_values(
        by=["metric", "n_methods"] + metrics_col,
        ascending=[True, False] + [False] * len(metrics_col)
    )

    # Save to file if output_path is provided
    if output_path:
        output_path = Path(output_path)
        if not output_path.parent.exists():
            output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists() and not overwrite:
            print(f"[INFO ] Summary already exists at {output_path} → skipping write.")
            return False
        df_all.to_csv(output_path, sep="\t", index=False)
        print(f"[INFO ] Summary written to {output_path}")

    return True


def _run_consensus_grid(
    *,
    analysis_dir: Path,
    rf_path: Path,
    sobol_path: Path,
    gam_path: Path,
    ulm_path: Path,
    top_n_values: Sequence[int] = (3, 4, 5),
    n_methods_min_values: Sequence[int] = (0, 1, 2, 3, 4, 5, 6),
    plot_format: str = "pdf",
    overwrite: bool = True,
) -> None:
    """
    Generate summary TSV + consensus heatmap for a grid of (top_n, n_methods_min).

    Output files:
      - sensibility_summary_stats_top{top_n}_min{nmin}.tsv
      - consensus_n_methods_top{top_n}_min{nmin}.{plot_format}
    """

    analysis_dir = Path(analysis_dir)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    def maybe(p: Path) -> Path | None:
        return p if p is not None and p.is_file() else None

    rf_in = maybe(rf_path)
    sobol_in = maybe(sobol_path)
    gam_in = maybe(gam_path)
    ulm_in = maybe(ulm_path)

    if all(x is None for x in (rf_in, sobol_in, gam_in, ulm_in)):
        raise FileNotFoundError(
            "No input files found among RF/Sobol/GAM/ULM. "
            "Cannot build consensus summaries."
        )

    for top_n in top_n_values:
        if top_n <= 0:
            raise ValueError(f"Invalid top_n: {top_n}")

        for nmin in n_methods_min_values:
            if nmin < 0:
                raise ValueError(f"Invalid n_methods_min: {nmin}")

            tag = f"top{top_n}_min{nmin}"

            summary_dir = analysis_dir / "consensus_summaries"
            summary_dir.mkdir(parents=True, exist_ok=True)
            summary_path = summary_dir / f"sensibility_summary_stats_{tag}.tsv"

            _summarize_top_parameters_simple(
                rf_df_or_path=rf_in,
                sensitivity_df_or_path=sobol_in,
                gam_df_or_path=gam_in,
                ulm_df_or_path=ulm_in,
                output_path=str(summary_path),
                top_n=top_n,
                overwrite=overwrite,
                n_methods_min=nmin,
            )

            _plot_consensus_heatmaps(
                summary_tsv_or_df=summary_path,
                output_dir=analysis_dir / "plots",
                name=f"consensus_n_methods_{tag}",
                plot_format=plot_format,
            )

# ---------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------

def _plot_consensus_heatmaps(
    summary_tsv_or_df: str | Path | pd.DataFrame,
    output_dir: str | Path,
    name: str = "consensus_methods",
    *,
    plot_format: str = "pdf",
    min_consensus: int = 1,   # values < min_consensus are shown as grey
    max_consensus: int = 6,   # usually 6 methods
    cell_size: float = 0.32,  # inches per cell
) -> Dict[str, str]:
    """
    Plot a consensus heatmap from sensibility_summary_stats.tsv.

    Each cell shows the number of methods (0..max_consensus) agreeing that a parameter
    influences a metric. Optionally thresholded so that values below `min_consensus`
    are treated as 0 ("no robust consensus") and shown in light grey.

    Required columns in summary:
      - metric
      - param
      - n_methods
    """

    # --- Load
    if isinstance(summary_tsv_or_df, pd.DataFrame):
        df = summary_tsv_or_df.copy()
    else:
        df = pd.read_csv(Path(summary_tsv_or_df), sep="\t")

    required = {"metric", "param", "n_methods"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if max_consensus < 1:
        raise ValueError("max_consensus must be >= 1")
    if not (1 <= min_consensus <= max_consensus):
        raise ValueError("min_consensus must be in [1, max_consensus]")

    out_base = Path(output_dir)
    out_base.mkdir(parents=True, exist_ok=True)
    out_dir = out_base / "consensus_heatmaps"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.{plot_format}"

    # --- Pivot
    pivot = (
        df.pivot(index="metric", columns="param", values="n_methods")
        .fillna(0)
        .astype(int)
        .sort_index(axis=0)
        .sort_index(axis=1)
    )

    # --- Threshold: values below min_consensus become 0 (grey)
    mat = pivot.clip(lower=0, upper=max_consensus)
    if min_consensus > 1:
        mat = mat.where(mat >= min_consensus, 0).astype(int)

    # --- Figure size helper (near-square cells)
    def figsize_cells(
        n_rows: int,
        n_cols: int,
        *,
        cell_size: float,
        min_w: float = 8.0,
        min_h: float = 8.0,
        extra_w: float = 2.8,  # room for colorbar + labels
        extra_h: float = 1.5,
    ) -> Tuple[float, float]:
        fig_h = max(min_h, n_rows * cell_size + extra_h)
        fig_w = max(min_w, n_cols * cell_size + extra_w)
        return fig_w, fig_h

    # --- Discrete categorical palette
    # 0 (and <min_consensus) -> light grey
    # min_consensus..max_consensus -> distinct colors (not a gradient)
    distinct = {
        1: "#f1c40f",  # yellow
        2: "#9b59b6",  # purple
        3: "#e74c3c",  # red
        4: "#2ecc71",  # green
        5: "#3498db",  # blue
        6: "#e67e22",  # orange
    }
    grey = "#ecf0f1"

    colors = [grey]  # index 0
    for k in range(1, max_consensus + 1):
        if k < min_consensus:
            colors.append(grey)
        else:
            colors.append(distinct.get(k, "#34495e"))  # fallback

    cmap = ListedColormap(colors)
    bounds = np.arange(-0.5, max_consensus + 1.5, 1.0)
    norm = BoundaryNorm(bounds, cmap.N)

    # Colorbar ticks/labels: show "<min" then min..max
    ticks = [0] + list(range(min_consensus, max_consensus + 1))
    ticklabels = (
        [f"<{min_consensus}" if min_consensus > 1 else "0"]
        + [str(k) for k in range(min_consensus, max_consensus + 1)]
    )

    # --- Draw
    fig_w, fig_h = figsize_cells(mat.shape[0], mat.shape[1], cell_size=cell_size)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        mat,
        ax=ax,
        cmap=cmap,
        norm=norm,
        vmin=0,
        vmax=max_consensus,
        square=False,
        linewidths=0.30,
        linecolor="white",
        cbar_kws={
            "label": "Consensus (# methods)",
            "shrink": 0.85,
            "pad": 0.02,
            "aspect": 25,
            "ticks": ticks,
        },
    )

    # enforce colorbar tick labels
    cbar = ax.collections[0].colorbar
    cbar.set_ticklabels(ticklabels)

    # X/Y ticks: show all
    ax.set_xticks(np.arange(mat.shape[1]) + 0.5)
    ax.set_yticks(np.arange(mat.shape[0]) + 0.5)
    ax.set_xticklabels(mat.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(mat.index.astype(str), rotation=0, fontsize=8)
    ax.yaxis.set_major_locator(plt.FixedLocator(np.arange(mat.shape[0]) + 0.5))
    ax.xaxis.set_major_locator(plt.FixedLocator(np.arange(mat.shape[1]) + 0.5))

    title = "Consensus across methods — all metrics"
    if min_consensus > 1:
        title += f" (threshold: ≥{min_consensus})"
    ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlabel("")
    ax.set_ylabel("")

    fig.tight_layout()
    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)

    return {"all": str(out_path)}

# ---------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------


def main(
    batch_dir: str,
    *,
    stats_dir: Optional[str] = None,
    stats_lite: bool = True,
    output_dir: Optional[str] = None,
    n_threads: int = 4,
    figure_format: str = "pdf",

    # Toggles
    do_sobol: bool = True,
    do_ulm: bool = True,
    do_gam: bool = True,
    do_rf_importance: bool = True,
    do_summarize_impact: bool = True,
    do_delta: bool = False,  # placeholder for future Delta implementation

    # RF knobs
    rf_n_estimators=600,
    rf_max_depth = None,
    rf_min_samples_leaf = 2,
    rf_importance_method = "permutation",
    rf_importance_n_repeats = 16,
    rf_importance_max_features: str | float = "sqrt",
    rf_plot_pdp = True,
    rf_plot_shap = True,
    rf_plot_heatmap = True,
    rf_pdp_top_n = 6,
    rf_shap_n_samples = 1500,
    rf_scale_inputs = False,
    rf_random_state = 42,
    rf_parallel_mode = "across",
    rf_perm_share = 0.0,
) -> None:
    """
    Run global sensitivity analyses from pre-computed unified stats.

    This script assumes that:
      - parameters_space.tsv is present in batch_dir,
      - stats.py has already run and produced:
          * stats_summary.tsv
          * optionally subsampled_{s}_individual_stats.tsv

    It then:
      - runs univariate linear models (ULM) on aggregated stats,
      - fits GAMs on aggregated stats,
      - trains Random Forests and computes permutation importances,
      - computes Sobol sensitivity indices,
      - summarizes cross-method parameter impacts.
    """
    batch_dir_path = Path(batch_dir).expanduser().resolve()
    if not batch_dir_path.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir_path}")

    # Where stats were written
    if stats_dir is None:
        # Default convention consistent with stats.py __main__
        stats_dir_path = batch_dir_path / "analysis" / "statistics"
    else:
        stats_dir_path = Path(stats_dir).expanduser().resolve()

    if not stats_dir_path.is_dir():
        raise FileNotFoundError(f"Stats directory not found: {stats_dir_path}")

    # Where to write sensitivity outputs
    if output_dir is None:
        analysis_dir = batch_dir_path / "analysis" / "sensitivity"
    else:
        analysis_dir = Path(output_dir).expanduser().resolve()

    analysis_dir.mkdir(parents=True, exist_ok=True)

    print(f"[SENS] Batch dir   : {batch_dir_path}")
    print(f"[SENS] Stats dir   : {stats_dir_path}")
    print(f"[SENS] Output dir  : {analysis_dir}")
    print(f"[SENS] Threads     : {n_threads}/{os.cpu_count()}")

    # ------------------------------------------------------------------
    # Load parameter space and detect changing parameters
    # ------------------------------------------------------------------
    params_path = batch_dir_path / "parameters_space.tsv"
    if not params_path.is_file():
        raise FileNotFoundError(f"parameters_space.tsv not found in {batch_dir_path}")

    df_params = pd.read_csv(params_path, sep="\t")
    changing_params = _detect_changing_params(df_params)
    param_cols = list(changing_params.keys())

    print(f"[SENS] Detected {len(param_cols)} varying parameter(s): {param_cols}")

    # ------------------------------------------------------------------
    # Load unified aggregated stats from stats.py
    # ------------------------------------------------------------------
    if stats_lite:
        print("[SENS] Using lite stats (less metrics key, only essential ones).")
        df_stats_path = stats_dir_path / "stats_summary_lite.tsv"
    else:
        df_stats_path = stats_dir_path / "stats_summary.tsv"

    if not df_stats_path.is_file():
        raise FileNotFoundError(f"Missing unified aggregated stats: {df_stats_path}")

    df_stats = pd.read_csv(df_stats_path, sep="\t", index_col=0)
    metric_cols = _pick_metrics(
        df_stats=df_stats,
        df_params=df_params
    )

    print(f"[SENS] Loaded unified aggregated stats: {df_stats.shape}")

    # ------------------------------------------------------------------
    # ULM (aggregated)
    # ------------------------------------------------------------------
    if do_ulm:
        ulm_out = analysis_dir / "ulm_on_stats.tsv"

        print(f"[SENS] Running ULM on unified aggregated stats → {ulm_out}")
        reg.univar_lm(
            params=param_cols,
            df_stats_dloops=df_stats,  # unified stats, kept for backward compat of function signature
            output_path=str(ulm_out),
            correction="fdr_bh",
            alpha=0.005,
        )

    # ------------------------------------------------------------------
    # GAM (aggregated)
    # ------------------------------------------------------------------
    if do_gam:
        gam_out = analysis_dir / "gam_on_stats.tsv"

        print(f"[SENS] Running GAM on unified aggregated stats → {gam_out}")
        reg.gam_model(
            params=param_cols,
            df_stats=df_stats,
            output_path=str(gam_out),
        )

    # ------------------------------------------------------------------
    # Random Forest importance (aggregated)
    # ------------------------------------------------------------------

    # Prepare RF parallel plan
    if rf_parallel_mode not in {"across", "within", "auto"}:
        rf_parallel_mode_use = "across"
    else:
        rf_parallel_mode_use = rf_parallel_mode

    plan_rf = rf.make_parallel_plan(
        n_threads=n_threads,
        parallel_mode=rf_parallel_mode_use,
        perm_share=rf_perm_share,
    )

    if do_rf_importance:
        print("[SENS] Random Forest importance on unified aggregated stats")

        rf_common = dict(
            param_cols=param_cols,
            n_estimators=rf_n_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=rf_min_samples_leaf,
            max_features=rf_importance_max_features,
            importance_method=rf_importance_method,
            n_repeats=rf_importance_n_repeats,
            plot_pdp=rf_plot_pdp,
            plot_shap=rf_plot_shap,
            plot_heatmap=rf_plot_heatmap,
            plot_format=figure_format,
            pdp_top_k=rf_pdp_top_n,
            shap_sample=rf_shap_n_samples,
            metrics_n_jobs=plan_rf["metrics_n_jobs"],
            rf_n_jobs=plan_rf["rf_n_jobs"],
            perm_n_jobs=plan_rf["perm_n_jobs"],
            scale_inputs=rf_scale_inputs,
            random_state=rf_random_state,
        )

        print("  • Training RF on unified aggregated stats…")
        rf.rf_importance_aggr(
            df=df_stats,
            metric_cols=metric_cols,
            name="rf_importance",
            output_dir=analysis_dir,
            **rf_common,
        )

    # ------------------------------------------------------------------
    # Sobol (aggregated)
    # ------------------------------------------------------------------
    if do_sobol:
        sens_out = analysis_dir / "sobol_delta_range_ratio.tsv"

        print(f"[SENS] Running Sobol sensitivity on unified aggregated stats → {sens_out}")
        sobol.compute_sensitivity_indices(
            df=df_stats,
            param_cols=param_cols,
            metric_cols=metric_cols,
            output_path=str(sens_out),
        )

    # ------------------------------------------------------------------
    # Delta (placeholder)
    # ------------------------------------------------------------------
    if do_delta:
        # Not wired yet; reserved for future Borgonovo Delta implementation.
        print("[SENS][Delta] Delta sensitivity is not implemented yet. Skipping.")

    # ------------------------------------------------------------------
    # Cross-method impact summary (unified)
    # ------------------------------------------------------------------
    if do_summarize_impact:
        print("[SENS] Summarizing impact across methods (unified)…")

        rf_path = analysis_dir / "rf_importance.tsv"
        sobol_path = analysis_dir / "sobol_delta_range_ratio.tsv"
        gam_path = analysis_dir / "gam_on_stats.tsv"
        ulm_path = analysis_dir / "ulm_on_stats.tsv"

        print("  • Combining [RF, Sobol, GAM, ULM] for unified stats…")

        _run_consensus_grid(
            analysis_dir=analysis_dir,
            rf_path=rf_path,
            sobol_path=sobol_path,
            gam_path=gam_path,
            ulm_path=ulm_path,
            top_n_values=(3, 4, 5),
            n_methods_min_values=(0, 1, 2, 3, 4, 5),
            plot_format=figure_format,
            overwrite=True,
        )

    print("[SENS] Done.")


# ---------------------------------------------------------------------
# Simple script usage
# ---------------------------------------------------------------------

if __name__ == "__main__":

    # Example usage: edit these constants and run the script.
    BATCH_DIR = "/home/nicolas/Documents/projects-data/genomatch/HPC/2025-12-18-18-18-27"

    # Where stats.py wrote its outputs
    STATS_DIR = BATCH_DIR + "/analysis/statistics"

    # Where to write sensitivity outputs
    OUTPUT_DIR = BATCH_DIR + "/analysis/sensitivity"

    FIGURE_FORMAT = "pdf"
    N_THREADS = 12

    main(
        batch_dir                   = BATCH_DIR,
        stats_dir                   = STATS_DIR,
        stats_lite                  = True,
        output_dir                  = OUTPUT_DIR,
        n_threads                   = N_THREADS,
        figure_format               = FIGURE_FORMAT,

        # toggles
        do_sobol                    = False,
        do_ulm                      = False,
        do_gam                      = False,
        do_rf_importance            = False,
        do_delta                    = False,
        do_summarize_impact         = True,

        # RF knobs
        rf_n_estimators             = 600,
        rf_max_depth                = None,
        rf_min_samples_leaf         = 4,
        rf_importance_method        = "permutation",
        rf_importance_n_repeats     = 12,
        rf_importance_max_features  = "sqrt",
        rf_plot_pdp                 = False,
        rf_plot_shap                = False,
        rf_plot_heatmap             = True,
        rf_pdp_top_n                = 6,
        rf_shap_n_samples           = 1000,
        rf_scale_inputs             = False,
        rf_random_state             = 42,
        rf_parallel_mode            = "across",
        rf_perm_share               = 0.0,
    )
