from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

import genomatch.analysis.regression as reg
import genomatch.analysis.rf_importance as rf
import genomatch.analysis.sobol as sobol
import genomatch.utils as utils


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
    param_cols: List[str],
    aggr_to_exclude: List[str],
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
    excluded_cols = set(param_cols) | {"uid"}

    metrics: List[str] = []
    for c in df_stats.columns:
        if c in excluded_cols:
            continue
        if any(tok in c for tok in aggr_to_exclude):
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


# ---------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------


def main(
    batch_dir: str,
    *,
    stats_dir: Optional[str] = None,
    output_dir: Optional[str] = None,
    n_threads: int = 4,
    figure_format: str = "pdf",

    # Toggles
    do_sobol: bool = True,
    do_anova: bool = True,
    do_ulm: bool = True,
    do_gam: bool = True,
    do_rf_importance: bool = True,
    do_summarize_impact: bool = True,
    do_delta: bool = False,  # placeholder for future Delta implementation

    # RF knobs
    rf_n_estimators: int = 200,
    rf_max_depth: Optional[int] = None,
    rf_min_samples_leaf: int = 5,
    rf_importance_method: str = "permutation",
    rf_importance_n_repeats: int = 3,
    rf_importance_max_features: str | float = "log2",
    rf_plot_pdp: bool = True,
    rf_plot_shap: bool = True,
    rf_plot_heatmap: bool = True,
    rf_pdp_top_n: int = 10,
    rf_shap_n_samples: int = 1000,
    rf_scale_inputs: bool = False,
    rf_random_state: int = 42,
    rf_parallel_mode: str = "across",  # "across" | "within" | "auto"
    rf_perm_share: float = 0.0,
    rf_force_retrain: bool = False,
) -> None:
    """
    Run global sensitivity analyses from pre-computed unified stats.

    This script assumes that:
      - parameters_space.tsv is present in batch_dir,
      - stats.py has already run and produced:
          * stats_summary.tsv
          * optionally subsampled_{s}_individual_stats.tsv

    It then:
      - runs ANOVA (on sub-sampled individual cells, if available),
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

    # Aggregate tokens to exclude in some metric selections
    aggr_to_exclude = ["median", "std"]

    # ------------------------------------------------------------------
    # Load unified aggregated stats from stats.py
    # ------------------------------------------------------------------
    df_stats_path = stats_dir_path / "stats_summary.tsv"

    if not df_stats_path.is_file():
        raise FileNotFoundError(f"Missing unified aggregated stats: {df_stats_path}")

    df_stats = pd.read_csv(df_stats_path, sep="\t", index_col=0)

    print(f"[SENS] Loaded unified aggregated stats: {df_stats.shape}")

    # ------------------------------------------------------------------
    # Prepare RF parallel plan
    # ------------------------------------------------------------------
    if rf_parallel_mode not in {"across", "within", "auto"}:
        rf_parallel_mode_use = "across"
    else:
        rf_parallel_mode_use = rf_parallel_mode

    plan_rf = rf.make_parallel_plan(
        n_threads=n_threads,
        parallel_mode=rf_parallel_mode_use,
        perm_share=rf_perm_share,
    )

    # ------------------------------------------------------------------
    # Sub-sampled individual cell table for ANOVA (if available)
    # ------------------------------------------------------------------
    sub_stats_path, s_sub = _find_subsample_file(stats_dir_path)

    df_sub_stats: Optional[pd.DataFrame] = None

    if sub_stats_path is not None:
        print(f"[SENS] Found sub-sampled individual stats table: {sub_stats_path}")
        df_sub_stats = pd.read_csv(sub_stats_path, sep="\t")
    else:
        print("[SENS][WARN] No sub-sampled individual stats table found; ANOVA will be skipped.")

    # ------------------------------------------------------------------
    # ANOVA (individual cells, sub-sampled)
    # ------------------------------------------------------------------
    if do_anova:
        if df_sub_stats is not None and not df_sub_stats.empty:
            suffix = f"sub{s_sub}" if s_sub is not None else "sub"
            anova_out = analysis_dir / f"anova_on_stats_{suffix}_indiv.tsv"
            print(f"[SENS] Running ANOVA on sub-sampled individual stats → {anova_out}")
            reg.anova(
                df_long=df_sub_stats,
                changing_params=changing_params,
                output_path=str(anova_out),
            )
        else:
            print("[SENS][ANOVA] Skipped ANOVA (no sub-sampled stats dataframe).")

    # ------------------------------------------------------------------
    # ULM (aggregated)
    # ------------------------------------------------------------------
    if do_ulm:
        ulm_out = analysis_dir / "ulm_on_stats_aggr_summary.tsv"

        print(f"[SENS] Running ULM on unified aggregated stats → {ulm_out}")
        reg.univar_lm(
            df_params=df_params,
            df_stats_dloops=df_stats,  # unified stats, kept for backward compat of function signature
            output_path=str(ulm_out),
            correction="fdr_bh",
            alpha=0.005,
        )

    # ------------------------------------------------------------------
    # GAM (aggregated)
    # ------------------------------------------------------------------
    if do_gam:
        gam_out = analysis_dir / "gam_on_stats_aggr_summary.tsv"

        print(f"[SENS] Running GAM on unified aggregated stats → {gam_out}")
        reg.gam_model(
            df_params=df_params,
            df_stats=df_stats,
            output_path=str(gam_out),
        )

    # ------------------------------------------------------------------
    # Random Forest importance (aggregated)
    # ------------------------------------------------------------------
    if do_rf_importance:
        print("[SENS] Random Forest importance on unified aggregated stats")

        rf_cache_dir = analysis_dir / "rf_cache"
        rf_cache_dir.mkdir(parents=True, exist_ok=True)

        metric_cols = _pick_metrics(
            df_stats=df_stats,
            param_cols=param_cols,
            aggr_to_exclude=aggr_to_exclude,
        )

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
            persist_models=True,
            cache_dir=rf_cache_dir,
            scale_inputs=rf_scale_inputs,
            random_state=rf_random_state,
            force_retrain=rf_force_retrain,
        )

        print("  • Training/Loading RF on unified aggregated stats…")
        rf.rf_importance_aggr(
            df=df_stats,
            metric_cols=metric_cols,
            name="rf_importance_on_stats_aggr",
            output_dir=analysis_dir,
            **rf_common,
        )

    # ------------------------------------------------------------------
    # Sobol (aggregated)
    # ------------------------------------------------------------------
    if do_sobol:
        metric_cols = _pick_metrics(
            df_stats=df_stats,
            param_cols=param_cols,
            aggr_to_exclude=aggr_to_exclude,
        )

        sens_out = analysis_dir / "sobol_delta_range_ratio_summary_aggr.tsv"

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

        rf_path = analysis_dir / "rf_importance_on_stats_aggr.tsv"
        sobol_path = analysis_dir / "sobol_delta_range_ratio_summary_aggr.tsv"
        gam_path = analysis_dir / "gam_on_stats_aggr_summary.tsv"
        ulm_path = analysis_dir / "ulm_on_stats_aggr_summary.tsv"

        anova_candidates = sorted(analysis_dir.glob("anova_on_stats_*_indiv.tsv"))
        anova_path = anova_candidates[0] if anova_candidates else None

        summary_path = analysis_dir / "sensibility_summary_stats.tsv"

        print("  • Combining [ANOVA, RF, Sobol, GAM, ULM] for unified stats…")
        utils.summarize_top_parameters_simple(
            rf_df_or_path=rf_path if rf_path.is_file() else None,
            anova_df_or_path=anova_path if anova_path is not None else None,
            sensitivity_df_or_path=sobol_path if sobol_path.is_file() else None,
            gam_df_or_path=gam_path if gam_path.is_file() else None,
            ulm_df_or_path=ulm_path if ulm_path.is_file() else None,
            output_path=str(summary_path),
            top_n=5,
            aggr_to_exclude=aggr_to_exclude,
            overwrite=True,
        )

    print("[SENS] Done.")


# ---------------------------------------------------------------------
# Simple script usage
# ---------------------------------------------------------------------

if __name__ == "__main__":
    # Example usage: edit these constants and run the script.
    BATCH_DIR = "/home/adminico/Documents/projects-data/genomatch/HPC/sobol/M4-2025-12-16"

    # Where stats.py wrote its outputs
    STATS_DIR = BATCH_DIR + "/analysis/statistics"

    # Where to write sensitivity outputs
    OUTPUT_DIR = BATCH_DIR + "/analysis/sensitivity"

    FIGURE_FORMAT = "pdf"
    N_THREADS = 8

    main(
        batch_dir=BATCH_DIR,
        stats_dir=STATS_DIR,
        output_dir=OUTPUT_DIR,
        n_threads=N_THREADS,
        figure_format=FIGURE_FORMAT,

        # toggles
        do_sobol=True,
        do_anova=True,
        do_ulm=True,
        do_gam=True,
        do_rf_importance=True,
        do_summarize_impact=True,
        do_delta=False,

        # RF knobs
        rf_n_estimators=200,
        rf_max_depth=None,
        rf_min_samples_leaf=5,
        rf_importance_method="permutation",
        rf_importance_n_repeats=3,
        rf_importance_max_features="log2",
        rf_plot_pdp=True,
        rf_plot_shap=True,
        rf_plot_heatmap=True,
        rf_pdp_top_n=10,
        rf_shap_n_samples=1000,
        rf_scale_inputs=False,
        rf_random_state=42,
        rf_parallel_mode="across",
        rf_perm_share=0.0,
        rf_force_retrain=False,
    )
