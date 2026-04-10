"""
rf_importance_simple.py — Random-Forest importance without caching/metadata
==========================================================================
- Train one RandomForestRegressor per metric (no persistence).
- Compute feature importance (permutation or impurity).
- Optional diagnostics: PDP grids (1D + 2D) and SHAP summaries.
- Export a single TSV aggregation table.
- Optional heatmaps of relative importance across metrics.

Notes
-----
- SHAP is optional. If missing, SHAP plots are skipped.
- Avoid nested parallelism: parallelize across metrics OR within RF trees.
"""

from __future__ import annotations

# ============================================================================
# Stdlib
# ============================================================================
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Sequence, Union

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score

import genomatch.analysis.rf_plots as rf_plots

# Avoid hidden oversubscription (RF + BLAS)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


# ============================================================================
# Parallel plan helper
# ============================================================================

def make_parallel_plan(
    n_threads: int,
    parallel_mode: str | Literal["across", "within", "auto"] = "across",
    *,
    perm_share: float = 0.0,
) -> Dict[str, int]:
    """
    Return a safe (metrics_n_jobs, rf_n_jobs, perm_n_jobs) allocation.

    - "across": parallelize across metrics; each RF is single-threaded.
    - "within": one metric at a time; each RF uses many threads.
    - "auto"  : "across" if n_threads >= 4 else "within".

    We avoid nested parallelism.
    """
    n_threads = max(1, int(n_threads))

    if parallel_mode == "auto":
        parallel_mode = "across" if n_threads >= 4 else "within"

    if parallel_mode == "across":
        metrics_n = n_threads
        rf_n = 1
        perm_n = max(1, int(round(perm_share * n_threads))) if perm_share > 0 else 1
    elif parallel_mode == "within":
        metrics_n = 1
        rf_n = n_threads
        perm_n = max(1, min(4, int(round(perm_share * n_threads)))) if perm_share > 0 else 1
    else:  # pragma: no cover
        raise ValueError("parallel_mode must be 'across', 'within', or 'auto'")

    return {"metrics_n_jobs": metrics_n, "rf_n_jobs": rf_n, "perm_n_jobs": perm_n}


# ============================================================================
# Aggregation helpers
# ============================================================================

def _rf_aggregate_to_families(
    df_rf: pd.DataFrame,
    m2f: Dict[str, str],
    *,
    normalize_within_family: bool = True,
) -> pd.DataFrame:
    """
    Aggregate RF importance table (metric,param,importance_rel,...) to families.

    Output keeps the SAME schema as df_rf, but replaces 'metric' by the family name.
    We average importance_mean/std/rel across metrics inside each family.

    Important:
    - importance_rel is re-normalized within each family if normalize_within_family=True
      so values sum to 1 across params for a given family (nice for heatmaps).
    """

    df = df_rf.copy()
    df["family"] = df["metric"].map(m2f)
    df = df.dropna(subset=["family"])

    # Columns to average if present
    cols_mean = [c for c in ["importance_mean", "importance_std", "importance_rel", "r2_score", "rmse"] if c in df.columns]

    fam = (
        df.groupby(["family", "param"], as_index=False)[cols_mean]
          .mean()
    )

    # Normalize within family on importance_rel (recommended)
    if "importance_rel" in fam.columns and normalize_within_family:
        fam["importance_rel"] = fam.groupby("family")["importance_rel"].transform(
            lambda x: x / (float(x.sum()) + 1e-12)
        )

    # Rank per family using importance_rel if available else importance_mean
    rank_base = "importance_rel" if "importance_rel" in fam.columns else "importance_mean"
    fam["importance_rank"] = fam.groupby("family")[rank_base].rank(
        ascending=False, method="min"
    ).astype(int)

    # keep column name "metric" for plotting code compatibility
    fam = fam.rename(columns={"family": "metric"})
    fam = fam.sort_values(["metric", "importance_rank", "param"], ascending=[True, True, True])
    return fam


# ============================================================================
# Sanitization / preprocessing helpers
# ============================================================================


def _build_X(
    df: pd.DataFrame,
    param_cols: List[str],
    *,
    log_params: Optional[Sequence[str]] = None,
    log_base: float = 10.0,
    log_eps: float = 1e-12,
) -> pd.DataFrame:
    X = df[param_cols].copy()

    log_params = set(log_params or [])
    for p in param_cols:
        if p in log_params:
            # log on strictly positive
            x = X[p].astype(float).to_numpy()
            x = np.clip(x, log_eps, None)
            if log_base == 10.0:
                X[p] = np.log10(x)
            else:
                X[p] = np.log(x) / np.log(log_base)

    return X



# ============================================================================
# Model params + fitting
# ============================================================================

@dataclass
class RFParams:
    n_estimators: int = 300
    max_depth: Optional[int] = None
    min_samples_leaf: int = 5
    max_features: float | str = "log2"
    random_state: int = 42
    n_jobs: int = 1


def _fit_rf(X: pd.DataFrame, y: np.ndarray, params: RFParams) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        min_samples_leaf=params.min_samples_leaf,
        max_features=params.max_features,
        n_jobs=params.n_jobs,
        random_state=params.random_state,
    )
    model.fit(X, y)
    return model


# ============================================================================
# Per-metric runner
# ============================================================================

def _run_one_metric(
    metric                      : str,
    df                          : pd.DataFrame,
    param_cols                  : List[str],
    X_full                      : pd.DataFrame,
    out_dir                     : Path,
    params                      : RFParams,
    importance_method           : Literal["permutation", "impurity"],
    log_params                  : Optional[Sequence[str]],
    perm_n_jobs                 : int,
    n_repeats                   : int,
    plot_shap                   : bool,
    plot_pdp1d_grid             : bool,
    plot_pdp2d_grid             : bool,
    plot_pdp1d_shap_overlays    : bool,
    shap_sample                 : Optional[int],
    plot_format                 : str = "png"
) -> Tuple[List[Dict[str, Any]], Optional[pd.Series]]:
    # Drop rows with missing y or missing X
    dfx = df.dropna(subset=[metric] + param_cols)
    if dfx.empty:
        return [], None

    X = X_full.loc[dfx.index]
    y = dfx[metric].to_numpy(dtype=float)

    model = _fit_rf(X, y, params)

    # In-sample diagnostics (quick sanity checks)
    yhat = model.predict(X)
    r2 = float(r2_score(y, yhat))
    rmse = float(np.sqrt(mean_squared_error(y, yhat)))

    # Importance
    if importance_method == "permutation":
        perm = permutation_importance(
            model,
            X,
            y,
            n_repeats=int(n_repeats),
            random_state=int(params.random_state),
            n_jobs=int(perm_n_jobs),
        )
        imps = pd.Series(perm.importances_mean, index=param_cols)
        imps_std = pd.Series(perm.importances_std, index=param_cols)
    elif importance_method == "impurity":
        imps = pd.Series(model.feature_importances_, index=param_cols)
        imps_std = pd.Series(np.zeros_like(imps.values), index=param_cols)
    else:  # pragma: no cover
        raise ValueError("importance_method must be 'permutation' or 'impurity'")

    total = float(imps.sum()) + 1e-12
    order = imps.sort_values(ascending=False).index.tolist()

    records: List[Dict[str, Any]] = []
    for p in param_cols:
        records.append(
            {
                "metric": metric,
                "param": p,
                "importance_mean": float(imps[p]),
                "importance_std": float(imps_std[p]),
                "importance_rel": float(imps[p]) / total,
                "importance_rank": int(order.index(p) + 1),
                "r2_score": r2,
                "rmse": rmse,
            }
        )

    # Plots
    plots_dir = out_dir / "plots"
    pdp_1d_grid_dir = plots_dir / "pdp_1d_grid"
    pdp_2d_grid_dir = plots_dir / "pdp_2d_grid"
    shap_dir = plots_dir / "shap_summaries"
    pdp1d_shap_overlays_dir = plots_dir / "pdp_1d_shap_overlays"

    pdp_1d_grid_dir.mkdir(parents=True, exist_ok=True)
    pdp_2d_grid_dir.mkdir(parents=True, exist_ok=True)
    shap_dir.mkdir(parents=True, exist_ok=True)
    pdp1d_shap_overlays_dir.mkdir(parents=True, exist_ok=True)

    n_pdp1d: int      = 9
    n_pdp2d: int      = 6
    n_pdp1d_shap: int = 5
    top_1d: list[str] = list(order[:n_pdp1d])  # ranked features from RF
    top_2d: list[str] = list(order[:n_pdp2d])  # keep 2D small for readability
    log_feats = list(log_params) if log_params is not None else None


    # 1) 1D PDP grid
    if plot_pdp1d_grid:
        rf_plots.plot_pdp_1d_grid(
            model=model,
            X=X,
            metric=metric,
            features=top_1d,
            outpath=pdp_1d_grid_dir / f"pdp_1d_{metric}.{plot_format}",
            log_features=log_feats,
        )


    # 2) 2D PDP grid
    if plot_pdp2d_grid:
        rf_plots.plot_pdp_2d_grid(
            model=model,
            X=X,
            metric=metric,
            outpath=pdp_2d_grid_dir / f"pdp_2d_{metric}.{plot_format}",
            top_features=top_2d,
            top_k=len(top_2d),
            log_features=log_feats,
            max_pairs=6,
            ncols=3,
            grid_resolution=60,
            title=f"2D partial dependence – {metric}",
        )

    # 3) SHAP Summary
    if plot_shap:
        rf_plots.plot_shap_summary(
            model,
            X,
            metric,
            shap_dir / f"shap_{metric}.{plot_format}",
            shap_sample,
        )

    # 4) PDP 1D + SHAP overlays
    if plot_pdp1d_shap_overlays:
        rf_plots.plot_shap_pdp_overlay(
            model=model,
            X=X,
            metric=metric,
            outpath=pdp1d_shap_overlays_dir / f"shap_pdp_{metric}.{plot_format}",
            ranked_features=top_1d,
            top_k=n_pdp1d_shap,
            shap_sample=shap_sample,
            log_features=log_feats,
            grid_resolution=80,
            discrete_groups=[
                ["rad54_footprint", "mismatch_gap"],
                ["n_rdh54", "n_rad54"],
            ],
            title=f"SHAP + PDP – {metric}",
        )

    return records, imps


# ============================================================================
# Public API
# ============================================================================

def rf_importance_aggr(
    df                      : pd.DataFrame,
    param_cols              : List[str],
    output_dir              : Union[str, Path],
    *,
    name                    : str = "rf_importance",

    # Metrics selection
    metric_cols             : Optional[List[str]] = None,
    one_metric              : Optional[str] = None,
    metric2fam              : Optional[Dict[str, str]] = None,

    # RF knobs
    n_estimators            : int = 300,
    max_depth               : Optional[int] = None,
    random_state            : int = 42,
    min_samples_leaf        : int = 5,
    max_features            : Union[float, str] = "log2",

    # X preprocessing
    log_params              : Optional[Sequence[str]] = None,   # e.g. ["kon","koff1","koff2","kext","kjump","krec"]
    log_base                : float = 10.0,
    log_eps                 : float = 1e-12,

    # What to produce
    plot_shap               : bool = True,
    plot_pdp1d_grid         : bool = True,
    plot_pdp2d_grid         : bool = True,
    plot_pdp1d_shap_overlays: bool = True,
    plot_heatmap            : bool = True,
    plot_format             : str = "png",
    top_k_importance_rank   : int = 3,
    importance_method       : Literal["permutation", "impurity"] = "permutation",
    n_repeats               : int = 3,
    shap_sample             : Optional[int] = 2000,

    # Parallel controls
    parallel_mode           : Optional[Literal["across", "within", "auto"]] = None,
    n_threads               : Optional[int] = None,
    metrics_n_jobs          : int = 1,
    rf_n_jobs               : int = 1,
    perm_n_jobs             : int = 1,

    # Flex: forwarded to _run_one_metric
    one_metric_kwargs   : Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, str]]:
    """
    Train a RF per metric to compute importance (permutation or impurity),
    optionally generate SHAP + PDP plots, and optionally aggregate by metric families.

    Notes
    -----
    - If you use log_params, you should train and plot on the same transformed X (log10).
    - Discrete/categorical parameters should NOT be in log_params.
    - `one_metric_kwargs` is forwarded to `_run_one_metric` to keep this function versatile.
    """
    if df is None or df.empty:
        warnings.warn("[RF] Input DataFrame is empty.")
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()

    # --------------------------
    # Resolve metrics list
    # --------------------------
    if metric_cols is None:
        # auto-detect metrics as: everything not in params and not obvious IDs
        banned = set(param_cols) | {"uid", "cell_id"}
        metric_cols = [c for c in df.columns if c not in banned]

    if one_metric is not None:
        metric_cols = [one_metric]

    # Keep only columns that exist
    param_cols_exist = [c for c in param_cols if c in df.columns]
    metric_cols_exist = [c for c in (metric_cols or []) if c in df.columns]

    if not param_cols_exist:
        warnings.warn("[RF] None of the requested param_cols exist in df.")
        return None
    if not metric_cols_exist:
        warnings.warn("[RF] None of the requested metric_cols exist in df.")
        return None

    keep_cols = list(dict.fromkeys(param_cols_exist + metric_cols_exist))
    df = df[keep_cols].copy()

    # --------------------------
    # Build X (log + optional scaling)
    # --------------------------
    X = _build_X(
        df=df,
        param_cols=param_cols_exist,
        log_params=list(log_params) if log_params is not None else None,
        log_base=float(log_base),
        log_eps=float(log_eps),
    )

    # --------------------------
    # Parallel plan
    # --------------------------
    if parallel_mode is not None and n_threads is not None:
        plan = make_parallel_plan(n_threads=int(n_threads), parallel_mode=parallel_mode)
        metrics_n = int(plan["metrics_n_jobs"])
        rf_n = int(plan["rf_n_jobs"])
        perm_n = int(plan["perm_n_jobs"])
    else:
        metrics_n, rf_n, perm_n = int(metrics_n_jobs), int(rf_n_jobs), int(perm_n_jobs)

    # --------------------------
    # RF config
    # --------------------------
    rf_params = RFParams(
        n_estimators=int(n_estimators),
        max_depth=max_depth,
        min_samples_leaf=int(min_samples_leaf),
        max_features=max_features,
        random_state=int(random_state),
        n_jobs=int(rf_n),
    )

    # Forwarded kwargs to _run_one_metric (lets you inject log_params into PDP formatting, etc.)
    om_kwargs = dict(one_metric_kwargs or {})
    # Safety: never allow duplicate log_params injection
    om_kwargs.pop("log_params", None)

    # --------------------------
    # Build tasks
    # --------------------------
    tasks = [
        delayed(_run_one_metric)(
            metric                      = m,
            df                          = df,
            param_cols                  = param_cols_exist,
            X_full                      = X,
            out_dir                     = output_dir,
            params                      = rf_params,
            log_params                  = list(log_params) if log_params is not None else None,
            importance_method           = importance_method,
            perm_n_jobs                 = int(perm_n),
            n_repeats                   = int(n_repeats),
            plot_shap                   = bool(plot_shap),
            plot_pdp1d_grid             = bool(plot_pdp1d_grid),
            plot_pdp2d_grid             = bool(plot_pdp2d_grid),
            plot_pdp1d_shap_overlays    = bool(plot_pdp1d_shap_overlays),
            shap_sample                 = shap_sample,
            plot_format                 = plot_format,
            **om_kwargs,
        )
        for m in metric_cols_exist
    ]

    # # Debug mode (uncomment to run serially)
    # results = [_run_one_metric(
    #     metric=m,
    #     df=df,
    #     param_cols=param_cols,
    #     X_full=X,
    #     out_dir=output_dir,
    #     params=rf_params,
    #     importance_method=importance_method,
    #     perm_n_jobs=int(perm_n),
    #     n_repeats=int(n_repeats),
    #     plot_shap=bool(plot_shap),
    #     plot_pdp1d_grid=bool(plot_pdp1d_grid),
    #     plot_pdp2d_grid=bool(plot_pdp2d_grid),
    #     plot_pdp1d_shap_overlays=bool(plot_pdp1d_shap_overlays),
    #     shap_sample=shap_sample,
    # ) for m in metric_cols]

    results = Parallel(n_jobs=max(1, metrics_n))(tasks)

    # results is expected: List[Tuple[List[Dict[str, Any]], Any]]
    all_records: List[Dict[str, Any]] = []
    for recs, _meta in results:
        if recs:
            all_records.extend(recs)

    if not all_records:
        print(f"[RF] No valid results for '{name}'.")
        return None

    # --------------------------
    # Save metric-level importance table
    # --------------------------
    df_rf = pd.DataFrame.from_records(all_records)
    if "metric" not in df_rf.columns or "importance_mean" not in df_rf.columns:
        warnings.warn("[RF] Output records missing required keys (metric / importance_mean).")
        return None

    df_rf.sort_values(["metric", "importance_mean"], ascending=[True, False], inplace=True)

    out_tsv = output_dir / f"{name}.tsv"
    df_rf.to_csv(out_tsv, sep="\t", index=False)

    # --------------------------
    # Optional family aggregation
    # --------------------------
    df_rf_fam = None
    if metric2fam is not None:
        df_rf_fam = _rf_aggregate_to_families(
            df_rf=df_rf,
            m2f=metric2fam,
            normalize_within_family=True,
        )
        fam_out_tsv = output_dir / f"{name}_by_family.tsv"
        df_rf_fam.to_csv(fam_out_tsv, sep="\t", index=False)

    # --------------------------
    # Optional heatmaps
    # --------------------------
    if plot_heatmap:
        rf_plots.plot_importance_heatmap(
            df_imp=df_rf,
            out_path= output_dir / "plots" / "rf_heatmaps" / f"{name}_importance_rel.{plot_format}",
            title=f"RF importance (relative) — {name}",
        )

        rf_plots.plot_rank_heatmap(
            df_imp=df_rf,
            out_path= output_dir / "plots" / "rf_heatmaps" / f"{name}_rank_top{top_k_importance_rank}.{plot_format}",
            title=f"RF rank (top {top_k_importance_rank}) — {name}",
            top_k=top_k_importance_rank
        )

        if df_rf_fam is not None and not df_rf_fam.empty:
            rf_plots.plot_importance_heatmap(
                df_imp=df_rf_fam,
                out_path=output_dir / "plots" / "rf_heatmaps" / f"{name}_by_family_importance_rel.{plot_format}",
                title=f"RF importance (relative) — {name} (by family)",
            )
            rf_plots.plot_rank_heatmap(
                df_imp=df_rf_fam,
                out_path=output_dir / "plots" / "rf_heatmaps" / f"{name}_by_family_rank_top{top_k_importance_rank}.{plot_format}",
                title=f"RF rank (top {top_k_importance_rank}) — {name} (by family)",
                top_k=top_k_importance_rank
            )

    return {
        "importance_table": str(out_tsv),
        "plots_dir": str(output_dir / "plots"),
    }