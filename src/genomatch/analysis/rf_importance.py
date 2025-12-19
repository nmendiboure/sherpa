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
from typing import Any, Dict, List, Literal, Optional, Tuple

import matplotlib.pyplot as plt

# ============================================================================
# Third-party
# ============================================================================
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Optional: SHAP
try:
    import shap  # type: ignore
except Exception:  # pragma: no cover
    shap = None  # type: ignore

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
# Plotting helpers
# ============================================================================

def _plot_pdp_1d_grid(model: Any, X: pd.DataFrame, features: List[str], metric: str, outpath: Path) -> None:
    if not features:
        return
    ncols = 3
    nrows = (len(features) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.4 * ncols, 3.4 * nrows))
    axes = np.array(axes).ravel()
    PartialDependenceDisplay.from_estimator(model, X, features=features, ax=axes[: len(features)])
    for ax, feat in zip(axes, features):
        ax.set_title(f"{metric} ~ {feat}")
    for ax in axes[len(features):]:
        ax.set_visible(False)
    fig.suptitle(f"Partial Dependence – {metric}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def _plot_pdp_2d_grid(model: Any, X: pd.DataFrame, features: List[str], metric: str, outpath: Path) -> None:
    if len(features) < 2:
        return

    pairs = [(features[i], features[j]) for i in range(len(features)) for j in range(i + 1, len(features))]
    ncols = 3
    nrows = (len(pairs) + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.5 * ncols, 4.5 * nrows))
    axes = np.array(axes).ravel()

    PartialDependenceDisplay.from_estimator(model, X, features=pairs, ax=axes[: len(pairs)], kind="average")

    for ax, (a, b) in zip(axes, pairs):
        ax.set_title(f"{metric} ~ {a} vs {b}")

    for ax in axes[len(pairs):]:
        ax.set_visible(False)

    fig.suptitle(f"2D Partial Dependence – {metric}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def _plot_shap_summary(model: Any, X: pd.DataFrame, metric: str, outpath: Path, shap_sample: Optional[int]) -> None:
    if shap is None:
        warnings.warn("shap is unavailable; skipping SHAP plots.")
        return

    X_for = X
    if shap_sample and shap_sample > 0 and len(X) > shap_sample:
        X_for = X.sample(shap_sample, random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_for)

    fig = plt.figure()
    shap.summary_plot(shap_values, X_for, show=False)
    plt.title(f"SHAP summary – {metric}")
    fig.tight_layout()
    plt.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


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
    metric: str,
    df: pd.DataFrame,
    param_cols: List[str],
    X_full: pd.DataFrame,
    out_dir: Path,
    params: RFParams,
    importance_method: Literal["permutation", "impurity"],
    perm_n_jobs: int,
    n_repeats: int,
    plot_shap: bool,
    plot_pdp: bool,
    pdp_top_k: Optional[int],
    shap_sample: Optional[int],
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
    pdp_dir = plots_dir / "pdp_grids"
    shap_dir = plots_dir / "shap_summaries"
    pdp_dir.mkdir(parents=True, exist_ok=True)
    shap_dir.mkdir(parents=True, exist_ok=True)

    if plot_pdp and pdp_top_k and pdp_top_k > 0:
        top_1d = order[: int(pdp_top_k)]
        top_2d = order[: min(5, len(order))]  # limit for readability
        _plot_pdp_1d_grid(model, X, top_1d, metric, pdp_dir / f"pdp_1d_{metric}.png")
        _plot_pdp_2d_grid(model, X, top_2d, metric, pdp_dir / f"pdp_2d_{metric}.png")

    if plot_shap:
        _plot_shap_summary(model, X, metric, shap_dir / f"shap_{metric}.png", shap_sample)

    return records, imps


# ============================================================================
# Public API
# ============================================================================

def rf_importance_aggr(
    df: pd.DataFrame,
    param_cols: List[str],
    output_dir: Path,
    name: str = "rf_importance",
    metric_cols: Optional[List[str]] = None,
    *,
    n_estimators: int = 300,
    max_depth: Optional[int] = None,
    random_state: int = 42,
    scale_inputs: bool = False,
    min_samples_leaf: int = 5,
    max_features: float | str = "log2",
    plot_shap: bool = True,
    plot_pdp: bool = True,
    plot_heatmap: bool = True,
    plot_format: str = "png",
    importance_method: Literal["permutation", "impurity"] = "permutation",
    n_repeats: int = 3,
    shap_sample: Optional[int] = 2000,
    pdp_top_k: Optional[int] = 8,
    # Parallel controls
    parallel_mode: Optional[Literal["across", "within", "auto"]] = None,
    n_threads: Optional[int] = None,
    metrics_n_jobs: int = 1,
    rf_n_jobs: int = 1,
    perm_n_jobs: int = 1,
) -> Optional[Dict[str, str]]:
    df = df.copy()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Auto-detect metrics
    if metric_cols is None:
        metric_cols = [c for c in df.columns if c not in param_cols and c not in ("uid", "cell_id")]

    # Keep only valid columns
    keep_cols = [c for c in (param_cols + metric_cols) if c in df.columns]
    if not keep_cols:
        warnings.warn("No overlap between provided columns and DataFrame.")
        return None
    df = df[keep_cols].copy()

    # X (optionally scaled)
    X = df[param_cols].copy()
    if scale_inputs:
        scaler = StandardScaler()
        X = pd.DataFrame(scaler.fit_transform(X), columns=param_cols, index=df.index)

    # Parallel plan
    if parallel_mode is not None and n_threads is not None:
        plan = make_parallel_plan(n_threads=int(n_threads), parallel_mode=parallel_mode)
        metrics_n = int(plan["metrics_n_jobs"])
        rf_n = int(plan["rf_n_jobs"])
        perm_n = int(plan["perm_n_jobs"])
    else:
        metrics_n, rf_n, perm_n = int(metrics_n_jobs), int(rf_n_jobs), int(perm_n_jobs)

    rf_params = RFParams(
        n_estimators=int(n_estimators),
        max_depth=max_depth,
        min_samples_leaf=int(min_samples_leaf),
        max_features=max_features,
        random_state=int(random_state),
        n_jobs=int(rf_n),
    )

    tasks = [
        delayed(_run_one_metric)(
            metric=m,
            df=df,
            param_cols=param_cols,
            X_full=X,
            out_dir=output_dir,
            params=rf_params,
            importance_method=importance_method,
            perm_n_jobs=int(perm_n),
            n_repeats=int(n_repeats),
            plot_shap=bool(plot_shap),
            plot_pdp=bool(plot_pdp),
            pdp_top_k=pdp_top_k,
            shap_sample=shap_sample,
        )
        for m in metric_cols
    ]

    results = Parallel(n_jobs=max(1, metrics_n))(tasks)

    all_records: List[Dict[str, Any]] = []
    for recs, _ in results:
        all_records.extend(recs)

    if not all_records:
        print(f"[RF] No valid data for '{name}'.")
        return None

    df_rf = pd.DataFrame.from_records(all_records)
    df_rf.sort_values(["metric", "importance_mean"], ascending=[True, False], inplace=True)

    out_tsv = output_dir / f"{name}.tsv"
    df_rf.to_csv(out_tsv, sep="\t", index=False)

    # Heatmaps (optional)
    if plot_heatmap:
        try:
            import seaborn as sns  # local import to keep dependency optional

            heat_dir = output_dir / "plots" / "rf_heatmaps"
            heat_dir.mkdir(parents=True, exist_ok=True)

            pivot = df_rf.pivot(index="metric", columns="param", values="importance_rel").fillna(0)

            for log in (False, True):
                fig, ax = plt.subplots(figsize=(10, 12))
                data = np.log10(pivot + 1e-6) if log else pivot
                sns.heatmap(
                    data,
                    cmap="viridis",
                    linewidths=0.5,
                    linecolor="white",
                    cbar_kws={"label": "log10(importance_rel)" if log else "importance_rel"},
                    ax=ax,
                )
                ax.set_title("Random Forest Importance" + (" (log scale)" if log else ""))
                ax.tick_params(axis="x", rotation=90)
                ax.tick_params(axis="y", rotation=0)
                fig.tight_layout()
                fig.savefig(heat_dir / f"{name}_{'log10' if log else 'linear'}.{plot_format}", bbox_inches="tight")
                plt.close(fig)
        except Exception as e:  # pragma: no cover
            warnings.warn(f"Heatmap plotting skipped: {e}")

    return {"importance_table": str(out_tsv), "plots_dir": str(output_dir / "plots")}


# ============================================================================
# Simple script usage
# ============================================================================

if __name__ == "__main__":
    # Minimal example (edit to your paths / dataframe loading)
    # df = pd.read_csv("stats_summary.tsv", sep="\t")
    # param_cols = ["kon", "koff1", "koff2", "kre", ...]
    # out_dir = Path("analysis/rf")

    raise SystemExit(
        "This module is meant to be imported. "
        "Call rf_importance_aggr(df, param_cols, output_dir, ...)."
    )
