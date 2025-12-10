"""
rf_importance.py — Random‑Forest importance with persistence & quantitative impact
==============================================================================

This module focuses on **feature importance** for Genomatch using per‑metric
Random Forest regressors, with:

- **Robust persistence** (one model per metric) using `joblib` and strict
  JSON metadata (columns, shapes, hyper‑parameters, sklearn version,
  data fingerprint, etc.), so models are **reused** or **retrained** when
  anything relevant changes.
- **Diagnostics**: PDP grid and SHAP summary plots per metric.
- **Aggregated importance table** exported to TSV, plus optional heatmaps.

Design goals
------------
- **Single, versatile entry‑point** `rf_importance_aggr(...)` that adapts via
  arguments (no function explosion).
- **Per‑metric** RF regressors, robust to non‑linearities & interactions.
- **Strict cache** to avoid stale reuse and to save time across runs.
- **Quantitative “what‑if” helpers** to turn importance into numbers.

Notes
-----
- SHAP is optional. If the `shap` package is missing, plots are skipped with a
  warning (no hard dependency enforced here).
- We limit implicit BLAS/OpenMP threads to avoid oversubscription when using
  joblib across metrics. Override via env‑vars if you need.

"""
from __future__ import annotations

# ============================================================================
# Stdlib
# ============================================================================
import hashlib
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Literal

import matplotlib.pyplot as plt
# ============================================================================
# Third‑party
# ============================================================================
import numpy as np
import pandas as pd
import shap
import sklearn
from joblib import Parallel, delayed
from joblib import dump, load
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

# Project helpers (assumed available in your tree)

# Helpful: cap implicit BLAS/OpenMP to prevent hidden oversubscription.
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
    """Return a safe (metrics_n_jobs, rf_n_jobs, perm_n_jobs) allocation.

    Parameters
    ----------
    n_threads : int
        Total threads you can spend.
    parallel_mode : {"across", "within", "auto"}
        - "across": parallelize across metrics; each RF single‑threaded.
        - "within": train one metric at a time; trees use all threads.
        - "auto"  : uses "across" if n_threads >= 4 else "within".
    perm_share : float, default=0.0
        Fraction of threads for permutation importance.

    Notes
    -----
    We avoid nested parallelism by design. Use either across OR within.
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

    return {
        "metrics_n_jobs": metrics_n,
        "rf_n_jobs": rf_n,
        "perm_n_jobs": perm_n,
    }


# ============================================================================
# Plotting helpers (PDP and SHAP)
# ============================================================================

def _plot_pdp_1d_grid(
    model: Any,
    X: pd.DataFrame,
    features: List[str],
    metric_name: str,
    outpath: Path,
) -> None:
    if not features:
        return
    ncols = 3
    nrows = (len(features) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.4 * ncols, 3.4 * nrows))
    axes = axes.flatten()
    PartialDependenceDisplay.from_estimator(model, X, features=features, ax=axes[: len(features)])
    for ax, feat in zip(axes, features):
        ax.set_title(f"{metric_name} ~ {feat}")
    for ax in axes[len(features):]:
        ax.set_visible(False)
    fig.suptitle(f"Partial Dependence – {metric_name}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def _plot_pdp_2d_grid(
    model: Any,
    X: pd.DataFrame,
    features: List[str],
    metric_name: str,
    outpath: Path,
) -> None:
    """
    Plot 2D Partial Dependence Plots (PDP) for all pairs among the top features.

    Parameters
    ----------
    model : Any
        Trained Random Forest (or compatible estimator).
    X : pd.DataFrame
        Input feature matrix.
    features : List[str]
        Top features selected for PDP. Only the first 4 will be considered.
    metric_name : str
        Name of the target metric (used in plot titles).
    outpath : Path
        Where to save the figure.
    """
    if not features:
        return
    top_feats = features
    # Build all unique pairs (a, b)
    feat_pairs = [(top_feats[i], top_feats[j]) for i in range(len(top_feats)) for j in range(i + 1, len(top_feats))]

    ncols = 3
    nrows = (len(feat_pairs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.5 * ncols, 4.5 * nrows))
    axes = axes.flatten()

    # Use sklearn's PartialDependenceDisplay for 2D features
    PartialDependenceDisplay.from_estimator(model, X, features=feat_pairs, ax=axes[: len(feat_pairs)], kind="average")

    # Annotate titles with metric name and feature pair
    for ax, (a, b) in zip(axes, feat_pairs):
        ax.set_title(f"{metric_name} ~ {a} vs {b}")

    # Hide unused subplots
    for ax in axes[len(feat_pairs):]:
        ax.set_visible(False)

    fig.suptitle(f"2D Partial Dependence – {metric_name}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def _plot_shap_summary(
    model: Any,
    X: pd.DataFrame,
    metric_name: str,
    outpath: Path,
    shap_sample: Optional[int],
) -> None:
    """SHAP summary plot for a tree model (if SHAP is available)."""
    if shap is None:
        warnings.warn("shap is unavailable; skipping SHAP plots.")
        return
    X_for_shap = X
    if shap_sample and shap_sample > 0 and len(X) > shap_sample:
        X_for_shap = X.sample(shap_sample, random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_for_shap)
    fig = plt.figure()
    shap.summary_plot(shap_values, X_for_shap, show=False)
    plt.title(f"SHAP summary – {metric_name}")
    fig.tight_layout()
    plt.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# RF params and core fitters
# ============================================================================

@dataclass
class RFParams:
    """Hyper‑parameters for Random Forest regressors.

    `max_features_reg` is exposed to match your previous conventions.
    """
    n_estimators: int = 300
    max_depth: Optional[int] = None
    min_samples_leaf: int = 5
    max_features_reg: float | str = "log2"
    random_state: int = 42
    n_jobs: int = 1  # threads per forest


def _fit_rf_regressor(X: pd.DataFrame, y: np.ndarray, params: RFParams) -> RandomForestRegressor:
    rf = RandomForestRegressor(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        min_samples_leaf=params.min_samples_leaf,
        max_features=params.max_features_reg,
        n_jobs=params.n_jobs,
        random_state=params.random_state,
    )
    rf.fit(X, y)
    return rf


# ============================================================================
# Cache metadata (strict) and model store
# ============================================================================

@dataclass
class RFCacheMeta:
    """JSON‑serializable metadata guarding model reuse.

    Changing **any** of these fields invalidates the cache.
    """
    schema_version: str
    param_cols: List[str]
    n_rows: int
    n_cols: int
    rf_params: Dict[str, Any]
    importance_method: str
    scale_inputs: bool
    random_state: int
    data_fingerprint: str      # depends on X summary and y hash
    hp_fingerprint: str        # depends on hyper‑params + options
    sklearn_version: str       # sklearn version matters for binary format
    created_at: str


class RFModelStore:
    """Persist/Load one RF per metric with strict metadata.

    Layout inside `cache_dir`::

        cache_dir/
          models/ <metric>.joblib
          meta/   <metric>.json
          X_scaler.joblib          # if scale_inputs is True (shared across metrics)
          X_scaler.json            # metadata for the scaler

    We compute two fingerprints:
        * `data_fingerprint` from X min/max vectors and a hash of y values.
        * `hp_fingerprint` from RF hyper‑parameters + options.
    """

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "models").mkdir(exist_ok=True)
        (self.cache_dir / "meta").mkdir(exist_ok=True)

    # ------------- paths -------------
    def model_path(self, metric: str) -> Path:
        safe = metric.replace(os.sep, "_").replace(" ", "_")
        return self.cache_dir / "models" / f"{safe}.joblib"

    def meta_path(self, metric: str) -> Path:
        safe = metric.replace(os.sep, "_").replace(" ", "_")
        return self.cache_dir / "meta" / f"{safe}.json"

    def scaler_path(self) -> Path:
        return self.cache_dir / "X_scaler.joblib"

    def scaler_meta_path(self) -> Path:
        return self.cache_dir / "X_scaler.json"

    # ----------- fingerprints -----------
    @staticmethod
    def _array_fp(a: np.ndarray) -> str:
        a = np.asarray(a, dtype=np.float64, order="C")
        return hashlib.sha256(a.tobytes()).hexdigest()[:16]

    def _hp_fingerprint(self, rf_params: Dict[str, Any],
                        importance_method: str, scale_inputs: bool,
                        random_state: int) -> str:
        blob = {
            "rf_params": rf_params,
            "importance_method": importance_method,
            "scale_inputs": bool(scale_inputs),
            "random_state": int(random_state),
        }
        s = json.dumps(blob, sort_keys=True, default=str).encode()
        return hashlib.sha256(s).hexdigest()[:16]

    # ------------- metadata -------------
    def make_meta(self,
                  X: pd.DataFrame,
                  y: np.ndarray,
                  param_cols: List[str],
                  rf_params: RFParams,
                  importance_method: str,
                  scale_inputs: bool) -> RFCacheMeta:
        # Compact data fingerprint from X min/max and y hash.
        xmin = np.nan_to_num(X.min(numeric_only=True).to_numpy(), copy=False)
        xmax = np.nan_to_num(X.max(numeric_only=True).to_numpy(), copy=False)
        y64  = np.asarray(y, dtype=np.float64, order="C")

        fp = hashlib.sha256()
        fp.update(self._array_fp(xmin).encode())
        fp.update(self._array_fp(xmax).encode())
        fp.update(hashlib.sha256(y64.tobytes()).hexdigest()[:16].encode())
        data_fp = fp.hexdigest()

        rp = {
            "n_estimators": int(rf_params.n_estimators),
            "max_depth": rf_params.max_depth if rf_params.max_depth is not None else None,
            "min_samples_leaf": int(rf_params.min_samples_leaf),
            "max_features_reg": rf_params.max_features_reg,
            "n_jobs": int(rf_params.n_jobs),
        }
        hp_fp = self._hp_fingerprint(rp, importance_method, scale_inputs, rf_params.random_state)

        meta = RFCacheMeta(
            schema_version="2",
            param_cols=list(param_cols),
            n_rows=int(X.shape[0]),
            n_cols=int(X.shape[1]),
            rf_params=rp,
            importance_method=str(importance_method),
            scale_inputs=bool(scale_inputs),
            random_state=int(rf_params.random_state),
            data_fingerprint=data_fp,
            hp_fingerprint=hp_fp,
            sklearn_version=sklearn.__version__,
            created_at=pd.Timestamp.utcnow().isoformat(),
        )
        return meta

    # ------------- validation -------------
    def is_valid(self, metric: str, meta: RFCacheMeta) -> bool:
        mp, tp = self.model_path(metric), self.meta_path(metric)
        if not mp.exists() or not tp.exists():
            return False
        try:
            old = json.loads(tp.read_text())
        except Exception:
            return False

        keys = [
            "schema_version", "param_cols", "n_rows", "n_cols",
            "rf_params", "importance_method", "scale_inputs",
            "random_state", "data_fingerprint", "hp_fingerprint", "sklearn_version"
        ]
        for k in keys:
            old_val = old.get(k)
            new_val = getattr(meta, k)
            if old_val != new_val:
                print(
                    f"[RF cache] INVALID for '{metric}': key '{k}' differs "
                    f"(old={old_val}, new={new_val})"
                )
                return False
        return True

    # ------------- I/O -------------
    def save(self, metric: str, model: Any, meta: RFCacheMeta) -> None:
        dump(model, self.model_path(metric))
        self.meta_path(metric).write_text(json.dumps(meta.__dict__, indent=2))

    def load(self, metric: str) -> Any:
        return load(self.model_path(metric))

    # ------------- scaler helpers -------------
    def save_scaler(self, scaler: Optional[StandardScaler]) -> None:
        if scaler is None:
            return
        dump(scaler, self.scaler_path())
        meta = {
            "schema_version": "1",
            "sklearn_version": sklearn.__version__,
            "created_at": pd.Timestamp.utcnow().isoformat(),
        }
        self.scaler_meta_path().write_text(json.dumps(meta, indent=2))

    def load_scaler(self) -> Optional[StandardScaler]:
        sp = self.scaler_path()
        return load(sp) if sp.exists() else None

    # ------------- cache introspection/maintenance -------------
    def list_metrics(self) -> List[str]:
        mdl_dir = self.cache_dir / "models"
        if not mdl_dir.exists():
            return []
        return [p.stem for p in mdl_dir.glob("*.joblib")]

    def purge(self) -> None:
        for p in (self.cache_dir / "models").glob("*.joblib"):
            p.unlink(missing_ok=True)
        for p in (self.cache_dir / "meta").glob("*.json"):
            p.unlink(missing_ok=True)
        (self.scaler_path()).unlink(missing_ok=True)
        (self.scaler_meta_path()).unlink(missing_ok=True)


# ============================================================================
# Per‑metric RF importance runner (fit + importance + plots + persistence)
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
    *,
    model_store: Optional[RFModelStore] = None,
    scale_inputs: bool = False,
    X_full_scaled: Optional[pd.DataFrame] = None,
    force_retrain: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[pd.Series]]:
    """Train (or load) one RF for a *single* metric and return importance rows.

    Returns
    -------
    records : list of dict
        One row per (param, metric) with absolute/relative importance & rank.
    importances : pd.Series or None
        Raw importance series (index=param_cols) for optional external use.
    """
    # Drop rows with missing target or missing parameters
    dfx = df.dropna(subset=[metric] + param_cols)
    if dfx.empty:
        return [], None

    # Pick X (scaled or not)
    if scale_inputs and X_full_scaled is not None:
        X = X_full_scaled.loc[dfx.index]
    else:
        X = X_full.loc[dfx.index]
    y = dfx[metric].to_numpy()

    # Cache: build metadata then decide reuse vs retrain
    if model_store is not None:
        meta = model_store.make_meta(X, y, param_cols, params, importance_method, scale_inputs)
        if (not force_retrain) and model_store.is_valid(metric, meta):
            model = model_store.load(metric)
        else:
            model = _fit_rf_regressor(X, y, params)
            model_store.save(metric, model, meta)
    else:
        model = _fit_rf_regressor(X, y, params)

    # In‑sample diagnostics
    yhat = model.predict(X)
    r2 = r2_score(y, yhat)
    rmse = float(np.sqrt(mean_squared_error(y, yhat)))

    # Importance
    if importance_method == "permutation":
        result = permutation_importance(
            model, X, y,
            n_repeats=n_repeats,
            random_state=params.random_state,
            n_jobs=int(perm_n_jobs),
        )
        imps = pd.Series(result.importances_mean, index=param_cols)
        imps_std = pd.Series(result.importances_std, index=param_cols)
    elif importance_method == "impurity":
        imps = pd.Series(model.feature_importances_, index=param_cols)
        imps_std = pd.Series(np.zeros_like(imps.values), index=param_cols)
    else:  # pragma: no cover
        raise ValueError("importance_method must be 'permutation' or 'impurity'")

    total = imps.sum() + 1e-12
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
                "importance_rank": order.index(p) + 1,
                "r2_score": float(r2),
                "rmse": float(rmse),
            }
        )

    # Optional plots
    plots_dir = out_dir / "plots"
    pdp_dir = plots_dir / "pdp_grids"
    shap_dir = plots_dir / "shap_summaries"
    pdp_dir.mkdir(parents=True, exist_ok=True)
    shap_dir.mkdir(parents=True, exist_ok=True)
    if plot_pdp and pdp_top_k and pdp_top_k > 0:
        top_feats_1d = order[:pdp_top_k]
        top_feats_2d = order[:5]  # limit to top 5 for 2D plots
        # 1D PDP plots
        _plot_pdp_1d_grid(model, X, top_feats_1d, metric, pdp_dir / f"pdp_1d_{metric}.png")
        # 2D PDP plots
        _plot_pdp_2d_grid(model, X, top_feats_2d, metric, pdp_dir / f"pdp_2d_{metric}.png")
    if plot_shap:
        _plot_shap_summary(model, X, metric, shap_dir / f"shap_{metric}.png", shap_sample)

    return records, imps


# ============================================================================
# Public API — aggregate across metrics (train + cache + plots)
# ============================================================================

def rf_importance_aggr(
    df: pd.DataFrame,
    param_cols: List[str],
    output_dir: Path,
    name: str = "rf_importance",
    metric_cols: Optional[List[str]] = None,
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
    # Parallel controls (pick either plan or explicit)
    parallel_mode: Optional[Literal["across", "within", "auto"]] = None,
    n_threads: Optional[int] = None,
    metrics_n_jobs: int = 1,   # across‑metrics
    rf_n_jobs: int = 1,        # threads per forest (RFParams)
    perm_n_jobs: int = 1,      # threads for permutation_importance
    # Persistence
    persist_models: bool = True,
    cache_dir: Optional[Path] = None,
    force_retrain: bool = False,
) -> Optional[Dict[str, str]]:
    """Train one RF per metric and aggregate importances + plots + cache.

    Parallelism
    -----------
    If `parallel_mode` and `n_threads` are given, a safe plan is computed via
    :func:`make_parallel_plan`. Otherwise the explicit `metrics_n_jobs`,
    `rf_n_jobs`, and `perm_n_jobs` are used as provided.
    """
    df = df.copy()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Auto‑detect metrics if not provided
    if metric_cols is None:
        metric_cols = [c for c in df.columns if c not in param_cols and c not in ("uid", "cell_id")]

    # Restrict/validate columns
    keep_cols = [c for c in param_cols + metric_cols if c in df.columns]
    if not keep_cols:
        warnings.warn("No overlap between provided columns and DataFrame.")
        return None
    df = df[keep_cols].copy()

    # Optional scaling for inputs
    X = df[param_cols].copy()
    scaler: Optional[StandardScaler] = None
    if scale_inputs:
        scaler = StandardScaler()
        X = pd.DataFrame(scaler.fit_transform(X), columns=param_cols, index=df.index)

    # Parallel plan
    if parallel_mode is not None and n_threads is not None:
        plan = make_parallel_plan(n_threads=n_threads, parallel_mode=parallel_mode)
        metrics_n = plan["metrics_n_jobs"]
        rf_n = plan["rf_n_jobs"]
        perm_n = plan["perm_n_jobs"]
    else:
        metrics_n, rf_n, perm_n = int(metrics_n_jobs), int(rf_n_jobs), int(perm_n_jobs)

    rf_params = RFParams(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features_reg=max_features,
        random_state=random_state,
        n_jobs=rf_n,
    )

    # Model store (optional)
    model_store = RFModelStore(cache_dir or (Path(output_dir) / "rf_cache")) if persist_models else None
    if model_store is not None and scale_inputs:
        model_store.save_scaler(scaler)

    # Dispatch across metrics (process‑based default backend)
    tasks = [
        delayed(_run_one_metric)(
            metric=m,
            df=df,
            param_cols=param_cols,
            X_full=X,
            out_dir=output_dir,
            params=rf_params,
            importance_method=importance_method,
            perm_n_jobs=perm_n,
            n_repeats=n_repeats,
            plot_shap=plot_shap,
            plot_pdp=plot_pdp,
            pdp_top_k=pdp_top_k,
            shap_sample=shap_sample,
            model_store=model_store,
            scale_inputs=scale_inputs,
            X_full_scaled=X if scale_inputs else None,
            force_retrain=force_retrain,
        )
        for m in metric_cols
    ]

    metrics_n = max(1, int(metrics_n))
    results = Parallel(n_jobs=metrics_n)(tasks)

    # Collect
    all_records: List[Dict[str, Any]] = []
    for recs, _ in results:
        all_records.extend(recs)

    if not all_records:
        print(f"[RF] No valid data for {name}.")
        return None

    df_rf = pd.DataFrame.from_records(all_records)
    df_rf.sort_values(["metric", "importance_mean"], ascending=[True, False], inplace=True)

    out_tsv = output_dir / f"{name}.tsv"
    df_rf.to_csv(out_tsv, sep="\t", index=False)

    # Heatmaps (optional)
    if plot_heatmap:
        try:
            import seaborn as sns  # local import to keep dependency flexible
            heat_dir = output_dir / "plots" / "rf_heatmaps"
            heat_dir.mkdir(parents=True, exist_ok=True)
            pivot = df_rf.pivot(index="metric", columns="param", values="importance_rel").fillna(0)
            for log in (False, True):
                fig, ax = plt.subplots(figsize=(10, 12))
                data = np.log10(pivot + 1e-6) if log else pivot
                sns.heatmap(
                    data, cmap="viridis", linewidths=0.5, linecolor="white",
                    cbar_kws={"label": "log10(importance_rel)" if log else "importance_rel"}, ax=ax,
                )
                ax.set_title("Random Forest Importance" + (" (log scale)" if log else ""))
                ax.tick_params(axis="x", rotation=90)
                ax.tick_params(axis="y", rotation=0)
                fig.tight_layout()
                fig.savefig(heat_dir / f"{name}_{'log10' if log else 'linear'}.png", bbox_inches="tight")
                plt.close(fig)
        except Exception as e:  # pragma: no cover
            warnings.warn(f"Heatmap plotting skipped: {e}")

    return {"importance_table": str(out_tsv), "plots_dir": str(output_dir / 'plots')}

