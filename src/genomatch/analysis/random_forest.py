from pathlib import Path
from typing import Dict, Any, Tuple, Optional
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler


def plot_pdp_grid(
        rf,
        X: pd.DataFrame,
        features: List[str],
        metric_name: str,
        outpath: Path
):
    """
    Plot partial dependence plots for a subset of features in a grid.
    """
    n_features = len(features)
    if n_features == 0:
        return
    ncols = 3
    nrows = (n_features + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.2 * ncols, 3.4 * nrows))
    axes = axes.flatten()

    PartialDependenceDisplay.from_estimator(
        rf, X, features=features, ax=axes[:len(features)]
    )

    for ax, feature in zip(axes, features):
        ax.set_title(f"{metric_name} ~ {feature}")
    for ax in axes[n_features:]:
        ax.set_visible(False)

    fig.suptitle(f"Partial Dependence – {metric_name}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)




def plot_rf_heatmap(
    df: pd.DataFrame,
    value_col: str = "importance_rel",
    title: str = "Random Forest Importance",
    figsize: tuple = (10, 12),
    cmap: str = "viridis",
    sort_by_mean: bool = True,
    log10: bool = False,
    epsilon: float = 1e-6
):
    """
    Plot a heatmap of metric × parameter relative importance.
    """
    if df.empty:
        return None, None
    pivot_df = df.pivot(index="metric", columns="param", values=value_col).fillna(0)
    if log10:
        pivot_df = np.log10(pivot_df + epsilon)

    if sort_by_mean:
        pivot_df = pivot_df.loc[
            pivot_df.mean(axis=1).sort_values(ascending=False).index,
            pivot_df.mean(axis=0).sort_values(ascending=False).index
        ]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        pivot_df,
        cmap=cmap,
        fmt=".2f",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": f"log10({value_col})" if log10 else value_col},
        ax=ax
    )
    ax.set_title(title, fontsize=14, pad=12)
    ax.tick_params(axis='x', rotation=90)
    ax.tick_params(axis='y', rotation=0)
    fig.tight_layout()
    return fig, ax



def plot_shap_summary(
        rf,
        X: pd.DataFrame,
        metric_name: str,
        outpath: Path
):
    """
    Compute and save SHAP summary plot (global importance + effect direction).
    """
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X)

    fig = plt.figure()
    shap.summary_plot(shap_values, X, show=False)
    plt.title(f"SHAP summary – {metric_name}")
    fig.tight_layout()
    plt.savefig(outpath, bbox_inches="tight")
    plt.close(fig)
    # print(f"[SHAP] Summary plot saved to {outpath}")
    return shap_values



def _fit_metric_rf(
    metric: str,
    df: pd.DataFrame,
    param_cols: List[str],
    X_full: pd.DataFrame,
    plot_dir: Path,
    rf_params: Dict[str, Any],
    min_samples: int,
    importance_method: str,
    n_repeats: int,
    plot_shap: bool,
    plot_pdp: bool,
    pdp_top_k: Optional[int],
    shap_sample: Optional[int],
    random_state: int
) -> Tuple[List[Dict[str, Any]], Optional[pd.Series]]:
    """
    Worker to train RF on one metric and return importance records.
    Optionally produce SHAP and PDP plots.
    """
    dfx = df.dropna(subset=[metric] + param_cols)
    if dfx.shape[0] < min_samples:
        return [], None

    X_clean = X_full.loc[dfx.index]
    y = dfx[metric].values

    rf = RandomForestRegressor(**rf_params)
    rf.fit(X_clean, y)
    y_pred = rf.predict(X_clean)

    # Evaluate performance
    r2 = r2_score(y, y_pred)
    rmse = mean_squared_error(y, y_pred)  # Correct RMSE

    # Importance
    if importance_method == "permutation":
        result = permutation_importance(
            rf, X_clean, y, n_repeats=n_repeats,
            random_state=random_state, n_jobs=1  # keep 1 to avoid nested parallel
        )
        importances = pd.Series(result.importances_mean, index=param_cols)
        importances_std = pd.Series(result.importances_std, index=param_cols)
    elif importance_method == "impurity":
        importances = pd.Series(rf.feature_importances_, index=param_cols)
        importances_std = pd.Series(np.zeros_like(importances.values), index=param_cols)
    else:
        raise ValueError("importance_method must be 'permutation' or 'impurity'")

    total_importance = importances.sum() + 1e-12
    ranks = importances.sort_values(ascending=False).index.tolist()
    records = []
    for param in param_cols:
        imp_mean = float(importances[param])
        imp_std = float(importances_std[param])
        imp_rel = imp_mean / total_importance
        rank = ranks.index(param) + 1
        records.append({
            "metric": metric,
            "param": param,
            "importance_mean": round(imp_mean, 8),
            "importance_std": round(imp_std, 8),
            "importance_rel": round(imp_rel, 6),
            "importance_rank": rank,
            "r2_score": round(r2, 6),
            "rmse": round(rmse, 6),
            "n_obs": len(X_clean),
            "max_depth": rf_params.get("max_depth", None),
            "n_estimators": rf_params.get("n_estimators", None),
            "min_samples_leaf": rf_params.get("min_samples_leaf", None),
            "max_features": rf_params.get("max_features", None),
        })

    # Plot PDP for top-k features
    if plot_pdp and pdp_top_k and pdp_top_k > 0:
        top_feats = importances.sort_values(ascending=False).index[:pdp_top_k].tolist()
        plot_pdp_dir = plot_dir / "pdp_grids"
        plot_pdp_dir.mkdir(parents=True, exist_ok=True)
        pdp_out = plot_pdp_dir / f"pdp_grid_{metric}.png"
        try:
            plot_pdp_grid(rf, X_clean, top_feats, metric, pdp_out)
        except Exception as e:
            # Don't crash the worker on plotting issues
            print(f"[PDP] Failed for {metric}: {e}")

    # SHAP with optional sampling
    if plot_shap:
        plot_shap_dir = plot_dir / "shap_summaries"
        plot_shap_dir.mkdir(parents=True, exist_ok=True)
        shap_out = plot_shap_dir / f"shap_summary_{metric}.png"
        try:
            X_for_shap = X_clean
            if shap_sample and shap_sample > 0 and len(X_clean) > shap_sample:
                X_for_shap = X_clean.sample(shap_sample, random_state=random_state)
            plot_shap_summary(rf, X_for_shap, metric, shap_out)
        except Exception as e:
            print(f"[SHAP] Failed for {metric}: {e}")

    return records, importances


def random_forest(
    df: pd.DataFrame,
    param_cols: List[str],
    output_dir: Path,
    name: str = "rf_importance",
    metric_cols: List[str] = None,
    n_estimators: int = 300,
    max_depth: int = None,
    n_jobs: int = -1,
    random_state: int = 42,
    scale_inputs: bool = False,
    min_samples: int = 100,
    min_samples_leaf: int = 5,
    max_features: float | str = "log2",
    plot_shap: bool = True,
    plot_pdp: bool = True,
    plot_heatmap: bool = True,
    plot_format: str = "png",
    importance_method: str = "permutation",  # or "impurity" (faster)
    n_repeats: int = 3,  # for permutation importance
    shap_sample: Optional[int] = 2000,  # None to use all
    pdp_top_k: Optional[int] = 8,  # plot PDP only for top-k features
    metrics_n_jobs: int = 1,  # parallelism across metrics; if >1, RF uses n_jobs=1 to avoid oversub
):
    """
    Perform Random Forest regression on all metrics and export importance tables + plots.

    Improvements vs. original:
      - Correct RMSE (squared=False)
      - Switchable importance: permutation (accurate) or impurity (fast)
      - Optional SHAP subsampling (shap_sample)
      - PDP only on top-k features (pdp_top_k)
      - Parallelization across metrics (metrics_n_jobs) while keeping RF single-threaded to avoid nested parallelism
    """
    df = df.copy()
    plot_dir = Path(output_dir) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Auto-detect metric columns
    if metric_cols is None:
        metric_cols = [c for c in df.columns if c not in param_cols and c not in ("uid", "cell_id")]

    df = df[param_cols + metric_cols].copy()

    # Optional feature scaling
    X = df[param_cols].copy()
    if scale_inputs:
        X = pd.DataFrame(StandardScaler().fit_transform(X), columns=param_cols, index=df.index)

    # RF params (avoid nested parallelism)
    rf_params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "max_features": max_features,
        "n_jobs": (1 if metrics_n_jobs and metrics_n_jobs != 1 else n_jobs),
        "random_state": random_state
    }

    # Process each metric (possibly in parallel)
    results = Parallel(n_jobs=metrics_n_jobs, prefer="threads")([
        delayed(_fit_metric_rf)(
            metric=metric,
            df=df,
            param_cols=param_cols,
            X_full=X,
            plot_dir=plot_dir,
            rf_params=rf_params,
            min_samples=min_samples,
            importance_method=importance_method,
            n_repeats=n_repeats,
            plot_shap=plot_shap,
            plot_pdp=plot_pdp,
            pdp_top_k=pdp_top_k,
            shap_sample=shap_sample,
            random_state=random_state
        )
        for metric in metric_cols
    ])

    # Collect and save
    all_records: List[Dict[str, Any]] = []
    importances_dict = {}
    for recs, imps in results:
        all_records.extend(recs)
        if imps is not None:
            importances_dict[imps.name if hasattr(imps, "name") else "metric"] = imps

    df_rf = pd.DataFrame.from_records(all_records)
    if df_rf.empty:
        print(f"[RF] No valid data for Random Forest on {name}. Skipping.")
        return None

    df_rf = df_rf.sort_values(by=["metric", "importance_mean"], ascending=[True, False])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{name}.tsv"
    df_rf.to_csv(output_path, sep="\t", index=False)

    # Heatmap plots (linear and log10)
    if plot_heatmap:
        heatmap_plot_dir = plot_dir / "heatmaps"
        heatmap_plot_dir.mkdir(parents=True, exist_ok=True)
        for log in [False, True]:
            suffix = "log10" if log else "linear"
            heatmap_out = heatmap_plot_dir / f"{name}_{suffix}.{plot_format}"
            fig, _ = plot_rf_heatmap(
                df_rf,
                value_col="importance_rel",
                title="Random Forest Importance" + (" (log scale)" if log else ""),
                log10=log
            )
            if fig is not None:
                fig.savefig(heatmap_out, bbox_inches="tight")
                plt.close(fig)

    return {
        "importance_table": str(output_path),
        "plots_dir": str(plot_dir),
    }

