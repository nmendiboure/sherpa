from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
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
    Plot all partial dependence plots for a given metric in a multi-subplot grid.
    """
    n_features = len(features)
    ncols = 3
    nrows = (n_features + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.2 * ncols, 3.4 * nrows))
    axes = axes.flatten()

    display = PartialDependenceDisplay.from_estimator(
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
    figsize: tuple = (16, 18),
    cmap: str = "viridis",
    sort_by_mean: bool = True,
    log10: bool = False,
    epsilon: float = 1e-6
):
    """
    Plot a heatmap of metric × parameter relative importance.
    """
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
    print(f"[SHAP] Summary plot saved to {outpath}")
    return shap_values


def random_forest(
    df: pd.DataFrame,
    param_cols: List[str],
    output_dir: Path,
    name: str = "rf_importance",
    metric_cols: List[str] = None,
    n_estimators: int = 100,
    max_depth: int = None,
    n_jobs: int = -1,
    random_state: int = 42,
    scale_inputs: bool = False,
    min_samples: int = 100,
    min_samples_leaf: int = 5,
    max_features: float = "sqrt",
    plot_shap: bool = True,
    plot_pdp: bool = True,
    plot_heatmap: bool = True,
    plot_format: str = "png",
):
    """
    Perform Random Forest regression on all metrics simultaneously.
    For each metric:
      - Train model using all parameters
      - Evaluate R² and RMSE
      - Compute permutation-based feature importance
      - Plot a PDP grid
    """
    df = df.copy()
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Automatically detect metric columns
    if metric_cols is None:
        metric_cols = [c for c in df.columns if c not in param_cols and c not in ("uid", "cell_id")]

    df = df[param_cols + metric_cols].copy()

    # Optional feature scaling
    X = df[param_cols].copy()
    if scale_inputs:
        X = pd.DataFrame(StandardScaler().fit_transform(X), columns=param_cols)

    records = []
    for metric in metric_cols:
        dfx = df.dropna(subset=[metric] + param_cols)
        if dfx.shape[0] < min_samples:
            continue

        X_clean = X.loc[dfx.index]
        y = dfx[metric].values

        rf_params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "max_features": max_features,
            "n_jobs": n_jobs,
            "random_state": random_state
        }
        rf = RandomForestRegressor(**rf_params)

        rf.fit(X_clean, y)
        y_pred = rf.predict(X_clean)

        # Evaluate performance
        r2 = r2_score(y, y_pred)
        rmse = mean_squared_error(y, y_pred)

        # Plot partial dependence grid
        if plot_pdp:
            plot_pdp_dir = plot_dir / "pdp_grids"
            plot_pdp_dir.mkdir(parents=True, exist_ok=True)
            pdp_out = plot_pdp_dir / f"pdp_grid_{metric}.png"
            plot_pdp_grid(rf, X_clean, param_cols, metric, pdp_out)

        # Plot SHAP summary
        if plot_shap:
            plot_shap_dir = plot_dir / "shap_summaries"
            plot_shap_dir.mkdir(parents=True, exist_ok=True)
            shap_out = plot_shap_dir / f"shap_summary_{metric}.png"
            plot_shap_summary(rf, X_clean, metric, shap_out)

        # Permutation importance
        result = permutation_importance(
            rf, X_clean, y, n_repeats=5,
            random_state=random_state, n_jobs=n_jobs
        )

        total_importance = result.importances_mean.sum()
        ranks = result.importances_mean.argsort()[::-1]

        for i, param in enumerate(param_cols):
            imp_mean = result.importances_mean[i]
            imp_std = result.importances_std[i]
            imp_rel = imp_mean / (total_importance + 1e-12)
            rank = list(ranks).index(i) + 1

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
                "max_depth": max_depth,
                "n_estimators": n_estimators,
                "min_samples_leaf": min_samples_leaf,
                "max_features": max_features,
            })

    df_rf = pd.DataFrame.from_records(records)
    if df_rf.empty:
        print(f"[RF] No valid data for Random Forest on {name}. Skipping.")
        return

    df_rf = df_rf.sort_values(by=["metric", "importance_mean"], ascending=[True, False])
    output_path = output_dir / f"{name}.tsv"
    df_rf.to_csv(output_path, sep="\t", index=False)
    print(f"[RF] Results saved to {output_path}")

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
            fig.savefig(heatmap_out, bbox_inches="tight")
            print(f"[RF] Heatmap saved to {heatmap_out}")
