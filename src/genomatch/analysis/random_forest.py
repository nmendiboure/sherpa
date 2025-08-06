from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler


def plot_rf_heatmap(
    df: pd.DataFrame,
    value_col: str = "importance_rel",
    title: str = "Random Forest Importance",
    figsize: tuple = (10, 6),
    cmap: str = "viridis",
    sort_by_mean: bool = True,
    log10: bool = False,
    epsilon: float = 1e-6
):
    """
    Plot a clean heatmap of metric x parameter sensitivity (linear or log10 scale).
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


def random_forest(
    df: pd.DataFrame,
    param_cols: List[str],
    output_path: str,
    metric_cols: List[str] = None,
    n_estimators: int = 200,
    max_depth: int = None,
    n_jobs: int = -1,
    random_state: int = 42,
    scale_inputs: bool = False,
    min_samples: int = 100,
    plot_path: str = None
):
    """
    Compute and save Random Forest permutation importance for each output metric.
    Optionally generate a clustered heatmap of relative importance.

    Parameters:
    - df: DataFrame (long format or aggregate)
    - param_cols: list of input parameter column names
    - output_path: output .tsv path
    - metric_cols: list of metric/output columns to use (optional)
    - plot_path: path to save the clustered heatmap (if provided)
    """
    records = []
    df = df.copy()

    if metric_cols is None:
        metric_cols = [c for c in df.columns if c not in param_cols and c not in ("uid", "cell_id")]

    df = df[param_cols + metric_cols].copy()

    X = df[param_cols].copy()
    if scale_inputs:
        X = pd.DataFrame(StandardScaler().fit_transform(X), columns=param_cols)

    for metric in metric_cols:
        dfx = df.dropna(subset=[metric] + param_cols)
        if dfx.shape[0] < min_samples:
            continue

        X_clean = X.loc[dfx.index]
        y = dfx[metric].values

        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=n_jobs,
            random_state=random_state
        )
        rf.fit(X_clean, y)
        y_pred = rf.predict(X_clean)

        r2 = r2_score(y, y_pred)
        rmse = mean_squared_error(y, y_pred)

        result = permutation_importance(rf, X_clean, y, n_repeats=5, random_state=random_state, n_jobs=n_jobs)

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
                "n_obs": len(X_clean)
            })

    df_rf = pd.DataFrame.from_records(records)
    if df_rf.empty:
        print(f"[RF] No valid data for Random Forest on {output_path}. Skipping.")
        return

    df_rf = df_rf.sort_values(by=['metric', 'importance_mean'], ascending=[True, False])
    df_rf.to_csv(output_path, sep="\t", index=False)
    print(f"[RF] Results saved to {output_path}")

    # --- Optional heatmap plot ---
    if plot_path is not None:
        try:
            base_path = Path(plot_path)
            suffix_keys = [
                "avg",
                # "std",
                # "median"
            ]
            if "dloop" in output_path:
                for key in suffix_keys:
                    sub_df = df_rf[df_rf["metric"].str.contains(key, case=False, na=False)]
                    if sub_df.empty:
                        continue

                    title_base = f"RF Importance – {key}"
                    for log in [False, True]:
                        suffix = f"{key}_log10" if log else key
                        sub_plot_path = base_path.with_name(f"{base_path.stem}_{suffix}{base_path.suffix}")
                        fig, _ = plot_rf_heatmap(
                            sub_df,
                            value_col="importance_rel",
                            title=title_base + (" (log)" if log else ""),
                            log10=log
                        )
                        fig.savefig(sub_plot_path, bbox_inches="tight")
                        print(f"[RF] Heatmap saved to {sub_plot_path}")
            else:
                for log in [False, True]:
                    suffix = "log10" if log else "linear"
                    full_path = base_path.with_name(f"{base_path.stem}_{suffix}{base_path.suffix}")
                    fig, _ = plot_rf_heatmap(
                        df_rf,
                        value_col="importance_rel",
                        title="RF Importance" + (" (log)" if log else ""),
                        log10=log
                    )
                    fig.savefig(full_path, bbox_inches="tight")
                    print(f"[RF] Heatmap saved to {full_path}")
        except Exception as e:
            print(f"[RF] Failed to generate heatmaps: {e}")