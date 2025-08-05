import os
from os.path import join
from pathlib import Path
from typing import List, Tuple, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.formula.api import ols

import genomatch.utils as utils


def anova(
        df_long: pd.DataFrame,
        changing_params: Dict[str, List[float]],
        output_path: str,
):
    """
    Compute multi-factor ANOVA on each simulation statistic using individual trajectories (cells).
    Output: One summary .tsv per statistic with F, p-value, variance explained for each parameter.
    """
    # Metadata
    changing_params_keys = list(changing_params.keys())

    #  For each statistic, do multifactorial ANOVA
    stats_cols = [c for c in df_long.columns if c not in ['uid', 'cell_id'] + changing_params_keys]
    records = []
    for stat in stats_cols:
        dfx = df_long.dropna(subset=[stat] + changing_params_keys)
        dfx = dfx.loc[:, ['uid', 'cell_id'] + changing_params_keys + [stat]]

        # Build formula: stat ~ C(param1) + C(param2) + ...
        formula = f"{stat} ~ " + " + ".join([f"C({p})" for p in changing_params_keys])
        model = ols(formula, data=dfx).fit()
        anova_res = sm.stats.anova_lm(model, typ=2)

        for param in changing_params_keys:
            row = anova_res.loc[f"C({param})"]
            effect_sum_sq = row['sum_sq']
            total_sum_sq = anova_res['sum_sq'].sum()
            variance_explained = effect_sum_sq / (total_sum_sq + 1e-12)
            F_value = row['F']
            p_value = row['PR(>F)']
            records.append({
                'metric': stat,
                'param': param,
                'effect_sum_sq': round(effect_sum_sq, 8),
                'total_sum_sq': round(total_sum_sq, 8),
                'variance_explained': round(variance_explained, 8),
                'F_statistic': round(F_value, 8),
                'p_value': round(p_value, 8)
            })
    df_out = pd.DataFrame.from_records(records)
    df_out = df_out.sort_values(by=['metric', 'variance_explained'], ascending=[True, False])
    df_out.to_csv(output_path, sep='\t', index=False)
    print("[ANOVA] summary done.")

def build_long_df(
        list_of_df: List[Tuple[str, pd.DataFrame]],
        changing_params,
        df_params,
        n_sample=None
):
    all_rows = []
    for simu, df, in list_of_df:
        df = df.loc[[c for c in df.index if "dloop" in c], :]
        s_params = {k: float(df_params[df_params['uid'] == simu][k].iloc[0]) for k in changing_params}
        df.replace([np.inf, -np.inf, float('inf'), 'inf'], np.nan, inplace=True)
        if df.shape[1] > n_sample and n_sample is not None:
            df = df.sample(n=n_sample, axis=1, random_state=42)
        for col in df.columns:
            row = {p: v for p, v in s_params.items()}
            row.update(df[col].to_dict())
            row['uid'] = int(simu)
            row['cell_id'] = col
            all_rows.append(row)
    df_long = pd.DataFrame(all_rows)
    return df_long.apply(pd.to_numeric, errors="coerce")


def delta_borgonovo(df, param_cols, metric_cols, n_bins=10):
    """
    Compute Borgonovo's delta index, a global sensitivity measure that captures
    how much a parameter affects the entire distribution of an output, not just its average.

    In other words, Delta measures whether changing a parameter alters not only the mean
    (average) value of your result, but also the spread, shape, or overall pattern
    of possible outcomes.

    Method (simple version):
    ------------------------
    For each value (or range) of a parameter, we look at the distribution of the output metric.
    We then compare this conditional distribution to the overall distribution of the output
    using the Wasserstein (Earth Mover's) score—a way of quantifying how "different"
    two distributions are.

    The delta index is the average of these scores, normalized so that:
        - A delta close to 0 means the parameter has little or no effect on the output's distribution.
        - A delta close to 1 means that changing the parameter leads to large changes in the
          distribution (not just in the mean, but in spread, shape, or probability of extreme outcomes).

    This makes delta particularly useful for detecting complex or nonlinear effects of a parameter,
    including cases where the parameter changes the variability or risk of extreme events,
    not just the central tendency.
    """

    records = []
    for metric in metric_cols:
        dfx = df.dropna(subset=[metric] + param_cols)
        y = dfx[metric].values
        hist_bins = np.histogram_bin_edges(y, bins=n_bins)
        bin_centers = 0.5 * (hist_bins[:-1] + hist_bins[1:])
        for param in param_cols:
            grouped = dfx.groupby(param)[metric]
            scores = []
            global_hist, _ = np.histogram(y, bins=hist_bins, density=True)
            global_hist = global_hist / (np.sum(global_hist) + 1e-12)
            for name, group in grouped:
                if group.shape[0] < 2:
                    continue
                group_hist, _ = np.histogram(group, bins=hist_bins, density=True)
                group_hist = group_hist / (np.sum(group_hist) + 1e-12)
                # Use bin_centers as “positions”
                dist = wasserstein_distance(bin_centers, bin_centers, u_weights=global_hist, v_weights=group_hist)
                # Optionally normalize by total_range, to bound delta between 0 and 1
                dist = dist / (np.ptp(y) + 1e-12)
                scores.append(dist)
            delta = np.mean(scores) if scores else np.nan
            records.append({
                'metric': metric,
                'param': param,
                'delta_borgonovo': delta,
                'n_levels': grouped.ngroups,
                'n_obs': dfx.shape[0],
            })
    return pd.DataFrame.from_records(records)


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



def range_sensitivity(df, param_cols, metric_cols):
    """
        Compute the "range sensitivity" index, a simple measure of how much
        a parameter can affect the average value of an output metric.

        In plain terms:
        ---------------
        For each possible value of a parameter, we calculate the average (mean)
        of the output metric. We then look at how far these averages can be apart
        (the largest difference between them).

        Finally, we compare this difference to the total observed range of the output metric
        (from the smallest to the largest value found in your data).

        The resulting ratio tells you:
            - If the value is close to 0: Changing this parameter does not strongly
              affect the average outcome.
            - If the value is close to 1: By moving the parameter from its lowest
              to its highest value, you can shift the average outcome over nearly the
              entire range observed for this metric.

        This index is useful for spotting parameters that can have a big "maximal" effect
        on results—even if this effect only occurs for specific parameter values.
        """

    records = []
    for metric in metric_cols:
        dfx = df.dropna(subset=[metric] + param_cols)
        total_range = dfx[metric].max() - dfx[metric].min()
        for param in param_cols:
            means = dfx.groupby(param)[metric].mean()
            mean_diff = means.max() - means.min()
            range_ratio = mean_diff / (total_range + 1e-12)
            records.append({
                'metric': metric,
                'param': param,
                'range_ratio': range_ratio,
                'mean_diff': mean_diff,
                'total_range': total_range,
                'n_levels': dfx[param].nunique(),
                'n_obs': dfx.shape[0],
            })
    return pd.DataFrame.from_records(records)


def sensitivity_indices(
        df,
        param_cols,
        output_path,
        metric_cols
):
    """
    Compute and export Sobol, Borgonovo Delta, and Range Ratio sensitivity indices
    for all metrics and parameters in a single structured .tsv file.
    """

    sobol_df = sobol_indices(df, param_cols, metric_cols)
    delta_df = delta_borgonovo(df, param_cols, metric_cols)
    range_df = range_sensitivity(df, param_cols, metric_cols)
    # Merge all on (metric, param)
    all_df = sobol_df.merge(delta_df, on=['metric','param','n_levels','n_obs'], how='outer')
    all_df = all_df.merge(range_df, on=['metric','param','n_levels','n_obs'], how='outer')
    # Order columns for clarity
    cols = [
        'metric',
        'param',
        'sobol_first_order_index',
        'sobol_total_order_index',
        'delta_borgonovo',
        'range_ratio',
        'mean_diff',
        'total_range',
        'n_levels',
        'n_obs'
    ]
    all_df = all_df[cols].round(decimals=8)

    all_df.to_csv(output_path, sep='\t', index=False)
    print(f"[Sensitivity] Processed and saved to {output_path}")


def sobol_indices(df, param_cols, metric_cols):
    """
    Compute first-order and total-order Sobol indices for each parameter and metric.

    S1: Variance explained by parameter alone.
    ST: Variance explained by parameter + all its interactions.
    """
    records = []
    for metric in metric_cols:
        dfx = df.dropna(subset=[metric] + param_cols)
        y = dfx[metric].values
        var_y = np.nanvar(y)
        n_obs = dfx.shape[0]
        for param in param_cols:
            n_levels = dfx[param].nunique()
            # S1
            means_by_p = dfx.groupby(param)[metric].mean()
            s1 = np.nanvar(means_by_p.values) / (var_y + 1e-12)
            # ST
            others = [p for p in param_cols if p != param]
            if others:
                means_by_others = dfx.groupby(others)[metric].mean()
                st = max(0, 1 - (np.nanvar(means_by_others.values) / (var_y + 1e-12)))
            else:
                st = np.nan
            records.append({
                'metric': metric,
                'param': param,
                'sobol_first_order_index': s1,
                'sobol_total_order_index': st,
                'n_levels': n_levels,
                'n_obs': n_obs,
            })

    return pd.DataFrame.from_records(records)


def summarize_top_parameters(
        rf_df: pd.DataFrame,
        anova_df: pd.DataFrame,
        sensitivity_df: pd.DataFrame,
        top_n: int = 5,
        unify_metrics: bool = True
) -> pd.DataFrame:
    """
    Intersect top parameters across multiple sensitivity analysis methods (RF, ANOVA, Sobol, Delta, Range).
    Return a summary DataFrame with method-wise scores and consensus ranking.
    """

    def get_top_params(df, method_col, value_col, ascending=False):
        top_records = []
        for metric, group in df.groupby("metric"):
            sorted_group = group.sort_values(by=value_col, ascending=ascending).head(top_n)
            for _, row in sorted_group.iterrows():
                top_records.append((metric, row["param"], row[value_col]))
        return pd.DataFrame(top_records, columns=["metric", "param", method_col])

    # --- Extract top N by method ---
    rf_top      = get_top_params(rf_df, "rf_importance", "importance_rel")
    anova_top   = get_top_params(anova_df, "anova_var_exp", "variance_explained")
    sobol_top   = get_top_params(sensitivity_df, "sobol", "sobol_first_order_index")
    delta_top   = get_top_params(sensitivity_df, "delta", "delta_borgonovo")
    range_top   = get_top_params(sensitivity_df, "range", "range_ratio")

    # --- Merge all ---
    df_all = rf_top.merge(anova_top, on=["metric", "param"], how="outer")
    df_all = df_all.merge(sobol_top, on=["metric", "param"], how="outer")
    df_all = df_all.merge(delta_top, on=["metric", "param"], how="outer")
    df_all = df_all.merge(range_top, on=["metric", "param"], how="outer")

    method_cols = ["rf_importance", "anova_var_exp", "sobol", "delta", "range"]

    if unify_metrics:
        df_all["metric_normalized"] = df_all["metric"].apply(utils.unify_metric_name)
        df_summary = (
            df_all
            .groupby(["metric_normalized", "param"], as_index=False)
            .agg({
                "rf_importance": "max",
                "anova_var_exp": "max",
                "sobol": "max",
                "delta": "max",
                "range": "max",
            })
        )


        # Count how many methods contributed
        df_summary["n_methods"] = df_summary[method_cols].notna().sum(axis=1)
        df_summary = df_summary[df_summary["n_methods"] > 2]

        # Rename column for consistency
        df_summary.rename(columns={"metric_normalized": "metric"}, inplace=True)

        # --- Sort by metric then by consensus rank ---
        df_summary = df_summary.sort_values(
            by=["metric", "n_methods"] + method_cols,
            ascending=[True, False] + [False] * len(method_cols)
        )

        return df_summary

    else:
        df_all["n_methods"] = df_all[method_cols].notna().sum(axis=1)
        df_all = df_all.sort_values(
            by=["metric", "n_methods"] + method_cols,
            ascending=[True, False] + [False] * len(method_cols)
        )

        return df_all


def main(
    df_params: pd.DataFrame,
    records_stats_df_storage: list,
    df_stats_dloops: pd.DataFrame,
    df_stats_recomb: pd.DataFrame,
    donors: list,
    dlc_calib_dir: str,
    dle_calib_dir: str,
    sensi_dir: str,
    changing_params: dict,
    n_samples: int = 100,
    do_anova: bool = True,
    do_rf: bool = True,
    do_sensit_indices: bool = True,
    do_summary: bool = True,
    top_n: int = 5
):
    """
    Full sensitivity analysis pipeline:
    - ANOVA on individual dloop stats (subsampled)
    - Random Forest importance on both individual and aggregated data
    - Sobol, Borgonovo Delta, Range Ratio on all aggregated metrics and calibration scores
    """

    os.makedirs(sensi_dir, exist_ok=True)
    os.makedirs(join(sensi_dir, "plots"), exist_ok=True)
    param_cols = list(changing_params.keys())
    
    step: int = 0
    
    # --- Subsample individual cell stats (dloops) ---
    df_long_path = join(sensi_dir, f"subsampled_{n_samples}_individual_dloops.tsv")

    if not os.path.exists(df_long_path):
        print(f"\n[SENSITIVITY {step}] Subsampling {n_samples} cells per simulation for ANOVA")
        df_long = build_long_df(
            list_of_df=records_stats_df_storage,
            changing_params=changing_params,
            df_params=df_params,
            n_sample=n_samples
        )
        df_long.to_csv(df_long_path, sep="\t", index=False)
    else:
        df_long = pd.read_csv(df_long_path, sep="\t")
        
        step += 1

    # --- ANOVA on individual stats ---
    if do_anova:
        print(f"\n[SENSITIVITY {step}] ANOVA on individual dloop data")
        anova(
            df_long=df_long,
            changing_params=changing_params,
            output_path=join(sensi_dir, f"anova_on_dloops_sub{n_samples}.tsv")
        )
        step += 1

    # --- Random Forest on aggregated stats ---
    if do_rf:
        print(f"\n[SENSITIVITY {step}] Random Forest on aggregated dloop stats")
        random_forest(
            df=df_stats_dloops,
            param_cols=param_cols,
            output_path=join(sensi_dir, "RF_importance_on_dloops_aggregated.tsv"),
            plot_path=join(sensi_dir, "plots", "RF_importance_on_dloops_aggregated.png")
        )
        step += 1

        print(f"\n[SENSITIVITY {step}] Random Forest on aggregated recombination stats")
        random_forest(
            df=df_stats_recomb,
            param_cols=param_cols,
            output_path=join(sensi_dir, "RF_importance_on_recomb_aggregated.tsv"),
            plot_path=join(sensi_dir, "plots", "RF_importance_on_recomb_aggregated.png")
        )
        step += 1

        # --- Random Forest on DLC & DLC scores ---
        print(f"\n[SENSITIVITY {step}] Random Forest on DLC & DLE scores")
        for don in donors:
            for typ in ["dlc", "dle"]:
                calib_dir = dlc_calib_dir if typ == "dlc" else dle_calib_dir
                calib_path = join(calib_dir, f"{typ}_calibration_{don}_scores.tsv")
                if not os.path.exists(calib_path):
                    print(f"[Warning] Calibration scores file {calib_path} does not exist. Skipping.")
                    continue
                df_calib = pd.read_csv(calib_path, sep="\t", index_col=0)
                out_path = join(sensi_dir, f"RF_importance_on_{typ}_{don}_calib_scores.tsv")
                metric_cols = [c for c in df_calib.columns if "score" in c]
                random_forest(
                    df=df_calib,
                    param_cols=param_cols,
                    output_path=out_path,
                    metric_cols=metric_cols,
                    min_samples=50,
                    plot_path=join(sensi_dir, "plots", f"RF_importance_on_{typ}_{don}_calib_scores.png")
                )
        step += 1

    if do_sensit_indices:
        # --- Sobol, Delta, Range on calibration scores ---
        print(f"\n[SENSITIVITY {step}] Sensitivity on calibration scores (Sobol, Delta, Range)")
        for don in donors:
            for typ in ["dlc", "dle"]:
                calib_dir = dlc_calib_dir if typ == "dlc" else dle_calib_dir
                calib_path = join(calib_dir, f"{typ}_calibration_{don}_scores.tsv")
                if not os.path.exists(calib_path):
                    print(f"[Warning] Calibration scores file {calib_path} does not exist. Skipping.")
                    continue
                df_calib = pd.read_csv(calib_path, sep="\t", index_col=0)
                out_path = join(sensi_dir, f"sensitivity_on_{typ}_{don}_calib_score.tsv")
                metric_cols = [c for c in df_calib.columns if "score" in c]
                sensitivity_indices(
                    df=df_calib,
                    param_cols=param_cols,
                    metric_cols=metric_cols,
                    output_path=out_path
                )
        step += 1
    
        # --- Sobol, Delta, Range on dloop and recombination aggregates ---
        print(f"\n[SENSITIVITY {step}] Sensitivity on aggregated dloop and recombination stats")
        metric_cols_dloop = [c for c in df_stats_dloops.columns if c not in param_cols + ["uid", "n_cells"]]
        metric_cols_recomb = [c for c in df_stats_recomb.columns if c not in param_cols + ["uid", "n_cells"]]
    
        sensitivity_indices(
            df=df_stats_dloops,
            param_cols=param_cols,
            metric_cols=metric_cols_dloop,
            output_path=join(sensi_dir, "sensitivity_on_dloops_aggregated.tsv")
        )
    
        sensitivity_indices(
            df=df_stats_recomb,
            param_cols=param_cols,
            metric_cols=metric_cols_recomb,
            output_path=join(sensi_dir, "sensitivity_on_recomb_aggregated.tsv")
        )
        
        step += 1


    if do_summary:
        # --- Summarize top parameters across methods ---

        print(f"\n[SENSITIVITY {step}] Summarizing top parameters across methods")
        rf_df = pd.read_csv(join(sensi_dir, "RF_importance_on_dloops_aggregated.tsv"), sep="\t")
        anova_df = pd.read_csv(join(sensi_dir, f"anova_on_dloops_sub{n_samples}.tsv"), sep="\t")
        sensitivity_df = pd.read_csv(join(sensi_dir, "sensitivity_on_dloops_aggregated.tsv"), sep="\t")

        summary_df = summarize_top_parameters(
            rf_df=rf_df,
            anova_df=anova_df,
            sensitivity_df=sensitivity_df,
            top_n=top_n,
            unify_metrics=True
        )
        summary_df.to_csv(join(sensi_dir, f"top_{top_n}_dloops_parameters_unify_summary.tsv"), sep="\t", index=False)

        summary_df = summarize_top_parameters(
            rf_df=rf_df,
            anova_df=anova_df,
            sensitivity_df=sensitivity_df,
            top_n=top_n,
            unify_metrics=False
        )
        summary_df.to_csv(join(sensi_dir, f"top_{top_n}_dloops_parameters_summary.tsv"), sep="\t", index=False)


    print("\nSensitivity analysis completed.")
