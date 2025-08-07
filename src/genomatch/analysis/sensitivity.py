import os
from os.path import join
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from genomatch.analysis.random_forest import random_forest
from genomatch.analysis.regression import anova
from genomatch.analysis.sobol import sensitivity_indices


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


def summarize_top_parameters(
        rf_df: pd.DataFrame,
        anova_df: pd.DataFrame,
        sensitivity_df: pd.DataFrame,
        top_n: int = 5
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
    rf_dir: str,
    anova_dir: str,
    changing_params: dict,
    n_samples: int = 100,
    do_anova: bool = True,
    do_rf: bool = True,
    do_sensit_indices: bool = True,
    do_summary: bool = True,
    plot_format: str = "pdf",
    n_jobs: int = -1,
    do_rf_plot_shap: bool = True,
    do_rf_plot_pdp: bool = True,
    do_rf_plot_heatmap: bool = True,
    rf_n_estimators: int = 100,
    rf_max_depth: int = None,
    rf_min_samples_leaf: int = 5,
    aggr_to_exclude: List[str] = None,
    top_n: int = 5
):
    """
    Full sensitivity analysis pipeline:
    - ANOVA on individual dloop stats (subsampled)
    - Random Forest importance on both individual and aggregated data
    - Sobol, Borgonovo Delta, Range Ratio on all aggregated metrics and calibration scores
    """

    os.makedirs(join(sensi_dir, "plots"), exist_ok=True)
    os.makedirs(join(rf_dir, "plots"), exist_ok=True)
    os.makedirs(join(anova_dir, "plots"), exist_ok=True)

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
            output_path=join(anova_dir, f"anova_on_dloops_sub{n_samples}.tsv")
        )
        step += 1

    # --- Random Forest on aggregated stats ---
    if do_rf:
        print(f"\n[SENSITIVITY {step}] Random Forest on aggregated dloop stats")
        if aggr_to_exclude is None:
            aggr_to_exclude = []

        excluded_cols = set(param_cols + ["uid", "n_cells"])
        metric_cols_dloop = [
            c for c in df_stats_dloops.columns
            if c not in excluded_cols and not any(k in c for k in aggr_to_exclude)
        ]

        random_forest(
            df=df_stats_dloops,
            param_cols=param_cols,
            name="RF_importance_on_dloops_aggregated",
            output_dir = Path(rf_dir),
            metric_cols=metric_cols_dloop,
            n_jobs=n_jobs,
            plot_pdp=do_rf_plot_pdp,
            plot_shap=do_rf_plot_shap,
            plot_heatmap=do_rf_plot_heatmap,
            plot_format=plot_format,
            n_estimators=rf_n_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=rf_min_samples_leaf
        )
        step += 1

        print(f"\n[SENSITIVITY {step}] Random Forest on aggregated recombination stats")
        metric_cols_recomb = [
            c for c in df_stats_recomb.columns
            if c not in excluded_cols and not any(k in c for k in aggr_to_exclude)
        ]

        random_forest(
            df=df_stats_recomb,
            param_cols=param_cols,
            name="RF_importance_on_recomb_aggregated",
            output_dir= Path(rf_dir),
            metric_cols=metric_cols_recomb,
            n_jobs=n_jobs,
            plot_pdp=do_rf_plot_pdp,
            plot_shap=do_rf_plot_shap,
            plot_heatmap=do_rf_plot_heatmap,
            plot_format=plot_format,
            n_estimators=rf_n_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=rf_min_samples_leaf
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
                out_path = join(rf_dir, f"RF_importance_on_{typ}_{don}_calib_scores.tsv")
                metric_cols = [c for c in df_calib.columns if "score" in c]
                random_forest(
                    df=df_calib,
                    param_cols=param_cols,
                    output_dir=Path(rf_dir),
                    metric_cols=metric_cols,
                    min_samples=50,
                    name=f"RF_importance_on_{typ}_{don}_calib_scores",
                    n_jobs=n_jobs,
                    plot_pdp=do_rf_plot_pdp,
                    plot_shap=do_rf_plot_shap,
                    plot_heatmap=do_rf_plot_heatmap,
                    plot_format=plot_format,
                    n_estimators=rf_n_estimators,
                    max_depth=rf_max_depth,
                    min_samples_leaf=rf_min_samples_leaf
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
        rf_df = pd.read_csv(join(rf_dir, "RF_importance_on_dloops_aggregated.tsv"), sep="\t")
        anova_df = pd.read_csv(join(anova_dir, f"anova_on_dloops_sub{n_samples}.tsv"), sep="\t")
        sensitivity_df = pd.read_csv(join(sensi_dir, "sensitivity_on_dloops_aggregated.tsv"), sep="\t")

        summary_df = summarize_top_parameters(
            rf_df=rf_df,
            anova_df=anova_df,
            sensitivity_df=sensitivity_df,
            top_n=top_n,
        )
        summary_df.to_csv(join(sensi_dir, f"top_{top_n}_dloops_parameters_summary.tsv"), sep="\t", index=False)


    print("\nSensitivity analysis completed.")
