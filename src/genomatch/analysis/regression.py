import warnings

import numpy as np
import pandas as pd
from collections import defaultdict
import statsmodels.api as sm
from sklearn.metrics import r2_score, mean_squared_error
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.tools import add_constant
import genomatch.utils as utils

from typing import List, Tuple

def linear_model(
        df_params: pd.DataFrame,
        df_summary: pd.DataFrame,
        records_stats_df_list: List[Tuple[int, pd.DataFrame]],
        output_path: str,
        correction: str = "fdr_bh",
        alpha: float = 0.05,
        figure_format: str = "pdf"
) -> None :
    """
    Fit best regression model for each (param, metric) in top summary.
    Save direction, form, R2, p-value, and adjusted p-value.
    """

    # Rebuild long df with all cells and selected stats
    top_metrics = df_summary["metric"].unique().tolist()
    top_params = df_summary["param"].unique().tolist()

    all_rows = []
    for simu, df_stat in records_stats_df_list:
        if df_stat.empty: continue
        s_params = df_params[df_params['uid'] == simu].iloc[0]
        p_dict = {p: s_params[p] for p in top_params}
        df_stat = df_stat.copy()
        index = list(df_stat.index)
        index_unified = [utils.unify_metric_name(i) for i in index]
        df_stat.index = index_unified
        df_stat.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_stat = df_stat.loc[top_metrics, :]
        for col in df_stat.columns:
            val = df_stat[col]
            row = {"uid": simu, "metric": col, "value": val}
            row.update(p_dict)
            all_rows.append(row)

    df_long = pd.DataFrame(all_rows).dropna()
    if df_long.empty:
        print("[REGRESSION] No valid data. Aborting.")
        return

    # Store results
    records = []
    for _, row in df_summary.iterrows():
        metric = row["metric"]
        param = row["param"]

        df_sub = df_long[[param, "value"]].rename(columns={param: "x", "value": "y"}).dropna()
        if len(df_sub) < 10:
            continue

        x = df_sub["x"].values.reshape(-1, 1)
        y = df_sub["y"].values



    pass



