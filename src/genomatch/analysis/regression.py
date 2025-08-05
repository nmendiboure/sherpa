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
        df_stats_dloops: pd.DataFrame,
        output_path: str,
        correction: str = "fdr_bh",
        alpha: float = 0.05,
        figure_format: str = "pdf"
) -> None :
    """
    Fit best regression model for each (param, metric) in top summary.
    Save direction, form, R2, p-value, and adjusted p-value.
    """

    metrics_of_interest = df_summary["metric"].unique().tolist()
    lm_to_test = {}

    # Merge parameter values into df_stats_dloops
    df = df_stats_dloops.reset_index(drop=True)

    for col in df.columns:
        if col in df_params.columns:
            continue

        if col in metrics_of_interest:
            # Get the associated parameter for the metric
            associated_params = df_summary[df_summary["metric"] == col]["param"].unique().tolist()
            lm_to_test[col] = associated_params


    pass




