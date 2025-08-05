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
        min_r2: float = 0.6,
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

    results = []
    for metric, param_list in lm_to_test.items():
        for param in param_list:
            if param not in df.columns or metric not in df.columns:
                continue

            dfx = df[[param, metric]].dropna()
            if len(dfx) < 10:
                continue

            x = dfx[param].values.reshape(-1, 1)
            y = dfx[metric].values

            models = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                # Linear
                X_lin = add_constant(x)
                model_lin = sm.OLS(y, X_lin).fit()
                models.append(("linear", model_lin.rsquared, model_lin.pvalues[1], model_lin.params[1]))

                # Log
                if np.all(x > 0):
                    X_log = add_constant(np.log10(x))
                    model_log = sm.OLS(y, X_log).fit()
                    models.append(("log", model_log.rsquared, model_log.pvalues[1], model_log.params[1]))

                # Log-log
                if np.all(x > 0) and np.all(y > 0):
                    X_ll = add_constant(np.log10(x))
                    model_ll = sm.OLS(np.log10(y), X_ll).fit()
                    y_pred = 10 ** model_ll.predict(X_ll)
                    r2_ll = r2_score(y, y_pred)
                    models.append(("log-log", r2_ll, model_ll.pvalues[1], model_ll.params[1]))

                # Exp
                if np.all(y > 0):
                    log_y = np.log10(y)
                    X_exp = add_constant(x)
                    model_exp = sm.OLS(log_y, X_exp).fit()
                    y_pred = 10 ** model_exp.predict(X_exp)
                    r2_exp = r2_score(y, y_pred)
                    models.append(("exp", r2_exp, model_exp.pvalues[1], model_exp.params[1]))

                # Inverse
                if np.all(x > 0):
                    X_inv = add_constant(1 / x)
                    model_inv = sm.OLS(y, X_inv).fit()
                    models.append(("inverse", model_inv.rsquared, model_inv.pvalues[1], model_inv.params[1]))

                # Square root
                if np.all(x >= 0):
                    X_sqrt = add_constant(np.sqrt(x))
                    model_sqrt = sm.OLS(y, X_sqrt).fit()
                    models.append(("sqrt", model_sqrt.rsquared, model_sqrt.pvalues[1], model_sqrt.params[1]))

                # Quadratic
                X_quad = add_constant(np.hstack([x, x ** 2]))
                model_quad = sm.OLS(y, X_quad).fit()
                models.append(("quadratic", model_quad.rsquared, model_quad.pvalues[1], model_quad.params[1]))

                # Cubic
                X_cubic = add_constant(np.hstack([x, x ** 2, x ** 3]))
                model_cubic = sm.OLS(y, X_cubic).fit()
                models.append(("cubic", model_cubic.rsquared, model_cubic.pvalues[1], model_cubic.params[1]))

            # Correction p-value
            pvals = [m[2] for m in models]
            _, pvals_adj, _, _ = multipletests(pvals, method=correction)
            best_idx = np.argmax([m[1] for m in models])

            model_name, r2, pval, coef = models[best_idx]
            pval_adj = pvals_adj[best_idx]

            results.append({
                "metric": metric,
                "param": param,
                "best_model": model_name,
                "coef": round(coef, 5),
                "r2_score": round(r2, 5),
                "p_value": pval,
                "p_value_adj": pval_adj,
                "significant": pval_adj < alpha
            })

    df_out = pd.DataFrame.from_records(results)
    df_out = df_out.loc[df_out["r2_score"] > min_r2].reset_index(drop=True)
    df_out.to_csv(output_path, sep="\t", index=False)
    print(f"[REGRESSION] Saved to {output_path}")




