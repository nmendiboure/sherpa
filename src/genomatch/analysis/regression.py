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
        df_stats_dloops: pd.DataFrame,
        output_path: str,
        correction: str = "fdr_bh",
        alpha: float = 0.05,
        figure_format: str = "pdf"
) -> None :
    """
    For each (param, metric) pair, fit various univariate regression models:
    - linear, log, exp, log-log, inverse, sqrt, quadratic, cubic
    Select the best model based on adjusted R², AIC, BIC, and adjusted p-value.

    Output:
    - model form
    - slope coefficient
    - adjusted R²
    - AIC, BIC
    - raw and adjusted p-value
    - statistical significance (boolean)
    """


    # Merge parameter values into df_stats_dloops
    df = df_stats_dloops.reset_index(drop=True)

    params = [col for col in df_params.columns if col in df.columns]
    metrics = [col for col in df.columns if col not in df_params.columns]

    results = []
    for metric in metrics:
        for param in params:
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

                # --- LINEAR: y = a*x + b
                X_lin = add_constant(x)
                model_lin = sm.OLS(y, X_lin).fit()
                models.append(("linear", model_lin.rsquared_adj, model_lin.pvalues[1], model_lin.params[1],
                               model_lin.aic, model_lin.bic))

                # --- LOG: y = a*log(x) + b
                if np.all(x > 0):
                    X_log = add_constant(np.log10(x))
                    model_log = sm.OLS(y, X_log).fit()
                    models.append(("log", model_log.rsquared_adj, model_log.pvalues[1], model_log.params[1],
                                   model_log.aic, model_log.bic))

                # --- LOG-LOG: log(y) = a*log(x) + b ⇨ y = x^a * 10^b
                if np.all(x > 0) and np.all(y > 0):
                    X_ll = add_constant(np.log10(x))
                    model_ll = sm.OLS(np.log10(y), X_ll).fit()
                    y_pred = 10 ** model_ll.predict(X_ll)
                    r2_ll = r2_score(y, y_pred)
                    models.append(
                        ("log-log", r2_ll, model_ll.pvalues[1], model_ll.params[1], model_ll.aic, model_ll.bic))

                # --- EXPONENTIAL: log(y) = a*x + b ⇨ y = 10^(a*x + b)
                if np.all(y > 0):
                    log_y = np.log10(y)
                    X_exp = add_constant(x)
                    model_exp = sm.OLS(log_y, X_exp).fit()
                    y_pred = 10 ** model_exp.predict(X_exp)
                    r2_exp = r2_score(y, y_pred)
                    models.append(
                        ("exp", r2_exp, model_exp.pvalues[1], model_exp.params[1], model_exp.aic, model_exp.bic))

                # --- INVERSE: y = a / x + b
                if np.all(x > 0):
                    X_inv = add_constant(1 / x)
                    model_inv = sm.OLS(y, X_inv).fit()
                    models.append(("inverse", model_inv.rsquared_adj, model_inv.pvalues[1], model_inv.params[1],
                                   model_inv.aic, model_inv.bic))

                # --- SQRT: y = a * sqrt(x) + b
                if np.all(x >= 0):
                    X_sqrt = add_constant(np.sqrt(x))
                    model_sqrt = sm.OLS(y, X_sqrt).fit()
                    models.append(("sqrt", model_sqrt.rsquared_adj, model_sqrt.pvalues[1], model_sqrt.params[1],
                                   model_sqrt.aic, model_sqrt.bic))

                # --- QUADRATIC: y = ax + bx² + c
                X_quad = add_constant(np.hstack([x, x ** 2]))
                model_quad = sm.OLS(y, X_quad).fit()
                models.append(("quadratic", model_quad.rsquared_adj, model_quad.pvalues[1], model_quad.params[1],
                               model_quad.aic, model_quad.bic))

                # --- CUBIC: y = ax + bx² + cx³ + d
                X_cubic = add_constant(np.hstack([x, x ** 2, x ** 3]))
                model_cubic = sm.OLS(y, X_cubic).fit()
                models.append(("cubic", model_cubic.rsquared_adj, model_cubic.pvalues[1], model_cubic.params[1],
                               model_cubic.aic, model_cubic.bic))

            # Extract raw p-values and adjust
            raw_pvals = [m[2] for m in models]
            _, pvals_adj, _, _ = multipletests(raw_pvals, method=correction)


            # Only consider statistically significant models
            models_sig = [
                (name, r2, pval, coef, aic, bic, p_adj)
                for (p_adj, (name, r2, pval, coef, aic, bic)) in zip(pvals_adj, models)
                if p_adj < alpha
            ]
            if not models_sig:
                continue

            # Select best model among significant ones (highest adjusted R²)
            best_idx = np.argmax([m[1] for m in models_sig])
            model_name, r2, pval, coef, aic, bic, p_adj = models_sig[best_idx]

            results.append({
                "metric": metric,
                "param": param,
                "best_model": model_name,
                "direction": "positive" if coef > 0 else "negative",
                "coef": round(coef, 5),
                "r2_adj": round(r2, 6),
                "aic": round(aic, 6),
                "bic": round(bic, 6),
                "p_value": round(pval, 10),
                "p_value_adj": round(p_adj, 10),
                "significant": True
            })
    df_out = pd.DataFrame.from_records(results)
    df_out.sort_values(["r2_adj", "aic", "bic", "p_value_adj"], ascending=[False, True, True, True], inplace=True)
    df_out.to_csv(output_path, sep="\t", index=False)
    print(f"[REGRESSION] Saved to {output_path}")




