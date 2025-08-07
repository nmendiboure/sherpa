import warnings
from functools import reduce
from operator import add
from typing import Dict
from typing import List

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pygam import LinearGAM, s
from sklearn.metrics import r2_score
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.tools import add_constant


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


def univar_lm(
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




def bic_gam(gam, X, y):
    """
    Compute Schwarz’ Bayesian Information Criterion for a **fitted** pyGAM.

    Parameters
    ----------
    gam : pygam.LinearGAM
        A model that has already been `.fit`.
    X, y : ndarray
        Data the model was fitted on (required for the log-likelihood).

    Returns
    -------
    float
        BIC value: lower ⇒ better balance between goodness-of-fit and parsimony.

    Notes
    -----
    BIC  =  k · ln(n)  −  2 · ln(L)
    where
        n   –  sample size,
        k   –  effective degrees of freedom (trace of the smoother matrix),
        lnL –  total log-likelihood.
    """

    n, k = len(y), gam.statistics_['edof']   # sample size and effective parameters
    ll   = gam.loglikelihood(X, y).sum()     # total log-likelihood
    return np.log(n) * k - 2 * ll            # classic BIC formula


def gam_model(
        df_params,
        df_stats,
        output_path,
        n_splines=25,
        spline_degree=3,
        min_samples=20,
        share_method="var"
):
    """
    Fit one GAM per response column and export a tidy importance table.

    Parameters
    ----------
    df_params : DataFrame
        Columns considered **predictors** (their names define the candidate set).
    df_stats : DataFrame
        Full data table, including response columns (“metrics”) and the
        predictors listed in *df_params*.
    output_path : str
        Destination *.tsv* file.
    n_splines : int, default=10
        Upper bound on the number of knots per spline (complexity budget).
    spline_degree : {1,2,3,4}, default=3
        Polynomial degree of each spline piece (3 = cubic, the usual choice).
    min_samples : int, default=20
        Skip a metric if fewer rows than this remain after dropping NAs.
    share_method : {"var", "deltaR2"}, default="var"
        * "var"    → fast variance-ratio share;
        * "deltaR2" (alias “ΔR2”) → refit without the variable and measure R² drop.

    Notes
    -----
    • The spline template is built **once** and reused, speeding up the loop.
    • AIC & AICc are taken directly from `gam.statistics_`.
    • BIC is added via the `bic_gam` helper above.
    """
    # ------------------------------------------------------------------ #
    # 0.  Identify response (metric) and predictor (param) columns
    # ------------------------------------------------------------------ #
    df        = df_stats.copy()
    metrics   = [c for c in df.columns if c not in df_params.columns]
    params    = [c for c in df_params.columns if c in df.columns]

    # ------------------------------------------------------------------ #
    # 1.  Pre-build the additive spline template   f1 + f2 + ... + fp
    # ------------------------------------------------------------------ #
    terms_tpl = reduce(
        add,
        [s(i, n_splines=n_splines, spline_order=spline_degree)
         for i in range(len(params))]
    )

    results = []  # will become our final DataFrame

    # ------------------------------------------------------------------ #
    # 2.  Loop over each response (“metric”) and fit a GAM
    # ------------------------------------------------------------------ #
    for metric in metrics:

        # a.  Drop rows where either the metric or any predictor is NA
        dfx = df[[metric] + params].dropna()

        # b.  Ensure enough rows to identify the model
        needed = n_splines * len(params) + 1
        if len(dfx) < max(min_samples, needed):
            continue  # skip this metric → too little data

        # c.  Fit the model
        X, y = dfx[params].values, dfx[metric].values
        gam  = LinearGAM(terms_tpl).fit(X, y)

        # d.  Global diagnostics
        y_hat = gam.predict(X)
        r2    = r2_score(y, y_hat)
        aic   = gam.statistics_['AIC']
        aicc  = gam.statistics_['AICc']
        bic   = bic_gam(gam, X, y)

        var_yhat = np.var(y_hat, ddof=1)       # total variance of prediction

        # Helpers to map coefficients → variable
        coef_idx = np.cumsum([0] + [t.n_coefs for t in gam.terms])

        # ------------------------------------------------------------------ #
        # 3.  Loop over each predictor and measure its own contribution
        # ------------------------------------------------------------------ #
        for j, param in enumerate(params):
            pval = gam.statistics_['p_values'][j + 1]        # skip intercept
            idx0, idx1 = coef_idx[j], coef_idx[j + 1]
            edof_j = gam.statistics_['edof_per_coef'][idx0: idx1].sum()

            # ---- 3a. Share of variance (fast) ------------------------- #
            share_var = (np.var(gam.partial_dependence(j, X=X), ddof=1)
                         / var_yhat)

            # ---- 3b. Share via ΔR² (slow but strict) ------------------ #
            if share_method.lower() in ("deltaR2", "deltar2", "dr2"):
                other_terms = reduce(
                    add,
                    [s(k, n_splines=n_splines, spline_order=spline_degree)
                     for k in range(len(params)) if k != j]
                )
                r2_minus = LinearGAM(other_terms).fit(X, y).score(X, y)
                share_delta_r2 = max(r2 - r2_minus, 0.0)
            else:  # default “var” path
                share_delta_r2 = np.nan

            # ---- 3c.  Save the row ------------------------------------ #
            results.append({
                "metric"        : metric,
                "param"         : param,
                "r2_tot"        : round(r2, 4),
                "share_var"     : round(share_var, 4),
                "share_delta_r2": round(share_delta_r2, 4),
                "p_value"       : round(pval, 6),
                "signif"        : pval < 0.05,
                "edof"          : round(edof_j, 2),
                "n_spl"         : n_splines,
                "degree"        : spline_degree,
                "AIC"           : round(aic, 1),
                "BIC"           : round(bic, 1),
            })


    if not results:
        print("[GAM] No valid data for GAM regression. Skipping.")
        return


    (pd.DataFrame(results)
        .sort_values(["metric", "share_var", "share_delta_r2"],
                     ascending=[True, False, False])
        .to_csv(output_path, sep="\t", index=False))

    print(f"[GAM] Results saved to {output_path}")
