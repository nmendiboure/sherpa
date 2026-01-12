import warnings
from functools import reduce
from operator import add
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pygam import LinearGAM, s
from sklearn.metrics import r2_score
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.tools import add_constant


# ------------------------- helper functions ------------------------- #

def _aggregate_regression_to_family(
    df: pd.DataFrame,
    metric2fam: Dict[str, str],
    *,
    value_col: str,
    signif_col: Optional[str] = None,
    normalize_within_family: bool = True,
) -> pd.DataFrame:
    """
    Aggregate (metric,param,value_col) regression table into (family,param,value_col).

    - family = metric2fam[metric]
    - value = mean across metrics in the family, for each param
    - if signif_col is provided, we also compute n_sig / n_total per (family,param)
    - optional renorm per family (sum over params = 1) for heatmaps/consensus

    Output keeps column 'metric' as the family name for compatibility with consensus code.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["metric", "param", value_col, "rank"])

    if not {"metric", "param", value_col}.issubset(df.columns):
        raise ValueError(f"[AGG_FAM] Missing columns in df: need metric,param,{value_col}")

    out = df.copy()
    out["family"] = out["metric"].map(metric2fam)
    out = out.dropna(subset=["family", "param", value_col])

    # numeric + finite
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=[value_col])

    aggs = {value_col: (value_col, "mean"), "n_metrics": ("metric", "count")}

    if signif_col is not None and signif_col in out.columns:
        out[signif_col] = out[signif_col].astype(bool)
        aggs["n_sig"] = (signif_col, "sum")

    fam = out.groupby(["family", "param"], as_index=False).agg(**aggs)

    if normalize_within_family:
        fam[value_col] = fam.groupby("family")[value_col].transform(
            lambda x: x / (float(x.sum()) + 1e-12)
        )

    fam["rank"] = fam.groupby("family")[value_col].rank(
        ascending=False, method="min"
    ).astype(int)

    fam = fam.rename(columns={"family": "metric"})
    fam = fam.sort_values(["metric", "rank", "param"], ascending=[True, True, True]).reset_index(drop=True)
    return fam


# ------------------------- univariate linear models ------------------------- #

def univar_lm(
        params: List[str],
        df_stats_dloops: pd.DataFrame,
        output_path: str,
        metric2fam: Optional[Dict[str, str]] = None,
        correction: str = "fdr_bh",
        alpha: float = 0.05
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

    metrics = [col for col in df.columns if col not in params]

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
                models.append((
                    "linear",
                    model_lin.rsquared_adj,
                    model_lin.pvalues[1],
                    model_lin.params[1],
                    model_lin.aic,
                    model_lin.bic
                ))

                # --- LOG: y = a*log(x) + b
                if np.all(x > 0):
                    X_log = add_constant(np.log10(x))
                    model_log = sm.OLS(y, X_log).fit()
                    models.append((
                        "log",
                        model_log.rsquared_adj,
                        model_log.pvalues[1],
                        model_log.params[1],
                        model_log.aic,
                        model_log.bic
                    ))

                # --- LOG-LOG: log(y) = a*log(x) + b ⇨ y = x^a * 10^b
                if np.all(x > 0) and np.all(y > 0):
                    X_ll = add_constant(np.log10(x))
                    model_ll = sm.OLS(np.log10(y), X_ll).fit()
                    y_pred = 10 ** model_ll.predict(X_ll)
                    r2_ll = r2_score(y, y_pred)
                    models.append((
                        "log-log",
                        r2_ll,
                        model_ll.pvalues[1],
                        model_ll.params[1],
                        model_ll.aic,
                        model_ll.bic
                    ))

                # --- EXPONENTIAL: log(y) = a*x + b ⇨ y = 10^(a*x + b)
                if np.all(y > 0):
                    log_y = np.log10(y)
                    X_exp = add_constant(x)
                    model_exp = sm.OLS(log_y, X_exp).fit()
                    y_pred = 10 ** model_exp.predict(X_exp)
                    r2_exp = r2_score(y, y_pred)
                    models.append((
                        "exp",
                        r2_exp,
                        model_exp.pvalues[1],
                        model_exp.params[1],
                        model_exp.aic,
                        model_exp.bic
                    ))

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
                "r2_adj": round(r2, 6) if r2 > 0. else 0.0,
                "aic": round(aic, 6),
                "bic": round(bic, 6),
                "p_value": round(pval, 10),
                "p_value_adj": round(p_adj, 10),
                "significant": True if p_adj < alpha else False
            })
    df_out = pd.DataFrame.from_records(results)
    df_out.sort_values(["r2_adj", "aic", "bic", "p_value_adj"], ascending=[False, True, True, True], inplace=True)
    df_out.to_csv(output_path, sep="\t", index=False)

    if metric2fam is not None:
        # Map metrics to families and aggregate
        fam = _aggregate_regression_to_family(
            df=df_out,
            metric2fam=metric2fam,
            value_col="r2_adj",
            signif_col="significant",
        )
        fam_path = str(output_path).replace(".tsv", "_by_family.tsv")
        fam.to_csv(fam_path, sep="\t", index=False)


# ------------------------- GAM models ------------------------- #

def gam_model(
    params,
    df_stats,
    output_path,
    metric2fam: Optional[Dict[str, str]] = None,
    n_splines: int = 25,
    spline_degree: int = 3,
    min_samples: int = 200,
    share_method: str = "var",          # "var" or "delta_r2"
    fit_mode: str = "fit",              # "fit" or "gridsearch"
    lam_grid=None,                      # e.g. np.logspace(-3, 3, 15)
    alpha: float = 0.05,
    clip_share_var: bool = False,       # keep False if you want to see >1 when collinear
    debug_terms: bool = False,
    fdr_mode: str = "per_metric",       # "per_metric" or "global" or "none"
    fdr_method: str = "bh",             # currently only BH implemented
):
    """
    Fit one GAM per response (metric) and export a tidy table with per-parameter contributions.

    Adds FDR correction (Benjamini–Hochberg) on GAM p-values:
      - per_metric (recommended): adjust p-values across params within each metric
      - global: adjust across all rows (all metrics × params)
      - none: do not compute FDR columns
    """

    def _is_intercept_term(term) -> bool:
        name = term.__class__.__name__.lower()
        if "intercept" in name:
            return True
        if getattr(term, "isintercept", False):
            return True
        return False

    def _fit_gam(terms, X, y):
        gam = LinearGAM(terms)
        if fit_mode.lower() == "gridsearch":
            grid = lam_grid if lam_grid is not None else np.logspace(-3, 3, 15)
            gam = gam.gridsearch(X, y, lam=grid, progress=False)
        else:
            gam = gam.fit(X, y)
        return gam

    def _fdr_bh(pvals: np.ndarray) -> np.ndarray:
        """
        Benjamini–Hochberg adjusted p-values (q-values).
        Input may contain NaNs; NaNs are preserved.
        """
        p = np.asarray(pvals, dtype=float)
        out = np.full_like(p, np.nan, dtype=float)

        mask = np.isfinite(p)
        if mask.sum() == 0:
            return out

        pv = p[mask]
        m = pv.size

        order = np.argsort(pv)
        pv_sorted = pv[order]

        # BH: q(i) = p(i) * m / i, then enforce monotonicity from the end
        ranks = np.arange(1, m + 1, dtype=float)
        q_sorted = pv_sorted * (m / ranks)

        # monotone non-increasing when going backwards => cummin from the end
        q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
        q_sorted = np.clip(q_sorted, 0.0, 1.0)

        # put back in original order for the finite subset
        q = np.empty_like(pv_sorted)
        q[order] = q_sorted

        out[mask] = q
        return out

    # ------------------------- main ------------------------- #

    df = df_stats.copy()
    metrics = [c for c in df.columns if c not in params]

    if lam_grid is None:
        lam_grid = np.logspace(-3, 3, 15)

    results = []

    p = len(params)
    if p == 0:
        raise ValueError("[GAM] params is empty.")

    terms_full = reduce(
        add,
        [s(i, n_splines=n_splines, spline_order=spline_degree) for i in range(p)]
    )

    for metric in metrics:
        dfx = df[[metric] + params].replace([np.inf, -np.inf], np.nan).dropna()
        if len(dfx) < min_samples:
            continue

        X = dfx[params].values
        y = dfx[metric].values

        gam = _fit_gam(terms_full, X, y)

        non_intercept_term_ids = [i for i, t in enumerate(gam.terms) if not _is_intercept_term(t)]

        if debug_terms:
            print(f"[GAM] Metric={metric} | terms:")
            for i, t in enumerate(gam.terms):
                print(f"  - idx={i:2d}  {t.__class__.__name__:<20s}  n_coefs={getattr(t,'n_coefs',None)}")
            print(f"[GAM] non-intercept term ids = {non_intercept_term_ids}")

        if len(non_intercept_term_ids) != p:
            raise RuntimeError(
                f"[GAM] Term mismatch for metric={metric}: "
                f"{len(non_intercept_term_ids)} non-intercept terms but {p} params. "
                f"Cannot safely map terms to params."
            )

        y_hat = gam.predict(X)
        r2 = float(r2_score(y, y_hat))

        stats = gam.statistics_
        aic = float(stats.get("AIC", np.nan))
        aicc = float(stats.get("AICc", np.nan))

        n = len(y)
        k = float(stats.get("edof", np.nan))
        try:
            ll = float(np.sum(gam.loglikelihood(X, y)))
        except Exception:
            ll = np.nan
        bic = (np.log(n) * k - 2.0 * ll) if np.isfinite(k) and np.isfinite(ll) else np.nan

        var_yhat = float(np.var(y_hat, ddof=1))
        if not np.isfinite(var_yhat) or var_yhat <= 0:
            continue

        coef_boundaries = np.cumsum([0] + [t.n_coefs for t in gam.terms])
        p_values = stats.get("p_values", None)
        edof_per_coef = stats.get("edof_per_coef", None)

        for j, param in enumerate(params):
            term_idx = non_intercept_term_ids[j]

            if p_values is None or len(p_values) <= term_idx:
                pval = np.nan
            else:
                pval = float(p_values[term_idx])

            idx0, idx1 = coef_boundaries[term_idx], coef_boundaries[term_idx + 1]
            if edof_per_coef is None or len(edof_per_coef) < idx1:
                edof_j = np.nan
            else:
                edof_j = float(np.sum(edof_per_coef[idx0:idx1]))

            pd_j = gam.partial_dependence(term_idx, X=X)
            share_var = float(np.var(pd_j, ddof=1) / var_yhat)

            if clip_share_var:
                share_var = max(min(share_var, 1.0), 0.0)

            if str(share_method).lower() in ("deltar2", "delta_r2", "dr2"):
                X_minus = np.delete(X, j, axis=1)
                terms_minus = reduce(
                    add,
                    [s(i, n_splines=n_splines, spline_order=spline_degree) for i in range(p - 1)]
                )
                gam_minus = _fit_gam(terms_minus, X_minus, y)
                r2_minus = float(gam_minus.score(X_minus, y))
                share_delta_r2 = max(r2 - r2_minus, 0.0)
            else:
                share_delta_r2 = np.nan

            results.append({
                "metric": metric,
                "param": param,

                "r2_tot": round(r2, 6),

                "share_var": round(share_var, 6),
                "share_delta_r2": round(share_delta_r2, 6) if np.isfinite(share_delta_r2) else np.nan,

                "p_value": round(pval, 12) if np.isfinite(pval) else np.nan,
                "signif": bool(np.isfinite(pval) and (pval < alpha)),

                "edof": round(edof_j, 4) if np.isfinite(edof_j) else np.nan,
                "n_spl": int(n_splines),
                "degree": int(spline_degree),

                "AIC": round(aic, 6) if np.isfinite(aic) else np.nan,
                "AICc": round(aicc, 6) if np.isfinite(aicc) else np.nan,
                "BIC": round(bic, 6) if np.isfinite(bic) else np.nan,

                "term_idx": int(term_idx),
            })

    if not results:
        print("[GAM] No valid data for GAM regression. Skipping.")
        return

    out = pd.DataFrame(results)

    # ------------------------- FDR ------------------------- #
    fdr_mode_l = str(fdr_mode).lower()
    if fdr_mode_l != "none":
        if str(fdr_method).lower() != "bh":
            raise ValueError(f"[GAM] Unsupported fdr_method={fdr_method}. Only 'bh' is implemented.")

        if fdr_mode_l == "per_metric":
            out["p_value_fdr"] = np.nan
            for m, idx in out.groupby("metric", sort=False).groups.items():
                out.loc[idx, "p_value_fdr"] = _fdr_bh(out.loc[idx, "p_value"].values)
        elif fdr_mode_l == "global":
            out["p_value_fdr"] = _fdr_bh(out["p_value"].values)
        else:
            raise ValueError(f"[GAM] Unsupported fdr_mode={fdr_mode}. Use 'per_metric', 'global', or 'none'.")

        out["signif_fdr"] = out["p_value_fdr"].apply(lambda v: bool(np.isfinite(v) and (v < alpha)))
    else:
        out["p_value_fdr"] = np.nan
        out["signif_fdr"] = False

    # Sort + save
    out = out.sort_values(["metric", "share_var", "share_delta_r2"], ascending=[True, False, False])
    out.to_csv(output_path, sep="\t", index=False)

    if metric2fam is not None:
        # Choose which GAM contribution you want to aggregate
        value_col = "share_var" if "share_var" in out.columns else "share_delta_r2"

        fam = _aggregate_regression_to_family(
            df=out,
            metric2fam=metric2fam,
            value_col=value_col,
            signif_col="signif_fdr" if "signif_fdr" in out.columns else "signif",
        )

        fam_path = str(output_path).replace(".tsv", "_by_family.tsv")
        # unify the column name for downstream if you want
        if value_col != "share_var":
            fam = fam.rename(columns={value_col: "share_var"})
        fam.to_csv(fam_path, sep="\t", index=False)

    print(f"[GAM] Results saved to {output_path}")