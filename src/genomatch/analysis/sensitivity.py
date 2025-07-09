import os
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols

def compute_param_sensitivity(
    df: pd.DataFrame,
    param_cols: list,
    metric_cols: list,
    max_interaction_order: int = 2,
) -> pd.DataFrame:
    """
    Compute sensitivity metrics for simulation parameters using classic multifactorial ANOVA,
    as well as Sobol first-order and total-order indices.

    Mathematical Background
    ----------------------
    Let Y be an output metric and p1,...,pn the parameters varied.
    - **ANOVA** decomposes Var(Y) into:
        - Main effects: Var(E[Y|pi]) for each parameter pi (the effect of pi alone)
        - Interactions: Var(E[Y|pi,pj]) - Var(E[Y|pi]) - Var(E[Y|pj]) (additional effect due to combinations)
        - Residual: Unexplained variance
      See: [Fisher 1925], [Montgomery, "Design and Analysis of Experiments"]

    - **Sobol indices** estimate:
        - First-order (S1): S1_i = Var(E[Y|pi]) / Var(Y)
            (proportion of output variance explained by varying pi alone)
        - Total-order (ST): ST_i = 1 - Var(E[Y|all except pi]) / Var(Y)
            (proportion of variance explained by pi, including all its interactions)
      See: [Sobol 1993], [Saltelli 2002], [SALib docs]

    On a full factorial design, ANOVA main effect ≈ Sobol 1st order, and
    Sobol total order = main effect + all interactions involving the parameter.

    Parameters
    ----------
    df : pd.DataFrame
        Simulation results with parameter columns and metric columns.
    param_cols : list of str
        Names of parameter columns (categorical or discretized).
    metric_cols : list of str
        Names of output metric columns (should be numeric).
    max_interaction_order : int
        Maximum interaction order (2 = pairwise, 3 = three-way, etc.)

    Returns
    -------
    pd.DataFrame
        One row per metric × ANOVA effect (main/interactions).
        Columns:
          - metric: Output metric analyzed
          - effect: String label for the ANOVA effect (e.g., C(kon):C(koff))
          - effect_type: 'main', 'interaction_2', etc.
          - params: Comma-separated parameters for this effect
          - sum_sq: Sum of squares for the effect (numerator of variance explained)
          - sum_sq_total: Total sum of squares
          - variance_explained: sum_sq / sum_sq_total
          - F_value: F statistic for the effect
          - p_value: p-value for the effect
          - sobol_first: Sobol first-order index (main effects only)
          - sobol_total: Sobol total-order index (main effects only)
          - n_samples: Number of non-missing samples used
    """
    records = []

    # Helper: build ANOVA formula with all desired interactions
    def build_formula(metric, params, order):
        """
        Build a formula string for statsmodels OLS including all interactions up to `order`.
        Example: 'z_score ~ C(kon) + C(koff) + C(kon):C(koff)'
        """
        main = [f'C({p})' for p in params]
        terms = main.copy()
        if order > 1:
            for k in range(2, order + 1):
                for combi in combinations(params, k):
                    term = ':'.join([f'C({p})' for p in combi])
                    terms.append(term)
        formula = f"{metric} ~ " + " + ".join(terms)
        return formula

    def pval_to_signif(pval, threshold=0.05):
        # Handle string like "<2e-16"
        try:
            p = float(pval)
        except Exception:
            return "ns"
        if p < 1e-5:
            return "****"
        elif p < 1e-3:
            return "***"
        elif p < 0.01:
            return "**"
        elif p < threshold:
            return "*"
        else:
            return "ns"

    for metric in metric_cols:
        # Drop rows with missing data for this metric/parameters
        dfx = df.dropna(subset=[metric] + param_cols)
        # Fit ANOVA model with interactions up to desired order
        formula = build_formula(metric, param_cols, max_interaction_order)
        model = ols(formula, data=dfx).fit()
        anova = sm.stats.anova_lm(model, typ=2)  # Type II = partial SS

        sum_sq_total = anova['sum_sq'].sum()

        # Record each ANOVA effect
        for effect, row in anova.iterrows():
            if effect == "Residual":
                continue
            # Parse effect name to get parameters
            params = effect.replace("C(", "").replace(")", "").split(":")
            params = [p for p in params if p]
            effect_type = "main" if len(params) == 1 else f"interaction_{len(params)}"
            # Format p-value
            raw_pval = row['PR(>F)']
            if raw_pval < 2e-16:
                pval_str = "<2e-16"
            else:
                pval_str = f"{raw_pval:.4e}"

            if params:
                # Nombre de groupes uniques (déjà calculé)
                effect_grouped = dfx.dropna(subset=params + [metric]).groupby(params)
                n_levels = effect_grouped.ngroups
            else:
                n_levels = dfx.shape[0]

            record = dict(
                metric=metric,
                effect=effect,
                effect_type=effect_type,
                params=",".join(params),
                sum_sq=row['sum_sq'],
                sum_sq_total=sum_sq_total,
                variance_explained=row['sum_sq'] / (sum_sq_total + 1e-12),
                F_value=row['F'],
                p_value=pval_str,
                signif=pval_to_signif(raw_pval),
                sobol_first=np.nan,
                sobol_total=np.nan,
                n_levels=n_levels,
            )
            records.append(record)

        # Compute Sobol indices for each main effect (parameter)
        y = dfx[metric].values
        var_y = np.nanvar(y)
        for param in param_cols:
            # First-order Sobol (S1): Var(mean(Y|p)) / Var(Y)
            means_by_p = dfx.groupby(param)[metric].mean()
            s1 = np.nanvar(means_by_p.values) / (var_y + 1e-12)

            # Total-order Sobol (ST): 1 - Var(mean(Y|all except p)) / Var(Y)
            others = [p for p in param_cols if p != param]
            if others:
                means_by_others = dfx.groupby(others)[metric].mean()
                st = 1 - (np.nanvar(means_by_others.values) / (var_y + 1e-12))
            else:
                st = np.nan

            # Assign Sobol indices to main effect row for this parameter
            for rec in records:
                if (rec['metric'] == metric and
                    rec['effect_type'] == "main" and
                    rec['params'] == param):
                    rec['sobol_first'] = s1
                    rec['sobol_total'] = st

    # Make a DataFrame and reorder/rename columns for clarity
    res_df = pd.DataFrame.from_records(records)
    # Rename columns for explicitness and user-friendliness
    res_df = res_df.rename(columns={
        'sum_sq': 'effect_sum_sq',
        'sum_sq_total': 'total_sum_sq',
        'variance_explained': 'variance_explained_fraction',
        'F_value': 'F_statistic',
        'p_value': 'p_value',
        'sobol_first': 'sobol_first_order_index',
        'sobol_total': 'sobol_total_order_index'
    })
    # Column order for clarity
    cols = [
        'metric',
        'effect',
        'effect_type',
        'params',
        'effect_sum_sq',
        'total_sum_sq',
        'variance_explained_fraction',
        'F_statistic',
        'p_value',
        'signif',
        'sobol_first_order_index',
        'sobol_total_order_index',
        'n_levels'
    ]
    res_df = res_df[cols]
    return res_df

if __name__ == '__main__':
    # for calibration
    # root_dir = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-07-04-02-09-10/dlc_calibration"
    # df_calib_path = os.path.join(root_dir, "dlc_calibration_lys2_z_scores.tsv")
    # df_calib = pd.read_csv(df_calib_path, sep="\t", index_col=0)
    #
    # params = ["kjump", "kon", "koff1", "kre", "koff2"]
    # metrics = [c for c in df_calib.columns if c.startswith("z_")]
    #
    # df_sensitivity = compute_param_sensitivity(
    #     df_calib,
    #     param_cols=params,
    #     metric_cols=metrics,
    #     max_interaction_order=2
    # )
    # out_path = os.path.join(root_dir, "dlc_calibration_params_variance.tsv")
    # df_sensitivity.to_csv(out_path, sep='\t', index=False)
    # print(f"Sensitivity table saved to {out_path}")


    # for stats analysis
    root_dir = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-07-04-02-09-10/stats_analysis"
    df_dloops_path = os.path.join(root_dir, "dloop_specs.tsv")
    df_dloops = pd.read_csv(df_dloops_path, sep="\t", index_col=0)

    params = ["kjump", "kon", "koff1", "kre", "koff2"]
    metrics = [c for c in df_dloops.columns if c not in params]

    df_sensitivity = compute_param_sensitivity(
        df_dloops,
        param_cols=params,
        metric_cols=metrics,
        max_interaction_order=2
    )
    out_path = os.path.join(root_dir, "dloops_specs_params_variance.tsv")
    df_sensitivity.to_csv(out_path, sep='\t', index=False)
    print(f"Sensitivity table saved to {out_path}")


