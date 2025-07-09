import numpy as np
import pandas as pd


def main(
        df: pd.DataFrame,
        param_cols: list,
        metric_cols: list,
        output_path: str,
):
    """
    Compute first-order and total-order Sobol sensitivity indices for simulation parameters.

    Mathematical Background
    ----------------------
    Let Y be an output metric and p1,...,pn the parameters varied.
    - Sobol first-order index (S1) for parameter pi:
        S1_i = Var(E[Y | pi]) / Var(Y)
      This is the proportion of output variance explained by varying pi alone (main effect).
    - Sobol total-order index (ST) for parameter pi:
        ST_i = 1 - Var(E[Y | all parameters except pi]) / Var(Y)
      This is the proportion of output variance explained by pi, including all its interactions with other parameters.

    This method is robust for simulation designs with no replication (one run per parameter combination),
    and does not require the model to be linear or additive.

    Parameters
    ----------
    df : pd.DataFrame
        Simulation results with parameter columns and metric columns.
    param_cols : list of str
        Names of parameter columns (categorical or discretized).
    metric_cols : list of str
        Names of output metric columns (should be numeric).
    output_path: str
        Path to save the resulting DataFrame with sensitivity metrics.

    Returns
    -------
    pd.DataFrame
        One row per metric × parameter.
        Columns:
          - metric: Output metric analyzed
          - param: Parameter name
          - sobol_first_order_index: Sobol S1
          - sobol_total_order_index: Sobol ST
          - n_levels: Number of unique levels for the parameter
          - n_obs: Total number of non-missing samples for the metric
    """
    records = []

    for metric in metric_cols:
        dfx = df.dropna(subset=[metric] + param_cols)
        y = dfx[metric].values
        var_y = np.nanvar(y)
        n_obs = dfx.shape[0]

        for param in param_cols:
            n_levels = dfx[param].nunique()
            # Sobol first-order index (main effect)
            means_by_p = dfx.groupby(param)[metric].mean()
            s1 = np.nanvar(means_by_p.values) / (var_y + 1e-12)

            # Sobol total-order index (main + all interactions)
            others = [p for p in param_cols if p != param]
            if others:
                means_by_others = dfx.groupby(others)[metric].mean()
                st = 1 - (np.nanvar(means_by_others.values) / (var_y + 1e-12))
            else:
                st = np.nan

            records.append(dict(
                metric=metric,
                param=param,
                sobol_first_order_index=s1,
                sobol_total_order_index=st,
                n_levels=n_levels,
                n_obs=n_obs,
            ))

    res_df = pd.DataFrame.from_records(records)
    cols = [
        'metric', 'param',
        'sobol_first_order_index', 'sobol_total_order_index',
        'n_levels', 'n_obs'
    ]
    res_df = res_df[cols]
    res_df.to_csv(output_path, sep='\t', index=False)
    print(f"[DONE] Sobol sensitivity indices saved to {output_path}")

