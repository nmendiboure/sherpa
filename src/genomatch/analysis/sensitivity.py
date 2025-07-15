from os.path import join, exists

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import wasserstein_distance
from statsmodels.formula.api import ols

import genomatch.utils as utils


def anova(
        batch_dir: str,
        avail_uids: list,
        df_params: pd.DataFrame,
        output_dir: str,
        yaml_data: dict,
        force: bool = False,
):
    """
    Compute multifactor ANOVA on each simulation statistic using individual trajectories (cells).
    Output: One summary .tsv per statistic with F, p-value, variance explained for each parameter.
    """
    # Metadata
    filament_name = yaml_data["filament"]["name"]
    changing_params = utils.get_variable_params_from_dict(yaml_data["parameters"])
    changing_params_keys = list(changing_params.keys())
    df_output_name = "ANOVA_summary.tsv"

    if exists(join(output_dir, df_output_name)) and not force:
        print(f"ANOVA results already exist at {join(output_dir, df_output_name)}. Use --force to overwrite.")
        return

    # 1. Assemble all data in a "long" format dataframe
    all_rows = []
    for simu in avail_uids:
        # Extract param values for this simulation
        s_params = {k: float(df_params[df_params['uid'] == simu][k].iloc[0]) for k in changing_params}
        stats_file = join(batch_dir, str(simu), "records", f'{filament_name}_stats.tsv')
        df_stats = pd.read_csv(stats_file, sep='\t', index_col=0, header=0)
        df_stats.replace([np.inf, -np.inf, float('inf'), 'inf'], np.nan, inplace=True)

        df_dloops = df_stats.loc[[c for c in df_stats.index if "dloop" in c]]
        n_cells = df_dloops.shape[1]
        # Each row = one cell
        for col in df_dloops.columns:
            row = {p: v for p, v in s_params.items()}
            row.update(df_dloops[col].to_dict())
            row['uid'] = simu
            row['cell_id'] = col
            all_rows.append(row)

    df_long = pd.DataFrame(all_rows)
    df_long = df_long.apply(pd.to_numeric, errors="coerce")

    # 2. For each statistic, do multifactorial ANOVA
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
                'stat': stat,
                'param': param,
                'effect_sum_sq': round(effect_sum_sq, 8),
                'total_sum_sq': round(total_sum_sq, 8),
                'variance_explained': round(variance_explained, 8),
                'F_statistic': round(F_value, 8),
                'p_value': round(p_value, 8),
            })
    df_out = pd.DataFrame.from_records(records)
    df_out.to_csv(join(output_dir, df_output_name), sep='\t', index=False)
    print(f"[DONE] ANOVA summary saved to {join(output_dir, df_output_name)}")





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
                st = 1 - (np.nanvar(means_by_others.values) / (var_y + 1e-12))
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
    using the Wasserstein (Earth Mover's) distance—a way of quantifying how "different"
    two distributions are.

    The delta index is the average of these distances, normalized so that:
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
            distances = []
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
                distances.append(dist)
            delta = np.mean(distances) if distances else np.nan
            records.append({
                'metric': metric,
                'param': param,
                'delta_borgonovo': delta,
                'n_levels': grouped.ngroups,
                'n_obs': dfx.shape[0],
            })
    return pd.DataFrame.from_records(records)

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

def main(
        df,
        param_cols,
        metric_cols,
        output_path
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
    print(f"[DONE] All sensitivity indices saved to {output_path}")
