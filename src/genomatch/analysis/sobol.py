import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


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
    using the Wasserstein (Earth Mover's) score—a way of quantifying how "different"
    two distributions are.

    The delta index is the average of these scores, normalized so that:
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
            scores = []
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
                scores.append(dist)
            delta = np.mean(scores) if scores else np.nan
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


def sensitivity_indices(
        df,
        param_cols,
        output_path,
        metric_cols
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
    print(f"[Sensitivity] Processed and saved to {output_path}")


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
                st = max(0, 1 - (np.nanvar(means_by_others.values) / (var_y + 1e-12)))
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