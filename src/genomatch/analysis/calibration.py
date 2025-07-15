from __future__ import annotations

import math
import os
from typing import Dict, Any, Optional
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.ticker import ScalarFormatter
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.signal import convolve

import genomatch.utils as utils


def compute_nmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mse = np.mean((y_true - y_pred)**2)
    var = np.var(y_true)
    return mse / var if var > 0 else np.inf



def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - y_true.mean())**2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


def compute_z_value_dlc(
        fitted: np.ndarray,
        feature: Dict[str, Any],
        df_calib: pd.DataFrame,
        simu_id: int,
        decimals: int = 6,
        plot_path: str = None,
        n_hours: int = 8,
) -> Dict[str, float]:
    """
    """
    n = fitted.size
    denom = n - 1

    z_res = {}

    # 1) Calibration z-score (vectorisé)
    t_arr = df_calib["time_frac"].to_numpy()
    m_arr = df_calib["mean"].to_numpy()
    s_arr = np.maximum(df_calib["sd"].to_numpy(), 1e-3)

    # indices des points calibrés dans la courbe ajustée
    idxs = (t_arr * denom).astype(int)

    # z = ((fitted[idx] – mean) / sd), NaN if sd ≤ 0
    z_vals = np.where(s_arr > 0, np.abs(((fitted[idxs] - m_arr) / s_arr)), np.nan)

    hours = df_calib["time_hour"].to_numpy().astype(int)
    for hr, z in zip(hours, z_vals):
        z_res[f"z_calib_{hr}_{n_hours}"] = z

    # sum of z
    z_res["z_calib_sum"] = float(np.nansum(z_vals))
    # var of z
    z_res["z_calib_var"] = float(np.nanvar(z_vals))

    # 2) Determine peak or inflection
    simu_peak_idx: Optional[int] = None
    simu_peak_val: Optional[float] = None
    if feature.get('maxima'):
        simu_peak_idx, simu_peak_val = feature['maxima'][0]
    elif feature.get('inflections'):
        # take first inflection, round to nearest index
        simu_peak_idx, simu_peak_val = feature['inflections'][0]

    # 3) Timing and level z-scores for the 50% point
    if simu_peak_idx is not None:
        # find exact peak value
        exp_peak_id = df_calib['mean'].idxmax()
        exp_peak_frac = df_calib['time_frac'].iloc[exp_peak_id]
        exp_peak_val = df_calib['mean'].iloc[exp_peak_id]
        exp_peak_sd = df_calib['sd'].iloc[exp_peak_id]

        # Level z-score against calibration mean/sd
        level_z = (simu_peak_val - exp_peak_val) / exp_peak_sd

        # Timing z-score: map ±0.15 window to ±2σ => σ = 0.075
        simu_peak_tp_frac = simu_peak_idx / denom
        timing_sd = 0.15
        timing_z = (simu_peak_tp_frac - exp_peak_frac) / timing_sd

        z_res["z_peak_time"] = timing_z * timing_z
        z_res["z_peak_level"] = level_z * level_z

    else:
        z_res["z_peak_time"] = np.nan
        z_res["z_peak_level"] = np.nan

    z_res["z_all"] = z_res["z_calib_sum"] + z_res["z_peak_time"] + z_res["z_peak_level"]

    # Optional plot
    if plot_path:
        x_fitted = np.linspace(0, 1, n)
        fitted_func = interp1d(x_fitted, fitted)
        df_calib_scaled = df_calib.copy()
        df_calib_scaled["time_frac"] = df_calib_scaled["time_frac"] / df_calib_scaled["time_frac"].max()
        fitted_at_exp_times = fitted_func(df_calib_scaled["time_frac"])

        # Create figure with subplots for better organization
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(nrows=1,
                              ncols=2,
                              width_ratios=[14, 1],
                              wspace=0.1)

        # Main plot
        ax_main = fig.add_subplot(gs[0, 0])

        # Plot experimental data with error bars AND connecting lines
        ax_main.errorbar(df_calib_scaled["time_frac"], df_calib_scaled["mean"], yerr=df_calib_scaled["sd"],
                         fmt='o-', capsize=6, label="Experimental Data", zorder=3, lw=3,
                         color='#2E86AB', markersize=8, alpha=0.9, capthick=2)

        # Plot fitted polynomial
        ax_main.plot(x_fitted, fitted, label="Model Fit", color='#A23B72', alpha=0.9, zorder=2, lw=4)

        # Z-score annotations for calibration points - improved positioning
        for i, (x, y_true, y_fit, z) in enumerate(
                zip(df_calib_scaled["time_frac"], df_calib_scaled["mean"], fitted_at_exp_times, z_vals)):
            # Double-headed arrow
            ax_main.annotate(
                "", xy=(x, y_fit), xytext=(x, y_true),
                arrowprops=dict(arrowstyle="<->", color="#E63946", lw=3, alpha=0.8),
            )

            # Z-score text with better positioning
            offset_x = 0.02 if i % 2 == 0 else -0.02
            ha = 'left' if i % 2 == 0 else 'right'
            ax_main.text(x + offset_x, (y_true + y_fit) / 2,
                         f"z={z:.1f}",
                         color="#E63946", fontsize=14, ha=ha, va='center', weight='bold',
                         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#E63946", alpha=0.8))

        # Add peak timing and level visualizations
        if simu_peak_idx is not None:
            # Get peak positions and values
            exp_peak_id = df_calib['mean'].idxmax()
            exp_peak_frac = df_calib['time_frac'].iloc[exp_peak_id]
            exp_peak_val = df_calib['mean'].iloc[exp_peak_id]

            simu_peak_tp_frac = simu_peak_idx / denom

            # Vertical lines for peak timing with better visibility
            ax_main.axvline(x=exp_peak_frac, color='#2E86AB', linestyle='--', alpha=0.7, linewidth=2,
                            label=f'Exp. Peak Time: {exp_peak_frac:.3f}')
            ax_main.axvline(x=simu_peak_tp_frac, color='#A23B72', linestyle='--', alpha=0.7, linewidth=2,
                            label=f'Model Peak Time: {simu_peak_tp_frac:.3f}')

            # Horizontal lines for peak levels
            ax_main.axhline(y=exp_peak_val, color='#2E86AB', linestyle='--', alpha=0.7, linewidth=2,
                            label=f'Exp. Peak Level: {exp_peak_val:.4f}')
            ax_main.axhline(y=simu_peak_val, color='#A23B72', linestyle='--', alpha=0.7, linewidth=2,
                            label=f'Model Peak Level: {simu_peak_val:.4f}')

        # Styling main plot
        ax_main.set_xlabel("Normalized Time", fontsize=18)
        ax_main.set_ylabel("DLC Proportion (Mean ± SD)", fontsize=18)
        ax_main.tick_params(axis='both', labelsize=14)
        ax_main.grid(True, alpha=0.3, linewidth=1.5)
        ax_main.set_facecolor('#F8F9FA')

        # Legend for main plot
        ax_main.legend(loc='upper left', fontsize=12, frameon=True, fancybox=True, shadow=True)

        # Statistics panel (right side)
        ax_stats = fig.add_subplot(gs[0, 1])
        ax_stats.axis('off')

        # Create statistics text
        stats_text = []
        stats_text.append(f"CALIBRATION Z-SCORES")
        stats_text.append("-" * 25)
        for i, z_val in enumerate(z_vals):
            stats_text.append(f"Point {i + 1}: {z_val:.2f}")
        stats_text.append("")
        stats_text.append(f"Calib. Sum: {z_res['z_calib_sum']:.2f}")
        stats_text.append(f"Calib. Var: {z_res['z_calib_var']:.2f}")
        stats_text.append("")

        if simu_peak_idx is not None:
            stats_text.append("PEAK ANALYSIS")
            stats_text.append("-" * 25)
            stats_text.append(f"Time Z-score: {z_res['z_peak_time']:.2f}")
            stats_text.append(f"Level Z-score: {z_res['z_peak_level']:.2f}")
            stats_text.append("")

        stats_text.append("TOTAL Z-SCORE")
        stats_text.append("=" * 25)
        stats_text.append(f"{z_res['z_all']:.1f}")

        # Display statistics
        ax_stats.text(0.05, 0.95, '\n'.join(stats_text),
                      transform=ax_stats.transAxes, fontsize=16,
                      verticalalignment='top', fontfamily='monospace',
                      bbox=dict(boxstyle="round,pad=0.5", facecolor="#E8F4FD",
                                edgecolor="#2E86AB", alpha=0.9))

        # Main title with simulation ID
        fig.suptitle(f"Z-Score Calibration Analysis - Model {simu_id}", fontsize=24, weight='bold', y=0.95)

        plt.savefig(plot_path, bbox_inches='tight', dpi=300, facecolor='white')
        plt.close()

    return {k: round(v, decimals) for k, v in z_res.items()}


def compute_z_value_dle(
        fitted: np.ndarray,
        df_calib: pd.DataFrame,
        simu_id: int,
        decimals: int = 6,
        plot_path: str = None,
        n_hours: int = 8,
) -> Dict[str, float]:
    """
    """
    n = fitted.size
    denom = n - 1

    z_res = {}

    # 1) Calibration z-score (vectorisé)
    t_arr = df_calib["time_frac"].to_numpy()
    m_arr = df_calib["mean"].to_numpy()
    s_arr = np.maximum(df_calib["sd"].to_numpy(), 1e-3)

    # indices des points calibrés dans la courbe ajustée
    idxs = (t_arr * denom).astype(int)

    # z = ((fitted[idx] – mean) / sd), NaN if sd ≤ 0
    z_vals = np.where(s_arr > 0, np.abs(((fitted[idxs] - m_arr) / s_arr)), np.nan)

    hours = df_calib["time_hour"].to_numpy().astype(int)
    for hr, z in zip(hours, z_vals):
        z_res[f"z_calib_{hr}_{n_hours}"] = z

    # sum of z
    z_res["z_calib_sum"] = float(np.nansum(z_vals))
    # var of z
    z_res["z_calib_var"] = float(np.nanvar(z_vals))

    # Optional plot
    if plot_path:
        x_fitted = np.linspace(0, 1, n)
        fitted_func = interp1d(x_fitted, fitted)
        df_calib_scaled = df_calib.copy()
        df_calib_scaled["time_frac"] = df_calib_scaled["time_frac"] / df_calib_scaled["time_frac"].max()
        fitted_at_exp_times = fitted_func(df_calib_scaled["time_frac"])

        # Create figure with subplots for better organization
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(nrows=1,
                              ncols=2,
                              width_ratios=[14, 1],
                              wspace=0.1)

        # Main plot
        ax_main = fig.add_subplot(gs[0, 0])

        # Plot experimental data with error bars AND connecting lines
        ax_main.errorbar(df_calib_scaled["time_frac"], df_calib_scaled["mean"], yerr=df_calib_scaled["sd"],
                         fmt='o-', capsize=6, label="Experimental Data", zorder=3, lw=3,
                         color='#2E86AB', markersize=8, alpha=0.9, capthick=2)

        # Plot fitted polynomial
        ax_main.plot(x_fitted, fitted, label="Model Fit", color='#A23B72', alpha=0.9, zorder=2, lw=4)

        # Z-score annotations for calibration points - improved positioning
        for i, (x, y_true, y_fit, z) in enumerate(
                zip(df_calib_scaled["time_frac"], df_calib_scaled["mean"], fitted_at_exp_times, z_vals)):
            # Double-headed arrow
            ax_main.annotate(
                "", xy=(x, y_fit), xytext=(x, y_true),
                arrowprops=dict(arrowstyle="<->", color="#E63946", lw=3, alpha=0.8),
            )

            # Z-score text with better positioning
            offset_x = 0.02 if i % 2 == 0 else -0.02
            ha = 'left' if i % 2 == 0 else 'right'
            ax_main.text(x + offset_x, (y_true + y_fit) / 2,
                         f"z={z:.1f}",
                         color="#E63946", fontsize=14, ha=ha, va='center', weight='bold',
                         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#E63946", alpha=0.8))


        # Styling main plot
        ax_main.set_xlabel("Normalized Time", fontsize=18)
        ax_main.set_ylabel("DLE ecdf (Mean ± SD)", fontsize=18)
        ax_main.tick_params(axis='both', labelsize=14)
        ax_main.grid(True, alpha=0.3, linewidth=1.5)
        ax_main.set_facecolor('#F8F9FA')

        # Legend for main plot
        ax_main.legend(loc='upper left', fontsize=12, frameon=True, fancybox=True, shadow=True)

        # Statistics panel (right side)
        ax_stats = fig.add_subplot(gs[0, 1])
        ax_stats.axis('off')

        # Create statistics text
        stats_text = []
        stats_text.append(f"CALIBRATION Z-SCORES")
        stats_text.append("-" * 25)
        for i, z_val in enumerate(z_vals):
            stats_text.append(f"Point {i + 1}: {z_val:.2f}")
        stats_text.append("")
        stats_text.append(f"Calib. Sum: {z_res['z_calib_sum']:.2f}")
        stats_text.append(f"Calib. Var: {z_res['z_calib_var']:.2f}")
        stats_text.append("")

        # Display statistics
        ax_stats.text(0.05, 0.95, '\n'.join(stats_text),
                      transform=ax_stats.transAxes, fontsize=16,
                      verticalalignment='top', fontfamily='monospace',
                      bbox=dict(boxstyle="round,pad=0.5", facecolor="#E8F4FD",
                                edgecolor="#2E86AB", alpha=0.9))

        # Main title with simulation ID
        fig.suptitle(f"Z-Score Calibration Analysis - Model {simu_id}", fontsize=24, weight='bold', y=0.95)

        plt.savefig(plot_path, bbox_inches='tight', dpi=300, facecolor='white')
        plt.close()

    return {k: round(v, decimals) for k, v in z_res.items()}

def find_best_fit(
    mat: np.ndarray,
    kernel_size: int = None,
    R2_MIN: float = 0.7,
    NMSE_MAX: float = 0.3,
    decimals: int = 10,
    plot_path: str = None
) -> Dict[str, Any]:
    """
    Fit candidate models to a 1D trace, reject those that either
    explain too little variance (low R²) or hug the baseline (high NMSE),
    and pick the one with lowest MSE among the valid fits.

    Metrics
    -------
    Mean Squared Error (MSE):
        MSE = (1/N) * Σᵢ (yᵢ – ŷᵢ)²
        – Measures the average squared difference between the true signal y and the model prediction ŷ.
        – MSE → 0 means the fit is almost perfect; larger MSE indicates larger residual errors.

    Coefficient of Determination (R²):
        R² = 1 – [Σᵢ (yᵢ – ŷᵢ)²] / [Σᵢ (yᵢ – μ)²]
        where μ is the mean of y.
        – Indicates fraction of variance in y explained by the model.
        – R² → 1 means the model captures nearly all variability; R² → 0 means it explains none;
          R² < 0 means it's worse than a constant predictor at μ.

    Normalized MSE (NMSE):
        NMSE = MSE / Var(y)
             = [ (1/N) Σᵢ (yᵢ–ŷᵢ)² ] / [ (1/N) Σᵢ (yᵢ–μ)² ]
        – Scales the MSE by the total variance of y, yielding a dimensionless error.
        – NMSE → 0 means errors are negligible compared to overall variance;
          NMSE ≈ 1 means the fit is as bad as predicting the mean;
          NMSE > 1 means even worse than the mean predictor.

    Interpretation of values
    ------------------------
    - **MSE**
      - Close to **0**: excellent fit.
      - Large: poor fit, large residuals.

    - **R²**
      - **1**: perfect explanation of variance.
      - **0**: model explains no variance beyond the mean.
      - Negative: fit is worse than using the mean.

    - **NMSE**
      - Close to **0**: model error negligible vs. signal variance.
      - Around **1**: model no better than predicting the mean.
      - Greater than **1**: model worse than mean predictor.
    """

    n = mat.size
    k = kernel_size or max(1, n // 100)

    # 1) Smooth & spikeiness check
    kernel = np.ones(k) / k
    sm = convolve(mat, kernel, mode='same')
    mean_sm = sm.mean() + 1e-12

    models = {
        **{f'poly_{d}th': (poly_func_generator(d), [sm.mean()] + [0.0]*d)
           for d in (2,3,4)}
    }

    # 3) Fit & collect metrics
    x = np.arange(n)
    best: Dict[str, Any] = {
        'fit_func': np.nan,
        'fit_params': np.nan,
        'fit_mse': np.inf,
        'fit_r2': -np.inf,
        'fit_nmse': np.inf,
        'fit_kernel_size': k
    }

    records = []
    for name, (fn, p0) in models.items():
        try:
            popt, _ = curve_fit(fn, x, sm, p0=p0, maxfev=10000)
            fit = fn(x, *popt)
            mse  = round(np.mean((sm - fit)**2), decimals)
            r2   = round(compute_r2(sm, fit), decimals)
            nmse = round(compute_nmse(sm, fit), decimals)

            records.append({
                'fit_func': name,
                'fit_params': popt,
                'fit_mse': mse,
                'fit_r2': r2,
                'fit_nmse': nmse
            })

            # candidate passes variance checks?
            if r2 >= R2_MIN and nmse <= NMSE_MAX and mse < best['fit_mse']:
                best.update({
                    'fit_func': name,
                    'fit_params': popt,
                    'fit_mse': mse,
                    'fit_r2': r2,
                    'fit_nmse': nmse
                })

        except Exception:
            continue

    # 4) Optionally, plot all fits (without showing)
    if plot_path:
        plt.figure(figsize=(10, 7))
        plt.plot(x, mat, alpha=0.3, label='Raw')
        plt.plot(x, sm, linewidth=2, label=f'Smoothed (k={k})')
        for rec in records:
            style = '-' if rec['fit_func']==best['fit_func'] else '--'
            plt.plot(x, models[rec['fit_func']][0](x,*rec['fit_params']),
                     linestyle=style, label=f"{rec['fit_func']} (R2={rec['fit_r2']:.2f})")
        plt.title(f"Best: {best['fit_func']} ("
                  f"MSE={best['fit_mse']:.2e}, "
                  f"R²={best['fit_r2']:.2f}, "
                  f"NMSE={best['fit_nmse']:.2f})"
                  )
        plt.xlabel('Timepoint', fontsize=16)
        plt.ylabel('Proportion of D-loops', fontsize=16)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close()

    return best

def func_exp(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """
    Exponential model: a + b * exp(c * x), with overflow protection.
    """
    capped = np.clip(c * x, -700, 700)
    return a + b * np.exp(capped)


def func_gauss(x: np.ndarray, a: float, b: float, mu: float, sigma: float) -> np.ndarray:
    """
    Gaussian model: a + b * exp(-0.5 * ((x - mu) / sigma)^2).
    """
    return a + b * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def get_pareto_indices(data: np.ndarray) -> np.ndarray:
    """
    Identify the Pareto-optimal (non-dominated) points from a multi-dimensional dataset.

    This function finds the indices of points that lie on the Pareto front. A point is
    considered Pareto-optimal if no other point in the dataset dominates it.

    --------------------
    Pareto Dominance
    --------------------
    In the context of minimization, point A dominates point B if:
      - A is no worse than B in all dimensions (i.e., A[i] <= B[i] for all i), and
      - A is strictly better than B in at least one dimension (i.e., A[j] < B[j] for some j).

    Therefore, a point is Pareto-optimal if there is no other point that dominates it.

    --------------------
    Parameters
    --------------------
    data : np.ndarray
        A 2D NumPy array of shape (n_points, n_metrics), where each row represents a point
        in a multi-dimensional objective space, and each column represents a metric to minimize.

    --------------------
    Returns
    --------------------
    np.ndarray
        A 1D array containing the indices of Pareto-optimal points in the input array.
        These are the non-dominated solutions.

    --------------------
    Example
    --------------------
    >>> data = np.array([
    ...     [1.0, 2.0],
    ...     [1.5, 1.5],
    ...     [2.0, 1.0],
    ...     [0.5, 3.0]
    ... ])
    >>> get_pareto_indices(data)
    array([0, 1, 2, 3])

    In this example, point [0.5, 3.0] is dominated by [1.0, 2.0], so it's not Pareto-optimal.
    The other three points are on the Pareto front.

    --------------------
    Notes
    --------------------
    - Assumes all objectives are to be minimized.
    - Complexity is O(n^2), but implemented efficiently using NumPy broadcasting.
    - For large datasets, consider more advanced skyline algorithms or divide-and-conquer approaches.
    """

    n = data.shape[0]
    dominated = np.zeros(n, dtype=bool)

    for i in range(n):
        if dominated[i]:
            continue
        # Compare point i to all others
        others = np.arange(n) != i
        others_data = data[others]
        mask = np.all(others_data <= data[i], axis=1) & np.any(others_data < data[i], axis=1)
        dominated[others] |= mask

    return np.where(~dominated)[0]



def plot_2d_z_score_fitting(
        df: pd.DataFrame,
        output_dir: str,
        k1: str,
        k2: str,
        k3: str = None,
        typ: str = "dlc",
        k3_val: float | int = None,
        criteria: List[Tuple[str, str]] = None,
        top_n: int = 10,
)-> None:

    # Figure layout
    n = len(criteria)
    if n <= 3:
        ncols = 3
        nrows = 1
    else:
        ncols = math.ceil(math.sqrt(n))
        nrows = math.ceil(n / ncols)


    # Axis tick values
    x_vals = sorted(df[k1].unique())
    y_vals = sorted(df[k2].unique())

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6 * nrows), sharex=True, sharey=True)
    axes = axes.flatten()

    # Global title
    title = f"{k1} vs {k2}"
    if k3:
        title += f"(filtered by {k3}={k3_val})"

    fig.suptitle(title, fontsize=16)
    # Formatter for scientific notation on axes
    for ax, (col, order) in zip(axes, criteria):
        ascending = (order == 'ascending')

        # compute per‐metric colormap normalization
        vals = df[col].values

        norm = Normalize(vmin=vals.min(), vmax=vals.max())

        sc = ax.scatter(
            df[k1], df[k2],
            c=df[col],
            cmap='viridis',
            norm=norm,
            s=80, edgecolor='k', alpha=0.8
        )

        # Highlight top_n points
        df_top = df.sort_values(by=col, ascending=ascending).head(top_n)
        ax.scatter(
            df_top[k1], df_top[k2],
            facecolors='none', edgecolors='red',
            s=140, linewidths=2,
            label=f"Top {top_n}"
        )

        # Title and labels
        note = 'lower is better' if ascending else 'higher is better'
        ax.set_title(f"{col}\n({note})")
        ax.set_xlabel(k1)
        ax.set_ylabel(k2)

        # Log-scale axes if requested
        fmt = ScalarFormatter()
        fmt.set_scientific(True)
        fmt.set_powerlimits((-3, 3))  # only switch to 1e‐notation when abs(exp)>=3

        if max(x_vals) <= 1:
            ax.set_xscale('log')
            ax.set_xticks(x_vals)
            ax.xaxis.set_major_formatter(fmt)
        else:
            ax.set_xticks(x_vals)

        if max(y_vals) <= 1:
            ax.set_yscale('log')
            ax.set_yticks(y_vals)
            ax.yaxis.set_major_formatter(fmt)
        else:
            ax.set_yticks(y_vals)




        ax.tick_params(axis='x', rotation=90, labelsize=8)
        ax.grid(True, linestyle='--', alpha=0.3)

        # Colorbar with log formatter if requested
        cb = fig.colorbar(sc, ax=ax, shrink=0.8, format=None)
        cb.set_label(col)

        ax.legend(loc='upper right')

    # Hide unused subplots
    for ax in axes[n:]:
        ax.axis('off')

    # Save the figure
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])  # Leave space for the suptitle
    if k3:
        output_path = os.path.join(output_dir, f"{typ}_z_score_plot_{k1}_{k2}_for_{k3}_{k3_val}.pdf")
    else:
        output_path = os.path.join(output_dir, f"{typ}_z_score_plot_{k1}_{k2}.pdf")

    plt.savefig(output_path, bbox_inches='tight')
    plt.close()


def plot_z_score_profile(
        df: pd.DataFrame,
        output_path: str,
        top_n: int = 10,
        top_base: str = "z_calib_sum",
        criteria: List[Tuple[str, str]] = None
) -> None:
    """
    Plot z-score profiles for all simulations as black dots.
    Highlight top_n Pareto-optimal simulations with distinct colors.
    """

    # 1. Extract z-score columns to minimize
    z_cols = sorted(criteria)
    x_labels = z_cols
    x_ticks = list(range(len(x_labels)))

    # 2. Get Pareto front based on selected criteria
    pareto_indices = get_pareto_indices(df[x_labels].to_numpy())
    df_pareto_all = df.iloc[pareto_indices]

    # 3. From Pareto front, pick top_n by z_all
    df_top = df_pareto_all.nsmallest(top_n, top_base)

    # 4. Prepare plot
    fig, (ax_plot, ax_text) = plt.subplots(1, 2, figsize=(16, 6), width_ratios=[4, 1])

    # Plot all black dots
    for _, row in df.iterrows():
        y = [row.get(col, np.nan) for col in x_labels]
        ax_plot.scatter(x_ticks, y, color='black', s=10, alpha=0.3)

    # 5. Use distinct colors for top_n lines (avoiding yellow)
    distinct_colors = [
        '#e41a1c',  # red
        '#377eb8',  # blue
        '#4daf4a',  # green
        '#984ea3',  # purple
        '#ff7f00',  # orange
        '#a65628',  # brown
        '#f781bf',  # pink
        '#999999',  # gray
        '#8dd3c7',  # light blue
        '#bebada',  # light purple
        '#fb8072',  # light red
        '#80b1d3',  # light blue 2
        '#fdb462',  # light orange
        '#b3de69',  # light green
        '#fccde5',  # light pink
        '#d9d9d9',  # light gray
        '#bc80bd',  # medium purple
        '#ccebc5',  # very light green
        '#ffed6f',  # avoided yellow - replaced with dark blue
        '#1f78b4'  # dark blue
    ]

    # Cycle through colors if top_n > available colors
    colors = [distinct_colors[i % len(distinct_colors)] for i in range(top_n)]

    for color, (_, row) in zip(colors, df_top.iterrows()):
        y = [row.get(col, np.nan) for col in x_labels]
        ax_plot.plot(x_ticks, y, color=color, alpha=0.9, linewidth=1.8)

    ax_plot.set_xticks(x_ticks)
    ax_plot.set_xticklabels(x_labels, rotation=45, ha='right')
    ax_plot.set_yscale("log")
    ax_plot.set_ylabel("Z-score values (log scale)", fontsize=12)
    ax_plot.set_title(f"Z-score profiles (top {top_n} Pareto-optimal)", fontsize=14)
    ax_plot.grid(True, linestyle='--', alpha=0.5)

    # 6. Text panel with minimal info - couleurs synchronisées
    ax_text.axis('off')
    lines = [f"Top {top_n} Pareto-optimal:", "-" * 25]

    # Créer le texte avec les couleurs correspondantes
    y_pos = 0.9  # Position verticale initiale
    line_height = 0.08  # Espacement entre les lignes

    # Titre en noir
    ax_text.text(0.0, 1.0, f"Top {top_n} Pareto-optimal:", fontsize=11, va="top", ha="left", family="monospace",
                 color='black')
    ax_text.text(0.0, 0.95, "-" * 25, fontsize=11, va="top", ha="left", family="monospace", color='black')

    # Chaque uid avec sa couleur
    for i, (color, (idx, row)) in enumerate(zip(colors, df_top.iterrows())):
        uid = int(row["uid"]) if "uid" in row else int(idx)
        z_base = row[top_base]
        text_line = f"{uid:<6} z={z_base:.1f}"

        y_position = y_pos - (i * line_height)
        ax_text.text(0.0, y_position, text_line, fontsize=11, va="top", ha="left",
                     family="monospace", color=color)

    # Save figure
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()



def poly_features_from_coeffs(coeffs, x_domain, decimals=5):
    """
    Extract key polynomial features (local extrema and inflection points)
    from a 4th-degree polynomial defined by its coefficients.

    Parameters
    ----------
    coeffs : list or array-like of float
        Polynomial coefficients [a0, a1, a2, a3, a4] corresponding to
        f(x) = a0 + a1*x + a2*x^2 + a3*x^3 + a4*x^4.
    x_domain : tuple of (float, float)
        Valid range of x as (xmin, xmax) for which to report features.
    decimals : int, default=5
        Number of decimal places to round the output coordinates.

    Returns
    -------
    features : dict
        {
          'maxima':      list of (x, y) tuples for each local maximum,
          'minima':      list of (x, y) tuples for each local minimum,
          'inflections': list of (x, y) tuples for each inflection point
        }
        All x and y values are plain Python floats, rounded to `decimals`.
    """

    # Build a numpy polynomial object, reversing coeff order
    # because np.poly1d expects highest-degree first.
    # coeffs[::-1] transforms [a0,...,a4] → [a4,...,a0].
    p = np.poly1d(coeffs[::-1])

    # Compute first and second derivatives
    dp  = p.deriv(1)  # f'(x)
    ddp = p.deriv(2)  # f''(x)

    xmin, xmax = x_domain

    # 1) Find critical points where f'(x) = 0
    maxima = []
    minima = []
    for root in np.roots(dp):
        # Keep only real roots within the domain
        if np.isreal(root):
            x0 = float(root.real)
            if xmin <= x0 <= xmax:
                y0 = float(p(x0))
                # Second-derivative test:
                #   f''(x0) < 0 → local maximum
                #   f''(x0) > 0 → local minimum
                if ddp(x0) < 0:
                    maxima.append((x0, y0))
                elif ddp(x0) > 0:
                    minima.append((x0, y0))

    # 2) Find inflection points where f''(x) = 0
    inflections = []
    for root in np.roots(ddp):
        if np.isreal(root):
            x0 = float(root.real)
            if xmin <= x0 <= xmax:
                y0 = float(p(x0))
                inflections.append((x0, y0))

    # Sort each feature list by ascending x-coordinate
    maxima      = sorted(maxima,      key=lambda pt: pt[0])
    minima      = sorted(minima,      key=lambda pt: pt[0])
    inflections = sorted(inflections, key=lambda pt: pt[0])

    # Utility to round coordinates to plain Python floats
    def _round_points(point_list):
        return [
            (round(x, decimals), round(y, decimals))
            for x, y in point_list
        ]

    return {
        'maxima':      _round_points(maxima),
        'minima':      _round_points(minima),
        'inflections': _round_points(inflections)
    }


def poly_func_generator(degree: int):
    """
    Returns a polynomial function of specified degree for curve fitting.
    """
    def func(x, *params):
        y = np.zeros_like(x, dtype=float)
        for i, p in enumerate(params):
            y += p * x**i
        return y
    return func


def calib_dlc(
        batch_dir: str,
        avail_uids: List[int],
        df_params: pd.DataFrame,
        yaml_data: Dict[str, Any],
        output_dir: str,
        donor_name: str,
        donor_id: int,
        exp_df: pd.DataFrame,
        force: bool = False,
        plot = False,
):

    # Determine default kernel size
    n_tp = yaml_data["parameters"]['n_timepoints']
    default_kernel = max(1, n_tp // 100)

    # Metadata
    filament_name = yaml_data["filament"]["name"]
    changing_params = utils.get_variable_params_from_dict(yaml_data["parameters"])
    df_output_name = f"dlc_calibration_{donor_name}_z_scores.tsv"


    if os.path.exists(os.path.join(output_dir, df_output_name)) and not force:
        df_fit = pd.read_csv(os.path.join(output_dir, df_output_name), sep='\t', index_col=0)
        print(f"Results already exist at {os.path.join(output_dir, df_output_name)}. Use --force to overwrite.")
    else:
        print(f"Processing {len(avail_uids)} simulations for {donor_name}...")

        # Process each simulation once
        res = {}
        for simu in avail_uids:
            s_params = {k: float(df_params[df_params['uid'] == simu][k].iloc[0]) for k in changing_params}

            res[simu] = {**s_params}

            npz_path = os.path.join(batch_dir, str(simu), 'records', f"{filament_name}_aggregated.npz")
            data = np.load(npz_path)
            aggr_dlc = data[f'aggr_dlc']  # shape: (n_donors, n_timepoints)

            # ---------------------------
            # Compute best fit
            # -----------------------------
            mat = aggr_dlc[donor_id]
            best_fit_dir = os.path.join(output_dir, "best_fit_plots")
            os.makedirs(best_fit_dir, exist_ok=True)
            best_fit = find_best_fit(
                mat=mat,
                kernel_size=default_kernel,
                plot_path=os.path.join(best_fit_dir, f"{simu}_{donor_name}_best_fit.pdf") if plot else None,
            )

            if not isinstance(best_fit["fit_func"], str):
                # Save results
                res[simu].update(**best_fit)

            else:
                if best_fit['fit_func'].startswith('poly_'):
                    deg = int(best_fit['fit_func'].split('_')[1][0])
                    func = poly_func_generator(deg)
                elif best_fit['fit_func'] == 'exp':
                    func = func_exp
                else:
                    func = func_gauss
                fitted = func(np.arange(n_tp), *best_fit['fit_params'])

                features = poly_features_from_coeffs(best_fit['fit_params'], (0, n_tp - 1))

                # ----------------------------
                # Compute cost
                # ----------------------------
                z_scores_plot_dir = os.path.join(output_dir, "z_score_plots")
                os.makedirs(z_scores_plot_dir, exist_ok=True)
                z_scores = compute_z_value_dlc(
                    fitted=fitted,
                    feature=features,
                    df_calib=exp_df,
                    simu_id=simu,
                    plot_path=os.path.join(z_scores_plot_dir, f"{simu}_{donor_name}_z_score_dlc.pdf") if plot else None,
                )


                # ----------------------------
                # Save results
                # ----------------------------
                res[simu].update(**best_fit, **features, **z_scores)

            print(f"Processed {simu} :: {donor_name} :: {best_fit['fit_func']} :: {len(res)}/{len(avail_uids)}")

        # ---------------------------
        # Rank simulations
        # -----------------------------

        df_fit = utils.rank_simulations(
            res,
            criteria=[
                ('z_peak_level', 'ascending'),
                ('z_peak_time', 'ascending'),
                ('z_calib_sum', 'ascending'),
                ('z_calib_var', 'ascending'),
                ("z_all", 'ascending'),
                ('fit_r2', 'descending'),
                ("fit_nmse", 'ascending'),
            ],
        )

        df_fit.drop(columns="fit_params", inplace=True)

        # Save results
        rank_path = os.path.join(output_dir, df_output_name)
        df_fit.to_csv(rank_path, sep='\t', index=True)

    # ---------------------------
    # Filter DataFrame
    # -----------------------------
    df_fit = df_fit[df_fit['fit_func'].notnull()]
    # Convert z_score columns to numeric
    z_cols = [c for c in df_fit.columns if c.startswith("z_")]
    df_fit[z_cols] = df_fit[z_cols].apply(
        lambda s: pd.to_numeric(s, errors="coerce")
    )

    # ---------------------------
    # Plot results
    # -----------------------------
    n_params = len(changing_params)
    if n_params > 3:
        print("Cannot plot z_score fitting results if there are more than 3 parameters of interest"
              "cause of too many combinations to compute.")

    elif n_params < 2:
        print("Not enough parameters of interest to plot z_score fitting results.")

    else:
        criterias = [
            ('z_calib_sum', 'ascending'),
            ('z_peak_time', 'ascending'),
            ('z_peak_level', 'ascending'),
            ('z_all', 'ascending'),
            ('fit_r2', 'descending'),
            ('fit_nmse', 'ascending'),
        ]
        if n_params == 2:
            k1, k2 = list(changing_params.keys())
            plot_2d_z_score_fitting(
                df=df_fit,
                output_dir=output_dir,
                k1=k1,
                k2=k2,
                typ="dlc",
                criteria=criterias,
                top_n=10,
            )

        else:
            p = list(changing_params.keys())
            comb = [(p[i], p[j]) for i in range(n_params) for j in range(i + 1, n_params)]
            for k1, k2 in comb:
                k3 = [k for k in p if k not in (k1, k2)][0] if n_params == 3 else None
                for k3_val in sorted(df_fit[k3].unique()):
                    plot_2d_z_score_fitting(
                        df=df_fit,
                        output_dir=output_dir,
                        k1=k1,
                        k2=k2,
                        k3=k3,
                        k3_val=k3_val,
                        typ="dlc",
                        criteria=criterias,
                        top_n=10,
                    )


    plot_z_score_profile(
        df=df_fit,
        output_path=os.path.join(output_dir, "z_score_type_1_profile.pdf"),
        top_n=10,
        top_base="z_calib_sum",
        criteria=[col for col in df_fit.columns if col.startswith("z_calib_") and col not in {"z_calib_sum"}]
    )

    plot_z_score_profile(
        df=df_fit,
        output_path=os.path.join(output_dir, "z_score_type_2_profile.pdf"),
        top_n=10,
        top_base="z_all",
        criteria=["z_calib_sum", "z_peak_time", "z_peak_level"]
    )



def calib_dle(
        batch_dir: str,
        avail_uids: List[int],
        df_params: pd.DataFrame,
        yaml_data: Dict[str, Any],
        output_dir: str,
        donor_name: str,
        exp_df: pd.DataFrame,
        force: bool = False,
        plot: bool = False
) -> None:

    # Metadata
    n_tp = yaml_data["parameters"]['n_timepoints']
    filament_name = yaml_data["filament"]["name"]
    changing_params = utils.get_variable_params_from_dict(yaml_data["parameters"])
    df_output_name = f"dle_calibration_{donor_name}_z_scores.tsv"

    output_path = os.path.join(output_dir, df_output_name)
    if os.path.exists(output_path) and not force:
        print(f"Results already exist at {output_path}. Use --force to overwrite.")
        return

    print(f"Processing {len(avail_uids)} simulations for {donor_name}...")

    res = {}
    for simu in avail_uids:
        s_params = {k: float(df_params[df_params['uid'] == simu][k].iloc[0]) for k in changing_params}
        res[simu] = {**s_params}

        stats_file = os.path.join(batch_dir, str(simu), "records", f'{filament_name}_stats.tsv')
        df_stats = pd.read_csv(stats_file, sep='\t', index_col=0, header=0)

        recomb_t = df_stats.loc['t_recombination', :].values.astype(float)
        recomb_d = df_stats.loc['recomb_donor', :].values
        is_valid = recomb_d == donor_name.upper()
        recomb_t = recomb_t[is_valid]
        n_total = len(recomb_t)

        valid_t = recomb_t[~np.isnan(recomb_t)]
        n_recombined = len(valid_t)

        if n_recombined == 0:
            continue

        normed_t = valid_t / n_tp
        sorted_t = np.sort(normed_t)
        y = np.arange(1, n_recombined + 1) / n_total

        # Interpolate ECDF to full curve
        interp_func = interp1d(sorted_t, y, kind='previous', bounds_error=False, fill_value=(0.0, y[-1]))
        ecdf_simulated = interp_func(np.linspace(0, 1, n_tp))

        # Compute z-score against experimental ECDF
        z_scores_plot_dir = os.path.join(output_dir, "z_score_plots")
        os.makedirs(z_scores_plot_dir, exist_ok=True)

        z_scores = compute_z_value_dle(
            fitted=ecdf_simulated,
            df_calib=exp_df,
            simu_id=simu,
            plot_path=os.path.join(z_scores_plot_dir, f"{simu}_{donor_name}_z_score_dle.pdf") if plot else None,
        )

        res[simu].update(**z_scores)
        print(f"Processed {simu} :: {donor_name} :: {len(res)}/{len(avail_uids)}")

    # Ranking and export
    df_fit = utils.rank_simulations(
        res,
        criteria=[
            ('z_calib_sum', 'ascending'),
        ],
    )

    df_fit.to_csv(output_path, sep='\t', index=True)
    print(f"Saved calibration results to {output_path}")

    # ---------------------------
    # Filter DataFrame
    # -----------------------------
    # Convert z_score columns to numeric
    z_cols = [c for c in df_fit.columns if c.startswith("z_")]
    df_fit[z_cols] = df_fit[z_cols].apply(
        lambda s: pd.to_numeric(s, errors="coerce")
    )

    # ---------------------------
    # Plot results
    # -----------------------------
    n_params = len(changing_params)
    if n_params > 3:
        print("Cannot plot z_score fitting results if there are more than 3 parameters of interest"
              "cause of too many combinations to compute.")

    elif n_params < 2:
        print("Not enough parameters of interest to plot z_score fitting results.")

    else:
        criterias = [
            ('z_calib_sum', 'ascending'),
        ]
        if n_params == 2:
            k1, k2 = list(changing_params.keys())
            plot_2d_z_score_fitting(
                df=df_fit,
                output_dir=output_dir,
                k1=k1,
                k2=k2,
                typ="dle",
                criteria=criterias,
                top_n=10,
            )

        else:
            p = list(changing_params.keys())
            comb = [(p[i], p[j]) for i in range(n_params) for j in range(i + 1, n_params)]
            for k1, k2 in comb:
                k3 = [k for k in p if k not in (k1, k2)][0] if n_params == 3 else None
                for k3_val in sorted(df_fit[k3].unique()):
                    plot_2d_z_score_fitting(
                        df=df_fit,
                        output_dir=output_dir,
                        k1=k1,
                        k2=k2,
                        k3=k3,
                        k3_val=k3_val,
                        typ="dle",
                        criteria=criterias,
                        top_n=10,
                    )

    plot_z_score_profile(
        df=df_fit,
        output_path=os.path.join(output_dir, "z_score_profile.pdf"),
        top_n=10,
        top_base="z_calib_sum",
        criteria=[col for col in df_fit.columns if col.startswith("z_calib_") and col not in {"z_calib_sum"}]
    )
