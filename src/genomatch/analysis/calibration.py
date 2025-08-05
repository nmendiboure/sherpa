from __future__ import annotations

import math
import os
from typing import Dict, Any, Optional
from typing import List, Tuple

from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.ticker import ScalarFormatter
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.signal import convolve
from scipy.stats import ks_2samp

import genomatch.utils as utils


def compute_nmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mse = np.mean((y_true - y_pred)**2)
    var = np.var(y_true)
    return mse / var if var > 0 else np.inf



def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - y_true.mean())**2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


def check_pass_threshold(
        fitted: np.ndarray,
        df_calib: pd.DataFrame,
        feature: Optional[Dict[str, Any]] = None
):
    n = fitted.size
    denom = n - 1

    t_arr = df_calib["time_frac"].to_numpy()
    m_arr = df_calib["mean"].to_numpy()
    s_arr = df_calib["sd"].to_numpy()
    idxs = (t_arr * denom).astype(int)

    score_i_vals = ((fitted[idxs] - m_arr) / (s_arr + 1e-6))**2

    n_pass = np.sum(score_i_vals <= 1.0)

    simu_peak_idx = simu_peak_val = None
    if feature:
        if feature.get('maxima'):
            simu_peak_idx, simu_peak_val = feature['maxima'][0]
        elif feature.get('inflections'):
            simu_peak_idx, simu_peak_val = feature['inflections'][0]

        if simu_peak_idx is not None:
            exp_peak_id = df_calib['mean'].idxmax()
            exp_peak_frac = df_calib['time_frac'].iloc[exp_peak_id]
            exp_peak_val = df_calib['mean'].iloc[exp_peak_id]
            exp_peak_sd = df_calib['sd'].iloc[exp_peak_id]

            time_sd = 0.05

            simu_peak_tp_frac = simu_peak_idx / denom
            level = ((simu_peak_val - exp_peak_val) / (exp_peak_sd + 1e-6))**2
            time_peak = ((simu_peak_tp_frac - exp_peak_frac) / time_sd) ** 2

            n_pass += 1 if level <= 1.0 else 0
            n_pass += 1 if time_peak <= 1.0 else 0

    return n_pass


def compute_score(
        fitted: np.ndarray,
        df_calib: pd.DataFrame,
        simu_id: int,
        n_hours: int = 8,
        decimals: int = 6,
        plot_path: str = None,
        feature: Optional[Dict[str, Any]] = None,
        label: str = "Proportion (Mean ± SD)",
        title: str = "Score Calibration Analysis",
        typ: str = "DLC",
) -> Dict[str, float]:
    """
    """
    n = fitted.size
    denom = n - 1
    res = {}

    t_arr = df_calib["time_frac"].to_numpy()
    m_arr = df_calib["mean"].to_numpy()
    s_arr = df_calib["sd"].to_numpy()
    idxs = (t_arr * denom).astype(int)
    hours = df_calib["time_hour"].to_numpy().astype(int)
    score_i_vals = ((fitted[idxs] - m_arr) / (s_arr + 1e-6))**2

    for hr, d in zip(hours, score_i_vals):
        res[f"score_calib_{hr}_{n_hours}"] = d

    simu_peak_idx = simu_peak_val = None
    if feature:
        if feature.get('maxima'):
            simu_peak_idx, simu_peak_val = feature['maxima'][0]
        elif feature.get('inflections'):
            simu_peak_idx, simu_peak_val = feature['inflections'][0]

    if typ == "DLC" and simu_peak_idx is not None:
        exp_peak_id = df_calib['mean'].idxmax()
        exp_peak_frac = df_calib['time_frac'].iloc[exp_peak_id]
        exp_peak_val = df_calib['mean'].iloc[exp_peak_id]
        exp_peak_sd = df_calib['sd'].iloc[exp_peak_id]

        time_sd = 0.05

        simu_peak_tp_frac = simu_peak_idx / denom
        level = ((simu_peak_val - exp_peak_val) / (exp_peak_sd + 1e-6))**2
        time_peak = ((simu_peak_tp_frac - exp_peak_frac) / time_sd) ** 2

        res["score_peak_level"] = level
        res["score_peak_time"] = time_peak

    res["score_sum"] = round(sum(list(res.values())), decimals)

    if plot_path:
        x_fitted = np.linspace(0, 1, n)
        fitted_func = interp1d(x_fitted, fitted)
        df_calib_scaled = df_calib.copy()
        df_calib_scaled["time_frac"] = df_calib_scaled["time_frac"] / df_calib_scaled["time_frac"].max()
        fitted_at_exp_times = fitted_func(df_calib_scaled["time_frac"])

        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(nrows=1, ncols=2, width_ratios=[14, 1], wspace=0.1)
        ax_main = fig.add_subplot(gs[0, 0])

        ax_main.errorbar(df_calib_scaled["time_frac"], df_calib_scaled["mean"], yerr=df_calib_scaled["sd"],
                         fmt='o-', capsize=6, label="Experimental Data", zorder=3, lw=3,
                         color='#2E86AB', markersize=8, alpha=0.9, capthick=2)
        ax_main.plot(x_fitted, fitted, label="Model Fit", color='#A23B72', alpha=0.9, zorder=2, lw=4)

        for i, (x, y_true, y_fit, d) in enumerate(
                zip(df_calib_scaled["time_frac"], df_calib_scaled["mean"], fitted_at_exp_times, score_i_vals)):
            offset_x = 0.02 if i % 2 == 0 else -0.02
            ha = 'left' if i % 2 == 0 else 'right'
            ax_main.annotate("", xy=(x, y_fit), xytext=(x, y_true),
                             arrowprops=dict(arrowstyle="<->", color="#E63946", lw=3, alpha=0.8))
            ax_main.text(x + offset_x, (y_true + y_fit) / 2,
                         f"d={d:.5f}",
                         color="#E63946", fontsize=14, ha=ha, va='center', weight='bold',
                         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#E63946", alpha=0.8))

        if simu_peak_idx is not None:
            ax_main.axvline(x=exp_peak_frac, color='#2E86AB', linestyle='--', alpha=0.7, linewidth=2)
            ax_main.axvline(x=simu_peak_tp_frac, color='#A23B72', linestyle='--', alpha=0.7, linewidth=2)
            ax_main.axhline(y=exp_peak_val, color='#2E86AB', linestyle='--', alpha=0.7, linewidth=2)
            ax_main.axhline(y=simu_peak_val, color='#A23B72', linestyle='--', alpha=0.7, linewidth=2)

        ax_main.set_xlabel("Normalized Time", fontsize=18)
        ax_main.set_ylabel(label, fontsize=18)
        ax_main.tick_params(axis='both', labelsize=14)
        ax_main.grid(True, alpha=0.3, linewidth=1.5)
        ax_main.set_facecolor('#F8F9FA')
        ax_main.legend(loc='upper left', fontsize=12, frameon=True, fancybox=True, shadow=True)

        ax_stats = fig.add_subplot(gs[0, 1])
        ax_stats.axis('off')
        stats_text = [f"CALIBRATION DISTANCES SIMU/EXP", "-" * 25]
        for i, d in enumerate(score_i_vals):
            stats_text.append(f"Point {i + 1}: {d:.5f}")
        if simu_peak_idx is not None:
            stats_text += [f"Time peak diff: {res['score_peak_time']:.5f}",
                           f"Level peak diff: {res['score_peak_level']:.5f}", ""]

            stats_text += ["TOTAL SCORE", "=" * 25, f"{res["score_sum"]:.5f}"]

        ax_stats.text(0.05, 0.95, '\n'.join(stats_text),
                      transform=ax_stats.transAxes, fontsize=16,
                      verticalalignment='top', fontfamily='monospace',
                      bbox=dict(boxstyle="round,pad=0.5", facecolor="#E8F4FD",
                                edgecolor="#2E86AB", alpha=0.9))

        fig.suptitle(f"{title} - Model {simu_id}", fontsize=24, weight='bold', y=0.95)
        plt.savefig(plot_path, bbox_inches='tight', dpi=300, facecolor='white')
        plt.close()

    return {k: round(v, decimals) for k, v in res.items()}


def find_best_fit(
    mat: np.ndarray,
    kernel_size: int = None,
    R2_MIN: float = 0.7,
    NMSE_MAX: float = 0.3,
    decimals: int = 10,
    plot_path: str = None,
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


def plot_2d_scores_fitting(
        df: pd.DataFrame,
        output_dir: str,
        k1: str,
        k2: str,
        k3: str = None,
        typ: str = "dlc",
        k3_val: float | int = None,
        criteria: List[Tuple[str, str]] = None,
        top_n: int = 10,
        plot_format: str = "pdf"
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
        output_path = os.path.join(output_dir, f"{typ}_scores_plot_{k1}_{k2}_for_{k3}_{k3_val}.{plot_format}")
    else:
        output_path = os.path.join(output_dir, f"{typ}_scores_plot_{k1}_{k2}.{plot_format}")

    plt.savefig(output_path, bbox_inches='tight')
    plt.close()


def plot_scores_profile(
        df: pd.DataFrame,
        output_path: str,
        top_n: int = 10,
        criteria: List[Tuple[str, str]] = None,
) -> None:
    """
    Plot score profiles for all simulations as black dots.
    Highlight top_n Pareto-optimal simulations with distinct colors.
    """

    #Extract score columns to minimize
    d_cols = sorted(criteria)
    x_labels = d_cols
    x_ticks = list(range(len(x_labels)))

    df_top = df.iloc[:top_n].copy()

    # Prepare plot
    fig, (ax_plot, ax_text) = plt.subplots(1, 2, figsize=(16, 6), width_ratios=[4, 1])

    # Plot all black dots
    for _, row in df.iterrows():
        y = [row.get(col, np.nan) for col in x_labels]
        ax_plot.scatter(x_ticks, y, color='black', s=10, alpha=0.3)

    # Use distinct colors for top_n lines (avoiding yellow)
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
    ax_plot.set_ylabel("Score values (log scale)", fontsize=12)
    ax_plot.set_title(f"Score profiles (top {top_n} simulation)", fontsize=14)
    ax_plot.grid(True, linestyle='--', alpha=0.5)

    # Text panel with minimal info - couleurs synchronisées
    ax_text.axis('off')
    lines = [f"Top {top_n} :", "-" * 25]

    # Créer le texte avec les couleurs correspondantes
    y_pos = 0.9  # Position verticale initiale
    line_height = 0.08  # Espacement entre les lignes

    # Titre en noir
    ax_text.text(0.0, 1.0, f"Top {top_n} optimal:", fontsize=11, va="top", ha="left", family="monospace",
                 color='black')
    ax_text.text(0.0, 0.95, "-" * 25, fontsize=11, va="top", ha="left", family="monospace", color='black')

    # Chaque uid avec sa couleur
    for i, (color, (idx, row)) in enumerate(zip(colors, df_top.iterrows())):
        uid = int(row["uid"]) if "uid" in row else int(idx)
        n_pass = row["n_pass"]
        score_base = row["score_sum"]
        text_line = f"{uid:<6} n={n_pass} s={score_base:.3f}"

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


def process_single_dlc(
    simu_aggr: Tuple[int, np.ndarray],
    df_params: pd.DataFrame,
    default_kernel: int,
    changing_params: dict,
    donor_id: int,
    donor_name: str,
    exp_df: pd.DataFrame,
    output_dir: str,
    n_timepoints: int,
    plot_fit: bool,
    plot_score: bool,
    plot_format: str,
) -> Tuple[int, dict, int]:

    simu, aggr = simu_aggr
    s_params = {k: float(df_params[df_params['uid'] == simu][k].iloc[0]) for k in changing_params}
    mat = aggr[donor_id]

    best_fit_dir = os.path.join(output_dir, "best_fit_plots")
    os.makedirs(best_fit_dir, exist_ok=True)
    best_fit = find_best_fit(
        mat=mat,
        kernel_size=default_kernel,
        plot_path=os.path.join(best_fit_dir, f"{simu}_{donor_name}_best_fit.{plot_format}") if plot_fit else None,
    )

    if not isinstance(best_fit["fit_func"], str):
        return simu, {**s_params, **best_fit}, 0

    # compute fitted curve
    deg = int(best_fit['fit_func'].split('_')[1][0])
    func = poly_func_generator(deg)
    fitted = func(np.arange(n_timepoints), *best_fit['fit_params'])
    features = poly_features_from_coeffs(best_fit['fit_params'], (0, n_timepoints - 1))

    scores_plot_dir = os.path.join(output_dir, "scores_plots")
    os.makedirs(scores_plot_dir, exist_ok=True)

    n_success = check_pass_threshold(
        fitted=fitted,
        feature=features,
        df_calib=exp_df
    )

    scores = compute_score(
        fitted=fitted,
        feature=features,
        df_calib=exp_df,
        simu_id=simu,
        typ="DLC",
        label="DLC Proportion (Mean ± SD)",
        plot_path=os.path.join(scores_plot_dir, f"{simu}_{donor_name}_scores_dlc.{plot_format}") if plot_score else None,
    )

    return simu, {**s_params, **best_fit, **features, "n_pass": n_success, **scores}, 1



def process_single_dle(
    summary_df_list: Tuple[int, pd.DataFrame],
    df_params: pd.DataFrame,
    changing_params: Dict[str, List[float]],
    donor_name: str,
    n_timepoints: int,
    n_cells: int,
    exp_df: pd.DataFrame,
    output_dir: str,
    plot: bool,
    plot_format: str,
    ks_threshold: float = 0.3
) -> Tuple[int, dict, int]:

    simu, df_stats = summary_df_list

    s_params = {k: float(df_params[df_params['uid'] == simu][k].iloc[0]) for k in changing_params}
    recomb_t = df_stats.loc['t_recombination', :].values.astype(float)
    recomb_d = df_stats.loc['recomb_donor', :].values
    is_valid = recomb_d == donor_name.upper()
    recomb_t = recomb_t[is_valid]

    valid_t = recomb_t[~np.isnan(recomb_t)]
    n_recombined = len(valid_t)

    if n_recombined == 0:
        return 0, {}, 0

    # ECDF computation
    normed_t = valid_t / n_timepoints
    sorted_t = np.sort(normed_t)
    y = np.arange(1, n_recombined + 1) / n_cells
    interp_func = interp1d(sorted_t, y, kind='previous', bounds_error=False, fill_value=(0.0, y[-1]))
    ecdf_simulated = interp_func(np.linspace(0, 1, n_timepoints))

    # Expected ECDF
    ecdf_exp = exp_df["mean"].to_numpy()

    # --- KS Test ---
    stat, pval = ks_2samp(ecdf_simulated, ecdf_exp)
    if stat > ks_threshold:
        return simu, {**s_params, "n_pass": 0}, 0


    scores_plot_dir = os.path.join(output_dir, "scores_plots")
    os.makedirs(scores_plot_dir, exist_ok=True)

    n_success = check_pass_threshold(
        fitted=ecdf_simulated,
        df_calib=exp_df
    )

    scores = compute_score(
        fitted=ecdf_simulated,
        df_calib=exp_df,
        simu_id=simu,
        feature=None,
        typ="DLE",
        label="DLE ECDF (Mean ± SD)",
        plot_path=os.path.join(scores_plot_dir, f"{simu}_{donor_name}_scores_dle.{plot_format}") if plot else None,
    )

    return simu, {**s_params, "n_pass": n_success, **scores}, 1


def calib_dlc(
        dlc_mat_list: List[Tuple[int, np.ndarray]],
        df_params: pd.DataFrame,
        output_dir: str,
        n_timepoints: int,
        changing_params: Dict[str, List[float [int]]],
        donor_name: str,
        donor_id: int,
        exp_df: pd.DataFrame,
        num_workers: int,
        plot = False,
        plot_format: str = "pdf",
):

    default_kernel = max(1, n_timepoints // 100)
    df_output_name = f"dlc_calibration_{donor_name}_scores.tsv"
    best_fit_dir = os.path.join(output_dir, "best_fit_plots")
    scores_plot_dir = os.path.join(output_dir, "scores_plots")
    os.makedirs(best_fit_dir, exist_ok=True)
    os.makedirs(scores_plot_dir, exist_ok=True)

    if len(dlc_mat_list) > 1000 and plot:
        plot_fit = False
    else:
        plot_fit = plot


    # Parallel section
    res = {}
    fn = partial(
        process_single_dlc,
        df_params=df_params,
        default_kernel=default_kernel,
        changing_params=changing_params,
        donor_id=donor_id,
        donor_name=donor_name,
        exp_df=exp_df,
        output_dir=output_dir,
        n_timepoints=n_timepoints,
        plot_fit=plot_fit,
        plot_score=plot,
        plot_format=plot_format,
    )

    n_valid = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(fn, item) for item in dlc_mat_list]
        for f in tqdm(as_completed(futures), total=len(futures),
                      desc=f"[DLC Calibration]".ljust(18), colour="green", ncols=120):
            simu, result, v = f.result()
            if v > 0:
                n_valid += v
                res[simu] = result

    # ---------------------------
    # Rank simulations
    # -----------------------------

    if n_valid == 0:
        print(f"No simulation where good enough to form a solid dataframe for further analysis")
        return


    df_fit = utils.rank_simulations(
        res,
        criteria=[
            ('n_pass', 'descending'),
            ("score_sum", 'ascending'),
            ('score_peak_level', 'ascending'),
            ('score_peak_time', 'ascending'),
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
    # Convert scores columns to numeric
    d_cols = [c for c in df_fit.columns if c.startswith("score_")]
    df_fit[d_cols] = df_fit[d_cols].apply(
        lambda s: pd.to_numeric(s, errors="coerce")
    )

    # ---------------------------
    # Plot results
    # -----------------------------
    n_params = len(changing_params)
    if n_params > 3:
        print("Cannot plot scores fitting results if there are more than 3 parameters of interest"
              " cause of too many combinations to compute.")

    elif n_params < 2:
        print("Not enough parameters of interest to plot score fitting results.")

    else:
        criterias = [
            ('n_pass', 'descending'),  # Number of successful passes
            ('score_sum', 'ascending'),
            ('score_peak_time', 'ascending'),
            ('score_peak_level', 'ascending'),
            ('fit_r2', 'descending'),
            ('fit_nmse', 'ascending'),
        ]
        if n_params == 2:
            k1, k2 = list(changing_params.keys())
            plot_2d_scores_fitting(
                df=df_fit,
                output_dir=output_dir,
                k1=k1,
                k2=k2,
                typ="dlc",
                criteria=criterias,
                top_n=10,
                plot_format=plot_format,
            )

        else:
            p = list(changing_params.keys())
            comb = [(p[i], p[j]) for i in range(n_params) for j in range(i + 1, n_params)]
            for k1, k2 in comb:
                k3 = [k for k in p if k not in (k1, k2)][0] if n_params == 3 else None
                for k3_val in sorted(df_fit[k3].unique()):
                    plot_2d_scores_fitting(
                        df=df_fit,
                        output_dir=output_dir,
                        k1=k1,
                        k2=k2,
                        k3=k3,
                        k3_val=k3_val,
                        typ="dlc",
                        criteria=criterias,
                        top_n=10,
                        plot_format=plot_format,
                    )


    scores_metrics = [c for c in df_fit.columns if c.startswith("score")]
    top = 15
    print(f"[DLC Calibration] Plotting scores profiles for top {top} simulations ...")
    plot_scores_profile(
        df=df_fit,
        output_path=os.path.join(output_dir, f"scores_dlc_top_{top}.{plot_format}"),
        top_n=top,
        criteria=scores_metrics
    )



def calib_dle(
        records_stats_list: List[Tuple[int, pd.DataFrame]],
        n_timepoints: int,
        n_cells: int,
        changing_params: Dict[str, List[float]],
        df_params: pd.DataFrame,
        output_dir: str,
        donor_name: str,
        exp_df: pd.DataFrame,
        num_workers: int,
        plot: bool = False,
        plot_format: str = "pdf",
        ks_threshold: float = 0.3
) -> None:

    df_output_name = f"dle_calibration_{donor_name}_scores.tsv"
    output_path = os.path.join(output_dir, df_output_name)
    scores_plot_dir = os.path.join(output_dir, "scores_plots")
    os.makedirs(scores_plot_dir, exist_ok=True)

    res = {}
    fn = partial(
        process_single_dle,
        df_params=df_params,
        changing_params=changing_params,
        donor_name=donor_name,
        n_timepoints=n_timepoints,
        n_cells=n_cells,
        exp_df=exp_df,
        output_dir=output_dir,
        plot=plot,
        plot_format=plot_format,
        ks_threshold=ks_threshold,
    )

    n_valid = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(fn, item) for item in records_stats_list]
        for f in tqdm(as_completed(futures), total=len(futures),
                      desc=f"[DLE Calibration]".ljust(18), colour="red", ncols=120):
            simu, result, v = f.result()
            if v > 0:
                n_valid += v
                res[simu] = result

    if n_valid == 0:
        print(f"No simulation passed the ks test with threshold: {ks_threshold}")
        print(f"Try with more simulation or by increasing the ks threshold")
        return

    # Ranking and export
    df_fit = utils.rank_simulations(
        res,
        criteria=[
            ('n_pass', 'descending'),
            ('score_sum', 'ascending'),
        ],
    )


    df_fit.to_csv(output_path, sep='\t', index=True)
    print(f"Saved calibration results to {output_path}")

    # ---------------------------
    # Filter DataFrame
    # -----------------------------
    # Convert scores columns to numeric
    d_cols = [c for c in df_fit.columns if c.startswith("score_")]
    df_fit[d_cols] = df_fit[d_cols].apply(
        lambda s: pd.to_numeric(s, errors="coerce")
    )

    # ---------------------------
    # Plot results
    # -----------------------------
    n_params = len(changing_params)
    if n_params > 3:
        print("Cannot plot scores fitting results if there are more than 3 parameters of interest"
              " cause of too many combinations to compute.")

    elif n_params < 2:
        print("Not enough parameters of interest to plot scores fitting results.")

    else:
        criterias = [
            ('n_pass', 'descending'),
            ('score_sum', 'ascending'),
        ]
        if n_params == 2:
            k1, k2 = list(changing_params.keys())
            plot_2d_scores_fitting(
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
                    plot_2d_scores_fitting(
                        df=df_fit,
                        output_dir=output_dir,
                        k1=k1,
                        k2=k2,
                        k3=k3,
                        k3_val=k3_val,
                        typ="dle",
                        criteria=criterias,
                        top_n=10,
                        plot_format=plot_format,
                    )

    scores_metrics = [c for c in df_fit.columns if c.startswith("score")]
    top = 15
    print(f"[DLE Calibration] Plotting scores profiles for top {top} simulations ...")
    plot_scores_profile(
        df=df_fit,
        output_path=os.path.join(output_dir, f"scores_dlc_top_{top}.{plot_format}"),
        top_n=top,
        criteria=scores_metrics
    )


def main(
    dlc_mat_list: List[Tuple[int, np.ndarray]],
    records_stats_list: List[Tuple[int, pd.DataFrame]],
    df_params: pd.DataFrame,
    dlc_dir: str,
    dle_dir: str,
    n_timepoints: int,
    n_cells: int,
    changing_params: Dict[str, List[float | int]],
    donor_name: str,
    donor_id: int,
    exp_df_dlc: pd.DataFrame,
    ks_threshold: float,
    exp_df_dle: pd.DataFrame,
    num_workers: int = 1,
    plot=True,
    plot_format: str = "pdf",
    do_calib_dlc: bool = True,
    do_calib_dle: bool = True
):

    print(f"Starting calibration for donor {donor_name} (ID: {donor_id})...")
    if do_calib_dlc:
        print("DLC calibration...")
        calib_dlc(
                dlc_mat_list=dlc_mat_list,
                df_params=df_params,
                output_dir=dlc_dir,
                n_timepoints=n_timepoints,
                changing_params=changing_params,
                donor_name=donor_name,
                donor_id=donor_id,
                exp_df=exp_df_dlc,
                num_workers=num_workers,
                plot=plot,
                plot_format=plot_format,
            )

    if do_calib_dle:
        print("DLE calibration...")
        calib_dle(
            records_stats_list=records_stats_list,
            n_timepoints=n_timepoints,
            n_cells=n_cells,
            changing_params=changing_params,
            df_params=df_params,
            output_dir=dle_dir,
            donor_name=donor_name,
            exp_df=exp_df_dle,
            num_workers=num_workers,
            plot=plot,
            plot_format=plot_format,
            ks_threshold=ks_threshold
        )
