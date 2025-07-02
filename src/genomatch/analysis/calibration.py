from __future__ import annotations

import os
from typing import Dict, Any, List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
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


def compute_z_value(
    fitted: np.ndarray,
    feature: Dict[str, Any],
    df_calib: pd.DataFrame,
    decimals: int = 6,
    plot_path: str = None,
    n_hours: int = 8,
) -> Dict[str, float]:
    """
    Compute three separate z-scores:
      1) calibration_z: sum of squared z-scores at each calibration point
      2) timing_z: z-score of peak/inflection timepoint vs. 50% fraction
      3) level_z: z-score of peak/inflection level vs. 50% calibration mean/sd

    Parameters
    ----------
    fitted : np.ndarray
        Fitted values of length n.
    feature : dict
        Output of poly_features_from_coeffs, containing:
          - 'maxima': list of (idx, value) tuples
          - 'inflections': list of x positions
    df_calib : pd.DataFrame
        Calibration DataFrame with columns ['time_frac', 'mean', 'sd'].
    decimals
        Number of decimal places to round the output z-scores.
    n_hours:
        Total number of hours we aim to simulate.

    plot_path : str, optional
        If provided, save a plot visualizing the calibration z-scores.
    Returns
    -------
    Dict[str, float]
    """
    n = fitted.size
    denom = n - 1

    z_res = {}

    # 1) Calibration z-score (sum of squared z's at each timepoint)
    z_calib_vals = []
    for _, row in df_calib.iterrows():
        t, m, s = row['time_frac'], row['mean'], row['sd']
        idx = int(t * denom)
        z = ((fitted[idx] - m) / s) ** 2 if s > 0 else np.nan
        i = int(row["time_hour"])
        z_res[f"z_calib_{i}_{n_hours}"] = z
        z_calib_vals.append(z)

    z_res["z_calib_sum"] = sum(z_calib_vals)

    # 2) Determine peak or inflection
    simu_peak_idx: Optional[int] = None
    simu_peak_val: Optional[float] = None
    if feature.get('maxima'):
        simu_peak_idx, simu_peak_val = feature['maxima'][0]
    elif feature.get('inflections'):
        # take first inflection, round to nearest index
        simu_peak_idx, simu_peak_val  = feature['inflections'][0]

    # 3) Timing and level z-scores for the 50% point
    if simu_peak_idx is not None:
        # find exact peak value
        exp_peak_id= df_calib['mean'].idxmax()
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

        plt.figure(figsize=(10, 7))
        plt.errorbar(df_calib_scaled["time_frac"], df_calib_scaled["mean"], yerr=df_calib_scaled["sd"],
                     fmt='o', capsize=4, label="Experimental", zorder=2, lw=2)
        plt.plot(x_fitted, fitted, label="Fitted polynomial", color='orange', alpha=0.8, zorder=1, lw=2.5)

        for x, y_true, y_fit, z in zip(df_calib_scaled["time_frac"], df_calib_scaled["mean"], fitted_at_exp_times, z_calib_vals):
            plt.annotate(
                "", xy=(x, y_fit), xytext=(x, y_true),
                arrowprops=dict(arrowstyle="<->", color="red", lw=2),
            )
            plt.text(x + 0.01, (y_true + y_fit) / 2,
                     f"z={z**2:.2f}",
                     color="red", fontsize=14, ha='left', va='center')

        plt.xlabel("Normalized Time", fontsize=16)
        plt.ylabel("DLC proportion Mean value ± SD", fontsize=16)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.title("Z-score Calibration Visualization")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(plot_path, bbox_inches='tight')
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


def main(
        batch_dir: str,
        donor_name: str,
        donor_id: int,
        exp_df: pd.DataFrame,
        verbose: bool = False,
        plot = False,
):

    # Load simulation identifiers
    params_tsv = os.path.join(batch_dir, 'parameters-space.tsv')
    df = pd.read_csv(params_tsv, sep='\t')
    all_uids = df['uid'].tolist()
    avail_uids = [int(d) for d in os.listdir(batch_dir) if (os.path.isdir(os.path.join(batch_dir, d))) and (d.isdigit())]
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {len(set(all_uids)-set(avail_uids))})")


    # prepare output directory
    output_dir = os.path.join(batch_dir, 'dlc_calibration')
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "best_fit_plots"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "z_score_plots"), exist_ok=True)

    # Load YAML configuration
    yaml_file = [f for f in os.listdir(batch_dir) if f.endswith('.yaml')][0]
    with open(os.path.join(batch_dir, yaml_file), 'r', encoding='utf-8') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    params = cfg['parameters']

    params_of_interest = utils.get_variable_params_from_dict(params)

    # Determine default kernel size
    n_tp = params['n_timepoints']
    default_kernel = max(1, n_tp // 100)

    # Metadata
    filament_name = cfg["filament"]["name"]

    # Process each simulation once
    res = {}
    for simu in avail_uids:
        s_params = {k: float(df[df['uid'] == simu][k].iloc[0]) for k in params_of_interest}

        res[simu] = {**s_params}

        npz_path = os.path.join(batch_dir, str(simu), 'records', f"{filament_name}_aggregated.npz")
        data = np.load(npz_path)
        aggr_dlc = data[f'aggr_dlc']  # shape: (n_donors, n_timepoints)

        # ---------------------------
        # Compute best fit
        # -----------------------------
        mat = aggr_dlc[donor_id]
        best_fit = find_best_fit(
            mat=mat,
            kernel_size=default_kernel,
            plot_path=os.path.join(output_dir, "best_fit_plots", f"{simu}_{donor_name}_best_fit.pdf") if plot else None,
        )

        if not isinstance(best_fit["fit_func"], str):
            features = {
                'maxima': np.nan,
                'minima': np.nan,
                'inflections': np.nan,
            }

            z_scores = {
                'z_calibration': np.nan,
                'z_peak_time': np.nan,
                'z_peak_level': np.nan,
            }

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
            z_scores = compute_z_value(
                fitted=fitted,
                feature=features,
                df_calib=exp_df,
                plot_path=os.path.join(output_dir, "z_score_plots", f"{simu}_{donor_name}_z_score.pdf") if plot else None,
            )


        # ----------------------------
        # Save results
        # ----------------------------
        res[simu].update(**best_fit, **features, **z_scores)

        if verbose:
            print(f"{simu} :: {donor_name} :: {best_fit['fit_func']}")

    # ---------------------------
    # Rank simulations
    # -----------------------------

    df_rank_inter = utils.rank_simulations(
        res,
        criteria=[
            ('z_calib_sum', 'ascending'),
            ('fit_r2', 'descending'),
            ("fit_nmse", 'ascending'),
        ],
    )

    df_rank_inter.drop(columns="fit_params", inplace=True)

    # Save results
    filename = f"dlc_calibration_{donor_name}_z_scores.tsv"
    rank_path = os.path.join(output_dir, filename)
    df_rank_inter.to_csv(rank_path, sep='\t', index=True)

if __name__ == '__main__':
    root_dir = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-04-29-13-46-42"

    # experimental point from WT DLC
    df_exp_dlc_1 = pd.DataFrame({
        "time_hour": [1, 2, 4, 6, 8],
        "time_frac": [0.125, 0.25, 0.5, 0.75, 1],
        "mean": [0.001305, 0.005641, 0.01078, 0.004597, 0.001573],
        "sd": [0.0009829, 0.002269, 0.004183, 0.002685, 0.0005268],
    })

    df_exp_dlc_2 = pd.DataFrame({
        "time_hour": [2, 3, 4, 6],
        "time_frac": [0.25, 0.375, 0.5, 0.75],
        "mean": [0.0045334, 0.0063874, 0.005572, 0.002889],
        "sd": [0.001061, 0.0012735, 0.001736, 0.00073327],
    })

    df_exp_dlc_merged = pd.DataFrame({
        "time_hour": [1, 2, 3, 4, 6, 8],
        "time_frac": [0.125, 0.25, 0.375, 0.5, 0.75, 1.0],
        "mean": [0.00105, 0.0045, 0.0064, 0.0056, 0.0029, 0.00096],
        "sd": [0.00098, 0.00106, 0.00127, 0.00174, 0.00073, 0.0005],
    })


    lys2 = (0, "lys2", df_exp_dlc_merged)


    main(
        batch_dir=root_dir,
        donor_id=lys2[0],
        donor_name=lys2[1],
        exp_df=lys2[2],
        verbose=True,
        plot=True
    )
