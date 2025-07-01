from __future__ import annotations

import os
from typing import List, Dict, Any, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit
from scipy.signal import convolve


# -----------------------------------------------------------------------------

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
        Calibration DataFrame with columns ['time', 'mean', 'sd'].
    decimals
        Number of decimal places to round the output z-scores.

    plot_path : str, optional
        If provided, save a plot visualizing the calibration z-scores.
    Returns
    -------
    Dict[str, float]
    """
    n = fitted.size
    denom = n - 1

    # 1) Calibration z-score (sum of squared z's at each timepoint)
    z_calib_vals = []
    for _, row in df_calib.iterrows():
        t, m, s = row['time'], row['mean'], row['sd']
        idx = int(t * denom)
        z_calib_vals.append((fitted[idx] - m) / s)
    calibration_z = float(np.sum(np.square(z_calib_vals)))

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
        exp_peak_frac = df_calib['time'].iloc[exp_peak_id]
        exp_peak_val = df_calib['mean'].iloc[exp_peak_id]
        exp_peak_sd = df_calib['sd'].iloc[exp_peak_id]

        # Level z-score against calibration mean/sd
        level_z = (simu_peak_val - exp_peak_val) / exp_peak_sd

        # Timing z-score: map ±0.15 window to ±2σ => σ = 0.075
        simu_peak_tp_frac = simu_peak_idx / denom
        timing_sd = 0.15
        timing_z = (simu_peak_tp_frac - exp_peak_frac) / timing_sd

        level_z = float(np.square(level_z))
        timing_z = float(np.square(timing_z))
    else:
        level_z = 0.0
        timing_z = 0.0

    z_all = np.sum([calibration_z, timing_z, level_z])

    # Optional plot
    if plot_path:
        x_fitted = np.linspace(0, 1, n)
        fitted_func = interp1d(x_fitted, fitted)
        df_calib_scaled = df_calib.copy()
        df_calib_scaled["time"] = df_calib_scaled["time"] / df_calib_scaled["time"].max()
        fitted_at_exp_times = fitted_func(df_calib_scaled["time"])

        plt.figure(figsize=(10, 7))
        plt.errorbar(df_calib_scaled["time"], df_calib_scaled["mean"], yerr=df_calib_scaled["sd"],
                     fmt='o', capsize=4, label="Experimental", zorder=2, lw=2)
        plt.plot(x_fitted, fitted, label="Fitted polynomial", color='orange', alpha=0.8, zorder=1, lw=2.5)

        for x, y_true, y_fit, z in zip(df_calib_scaled["time"], df_calib_scaled["mean"], fitted_at_exp_times, z_calib_vals):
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

    return {
        "z_calibration": round(calibration_z, decimals),
        "z_peak_time": round(timing_z, decimals),
        "z_peak_level": round(level_z, decimals),
        "z_all": round(z_all, decimals)
    }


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


def get_filament_info(yaml_data) -> dict[str, any]:
    """
    Returns the filament information from the YAML data.
    """
    filament_name = yaml_data["filament"]["name"]
    filament_length = len(yaml_data["filament"]["sequence"])
    filament_pos = yaml_data["filament"]["dsb_pos"]

    return {
        "name": filament_name, "size": filament_length, "pos": filament_pos
    }


def get_donors_info(yaml_data, dsb_chr: int = 5) -> dict[int, dict[str, any]]:
    """
    Returns the donor information from the YAML data.
    """

    donors = yaml_data["donors"]
    donors_info = {}

    for iid, donor in enumerate(donors):
        donor_name = donor["name"]
        donor_chr = donor["chr"]
        donor_start = donor["start"]
        donor_end = donor["end"]
        donor_strand = donor["strand"]
        if donor_chr == dsb_chr:
            donor_type = "intra"
        else:
            donor_type = "inter"

        donor_info = {
            "name": donor_name,
            "chr": donor_chr,
            "start": donor_start,
            "end": donor_end,
            "strand": donor_strand,
            "type": donor_type
        }
        donors_info[iid] = donor_info

    return donors_info


### UNMAINTENED : WILL BE REMOVED SOON  #####

# def get_stats_columns(donors: dict) -> list[str]:
#     columns = [
#         "uid",
#         "n_mh_associations",
#         "n_mh_dissociations",
#         "n_dloops_formations",
#         "n_dloops_disruptions",
#         "n_attempts",
#         "first_dloop_time",
#         "dloops_size"
#         "n_mobility",
#         "n_contacts_cis",
#         "n_contacts_trans",
#         "n_time_spent_cis",
#         "n_time_spent_trans",
#         "recomb_time",
#         "recomb_rate",
#         "recomb_intra_rate",
#         "recomb_inter_rate",
#         "recomb_homologous_rate",
#         "recomb_heterologous_rate",
#         ""
#     ]
#
#     for donor in donors:
#         columns.append(f"{donor}_contacts")
#         columns.append(f"{donor}_dloops")
#         columns.append(f"{donor}_recomb_rate")
#         columns.append(f"{donor}_plateau_level")
#         columns.append(f"{donor}_plateau_duration")
#         columns.append(f"{donor}_plateau_threshold")
#         columns.append(f"{donor}_plateau_smoothing")
#         columns.append(f"{donor}_plateau_start")
#         columns.append(f"{donor}_plateau_end")
#
#     return columns

### UNMAINTENED : WILL BE REMOVED SOON  #####

# def get_stats(simulation_path: str, yaml_data, filament: dict, donors: dict) -> pd.DataFrame:
#     """
#     Returns a DataFrame with the outputs of the simulation.
#     """
#
#     columns = get_stats_columns(donors)
#
#     uid: int = int(simulation_path.split("/")[-1])
#     records_dir = os.path.join(simulation_path, "records")
#     stats_path = os.path.join(records_dir, f"{filament['name']}_stats.tsv")
#     npz_path = os.path.join(records_dir, f"{filament['name']}_aggregated.npz")
#
#     params = yaml_data["parameters"]
#     n_cells = params["n_cells"]
#
#     npz_aggr = np.load(npz_path)
#     dlc_array = npz_aggr["aggr_dlc"][0]
#     bins_contacts = npz_aggr["bins_contacts"][0]
#
#     df_stats = pd.read_csv(stats_path, sep="\t", index_col=0, header=0)
#
#     #  all the simulation are not lasting the same time
#     # We need to normalize the time of the simulation for some attribute
#     # to be able to compare them
#     T: int = params["n_timepoints"]
#     n_timepoints = df_stats.loc['recomb_t', :]
#     n_timepoints = n_timepoints.fillna(T).astype(int)
#     t_normfactor = n_timepoints / T
#
#     cell_succeed_dloops = np.where(df_stats.loc["n_dloops", :].astype(int) > 0)[0]
#     cell_succeed_recomb = np.where(df_stats.loc["recomb_t", :].fillna(0).astype(int) > 0)[0]
#
#     #  Getting the attr from the stats file
#     # We need to normalize the time of the simulation for some attribute
#     n_mh_associations = df_stats.loc["n_kon", :].astype(int) * t_normfactor
#     n_mh_dissociations = df_stats.loc["n_koff1", :].astype(int) * t_normfactor
#     n_dloops_formations = df_stats.loc["n_dloops", :].astype(int) * t_normfactor
#     n_attemps = df_stats.loc["n_attempts", :].astype(int) * t_normfactor
#     n_dloops_disruptions = df_stats.loc["n_koff2"].iloc[cell_succeed_dloops].astype(int) * t_normfactor
#     n_mobility = df_stats.loc["n_moves", :].astype(int) * t_normfactor
#
#     dloops_formation_rate = len(cell_succeed_dloops) / n_cells
#
#     dloops_sizes = df_stats.loc["avg_dloop_size", :].iloc[cell_succeed_dloops].astype(int)
#     hm_dloops_sizes = df_stats.loc["avg_homologous_dloop_size", :].iloc[cell_succeed_dloops].fillna(0).astype(int)
#     ht_dloops_sizes = df_stats.loc["avg_heterologous_dloop_size", :].iloc[cell_succeed_dloops].fillna(0).astype(int)
#
#     time_1st_dloop = df_stats.loc["t_1st_dloop", :].iloc[cell_succeed_dloops].astype(int)
#     time_1st_homologous_dloop = df_stats.loc["t_1st_homologous_dloop", :].iloc[cell_succeed_dloops].fillna(0).astype(
#         int)
#     time_1st_heterologous_dloop = df_stats.loc["t_1st_heterologous_dloop", :].iloc[cell_succeed_dloops].fillna(
#         0).astype(int)
#
#     recomb_time = df_stats.loc["recomb_t", :].iloc[cell_succeed_recomb].astype(int)
#     n_recomb = len(cell_succeed_recomb)
#     recomb_rate = n_recomb / n_cells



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


def rank_simulations(
    records: Dict[any, any],
    criteria: List[Tuple[str, str]],
) -> pd.DataFrame:
    """
    Sort a list of dict-records by given criteria.
    - criteria: in the forme list (criteria, ascending / descending)
    """
    df = pd.DataFrame(records).T

    # Sort by criteria
    cols = []
    ascend = []
    for col, order in criteria:
        if order not in ('ascending', 'descending'):
            raise ValueError(f"Invalid order '{order}' for column '{col}'. Use 'ascending' or 'descending'.")
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in records.")
        cols.append(col)
        ascend.append(order == 'ascending')

    sorted_df = df.sort_values(by=cols, ascending=ascend, kind='mergesort')
    return sorted_df



