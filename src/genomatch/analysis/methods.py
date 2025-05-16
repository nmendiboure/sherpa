from __future__ import annotations

import os
from typing import List, Dict, Any, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import convolve

# -----------------------------------------------------------------------------

CALIBRATION_POINTS = [
    {'tp_fraction': 0.5, 'mean': 0.01078, 'sd': 0.004183},
    {'tp_fraction': 0.25, 'mean': 0.005641, 'sd': 0.002269},
    {'tp_fraction': 0.75, 'mean': 0.004597, 'sd': 0.002685},
]

# -----------------------------------------------------------------------------
def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - y_true.mean())**2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


def compute_nmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mse = np.mean((y_true - y_pred)**2)
    var = np.var(y_true)
    return mse / var if var > 0 else np.inf


def compute_z_value(
    fitted: np.ndarray,
    feature: Dict[str, Any]
) -> float:
    """
    Compute a combined z-score for a fitted curve against calibration points,
    optionally incorporating a detected feature (maxima or inflection).

    Parameters
    ----------
    fitted : np.ndarray
        Array of fitted values of length n.
    feature : dict
        Output of poly_features_from_coeffs, containing:
          - 'maxima': list of (idx, value) tuples
          - 'inflections': list of x positions

    Returns
    -------
    float
        Sum of squared z-scores for value errors at calibration fractions,
        plus squared timing and level z-scores for the first maxima or inflection.
    """
    n = fitted.size
    denom = n - 1

    # 1) Value-based z-scores at calibration fractions
    z_values = []
    for pt in CALIBRATION_POINTS:
        idx = int(pt['tp_fraction'] * denom)
        z_values.append((fitted[idx] - pt['mean']) / pt['sd'])

    # 2) Determine peak or inflection
    peak_idx = None
    peak_val = None
    if feature.get('maxima'):
        peak_idx, peak_val = feature['maxima'][0]
    elif feature.get('inflections'):
        # take first inflection, round to nearest index
        peak_idx, peak_val  = feature['inflections'][0]

    # 3) Peak-based timing and level z-scores for 50% fraction
    z_time = 0.0
    z_level = 0.0
    if peak_idx is not None:
        # level error against 50% calibration mean/sd
        mu50, sd50 = next((p['mean'], p['sd'])
                           for p in CALIBRATION_POINTS
                           if p['tp_fraction'] == 0.5)
        z_level = (peak_val - mu50) / sd50

        # timing error: map ±0.15 window to ±2σ => σ = 0.075
        peak_frac = peak_idx / denom
        timing_sd = 0.125
        z_time = (peak_frac - 0.5) / timing_sd

    # 4) Sum of squared z-scores
    value_error = float(np.sum(np.square(z_values)))
    peak_error = z_time**2 + z_level**2 if peak_idx is not None else 0.0

    return value_error + peak_error


def find_best_fit(
    mat: np.ndarray,
    kernel_size: int = None,
    plot: bool = False,
    R2_MIN: float = 0.5,
    NMSE_MAX: float = 0.5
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
          R² < 0 means it’s worse than a constant predictor at μ.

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
        **{f'poly_{d}th': (poly_func_generator(d),
                          [sm.mean()] + [0.0]*d)
           for d in (2,3,4)}
    }

    # 3) Fit & collect metrics
    x = np.arange(n)
    best: Dict[str, Any] = {
        'fit_func': None,
        'fit_params': None,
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
            mse  = np.mean((sm - fit)**2)
            r2   = compute_r2(sm, fit)
            nmse = compute_nmse(sm, fit)

            records.append({
                'fit_func': name, 'fit_params': popt,
                'fit_mse': mse, 'fit_r2': r2, 'fit_nmse': nmse
            })

            # candidate passes variance checks?
            if r2 >= R2_MIN and nmse <= NMSE_MAX and mse < best['fit_mse']:
                best.update({
                    'fit_func': name, 'fit_params': popt,
                    'fit_mse': mse, 'fit_r2': r2, 'fit_nmse': nmse
                })

        except Exception:
            continue

    # 4) Optionally, plot all fits
    if plot:
        plt.figure(figsize=(10,6))
        plt.plot(x, mat, alpha=0.3, label='Raw')
        plt.plot(x, sm,    linewidth=2, label=f'Smoothed (k={k})')
        for rec in records:
            style = '-' if rec['fit_func']==best['fit_func'] else '--'
            plt.plot(x, models[rec['fit_func']][0](x,*rec['fit_params']),
                     linestyle=style, label=f"{rec['fit_func']} (R2={rec['fit_r2']:.2f})")
        plt.title(f"Best: {best['fit_func']} ("
                  f"MSE={best['fit_mse']:.2e}, "
                  f"R²={best['fit_r2']:.2f}, "
                  f"NMSE={best['fit_nmse']:.2f})"
                  )
        plt.xlabel('Timepoint'); plt.ylabel('Value')
        plt.legend(); plt.tight_layout(); plt.show()

    return best

# def find_best_fit(
#     mat: np.ndarray,
#     kernel_size: int = None,
#     plot: bool = False
# ) -> Dict[str, Any]:
#     """
#     Fit multiple models (2nd–4th degree polynomials, exp, gauss) to a single donor trace.
#
#     Parameters
#     ----------
#     mat : 1D array of length n_timepoints
#         Raw trace for one donor.
#     kernel_size : int, optional
#         Smoothing window size; defaults to n_timepoints // 100.
#     plot : bool
#         If True, plots raw, smoothed, and all model fits in one figure.
#
#     Returns
#     -------
#     dict
#         {'name': best_model, 'params': popt, 'mse': float, 'kernel_size': int}
#     """
#
#     n_tp = mat.shape[0]
#     if kernel_size is None:
#         kernel_size = max(1, n_tp // 100)
#
#     # Smooth the trace
#     kernel = np.ones(kernel_size, dtype=float) / kernel_size
#     smoothed = convolve(mat, kernel, mode='same')
#     x = np.arange(n_tp)
#
#     # Define candidate functions and initial guesses
#     models = {}
#     for deg in range(2, 5):  # 2nd, 3rd, 4th degree
#         name = f"poly_{deg}th"
#         func = poly_func_generator(deg)
#         # p0: mean for constant term, 1 for linear, zeros otherwise
#         p0 = [np.mean(smoothed)] + [1.0 if i == 1 else 0.0 for i in range(1, deg + 1)]
#         models[name] = (func, p0)
#
#     models['exp'] = (func_exp, [np.min(smoothed), np.ptp(smoothed), -0.01])
#     models['gauss'] = (func_gauss, [np.min(smoothed), np.ptp(smoothed), np.argmax(smoothed), n_tp / 4])
#
#     best = {'fit_func': None, 'fit_params': None, 'fit_mse': np.inf, 'fit_kernel_size': kernel_size}
#
#     # Fit and select best
#     for name, (func, p0) in models.items():
#         try:
#             popt, _ = curve_fit(func, x, smoothed, p0=p0, maxfev=10000)
#             fit = func(x, *popt)
#             mse = np.mean((smoothed - fit) ** 2)
#             if mse < best['fit_mse']:
#                 best = {'fit_func': name, 'fit_params': popt, 'fit_mse': mse, 'fit_kernel_size': kernel_size}
#         except Exception:
#             continue
#
#     # Single-figure diagnostic plot
#     if plot:
#         plt.figure(figsize=(10, 6))
#         plt.plot(x, mat, label='Raw', alpha=0.3, color="blue")
#         plt.plot(x, smoothed, label=f'Smoothed (k={kernel_size})', linewidth=2, color="darkblue")
#         for name, (func, _) in models.items():
#             try:
#                 popt = best['fit_params'] if name == best['fit_func'] else curve_fit(func, x, smoothed, p0=models[name][1], maxfev=10000)[0]
#                 style = '-' if name == best['fit_func'] else '--'
#                 plt.plot(x, func(x, *popt), linestyle=style, label=f"{name}{' (best)' if name==best['fit_func'] else ''}")
#             except Exception:
#                 continue
#         plt.title(f"Best: {best['fit_func']} (MSE={best['fit_mse']:.2e}), kernel={kernel_size}")
#         plt.xlabel('Timepoint')
#         plt.ylabel('Value')
#         plt.legend()
#         plt.tight_layout()
#         plt.show()
#
#     return best


def func_exp(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """
    Exponential model: a + b * exp(c * x), with overflow protection.
    """
    capped = np.clip(c * x, -700, 700)
    return a + b * np.exp(capped)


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


def get_stats_columns(donors: dict) -> list[str]:
    columns = [
        "uid",
        "n_mh_associations",
        "n_mh_dissociations",
        "n_dloops_formations",
        "n_dloops_disruptions",
        "n_attempts",
        "first_dloop_time",
        "dloops_size"
        "n_mobility",
        "n_contacts_cis",
        "n_contacts_trans",
        "n_time_spent_cis",
        "n_time_spent_trans",
        "recomb_time",
        "recomb_rate",
        "recomb_intra_rate",
        "recomb_inter_rate",
        "recomb_homologous_rate",
        "recomb_heterologous_rate",
        ""
    ]

    for donor in donors:
        columns.append(f"{donor}_contacts")
        columns.append(f"{donor}_dloops")
        columns.append(f"{donor}_recomb_rate")
        columns.append(f"{donor}_plateau_level")
        columns.append(f"{donor}_plateau_duration")
        columns.append(f"{donor}_plateau_threshold")
        columns.append(f"{donor}_plateau_smoothing")
        columns.append(f"{donor}_plateau_start")
        columns.append(f"{donor}_plateau_end")

    return columns


def get_stats(simulation_path: str, yaml_data, filament: dict, donors: dict) -> pd.DataFrame:
    """
    Returns a DataFrame with the outputs of the simulation.
    """

    columns = get_stats_columns(donors)

    uid: int = int(simulation_path.split("/")[-1])
    records_dir = os.path.join(simulation_path, "records")
    stats_path = os.path.join(records_dir, f"{filament['name']}_stats.tsv")
    npz_path = os.path.join(records_dir, f"{filament['name']}_aggregated.npz")

    params = yaml_data["parameters"]
    n_cells = params["n_cells"]

    npz_aggr = np.load(npz_path)
    dlc_array = npz_aggr["aggr_dlc"][0]
    bins_contacts = npz_aggr["bins_contacts"][0]

    df_stats = pd.read_csv(stats_path, sep="\t", index_col=0, header=0)

    #  all the simulation are not lasting the same time
    # We need to normalize the time of the simulation for some attribute
    # to be able to compare them
    T: int = params["n_timepoints"]
    n_timepoints = df_stats.loc['recomb_t', :]
    n_timepoints = n_timepoints.fillna(T).astype(int)
    t_normfactor = n_timepoints / T

    cell_succeed_dloops = np.where(df_stats.loc["n_dloops", :].astype(int) > 0)[0]
    cell_succeed_recomb = np.where(df_stats.loc["recomb_t", :].fillna(0).astype(int) > 0)[0]

    #  Getting the attr from the stats file
    # We need to normalize the time of the simulation for some attribute
    n_mh_associations = df_stats.loc["n_kon", :].astype(int) * t_normfactor
    n_mh_dissociations = df_stats.loc["n_koff1", :].astype(int) * t_normfactor
    n_dloops_formations = df_stats.loc["n_dloops", :].astype(int) * t_normfactor
    n_attemps = df_stats.loc["n_attempts", :].astype(int) * t_normfactor
    n_dloops_disruptions = df_stats.loc["n_koff2"].iloc[cell_succeed_dloops].astype(int) * t_normfactor
    n_mobility = df_stats.loc["n_moves", :].astype(int) * t_normfactor

    dloops_formation_rate = len(cell_succeed_dloops) / n_cells

    dloops_sizes = df_stats.loc["avg_dloop_size", :].iloc[cell_succeed_dloops].astype(int)
    hm_dloops_sizes = df_stats.loc["avg_homologous_dloop_size", :].iloc[cell_succeed_dloops].fillna(0).astype(int)
    ht_dloops_sizes = df_stats.loc["avg_heterologous_dloop_size", :].iloc[cell_succeed_dloops].fillna(0).astype(int)

    time_1st_dloop = df_stats.loc["t_1st_dloop", :].iloc[cell_succeed_dloops].astype(int)
    time_1st_homologous_dloop = df_stats.loc["t_1st_homologous_dloop", :].iloc[cell_succeed_dloops].fillna(0).astype(
        int)
    time_1st_heterologous_dloop = df_stats.loc["t_1st_heterologous_dloop", :].iloc[cell_succeed_dloops].fillna(
        0).astype(int)

    recomb_time = df_stats.loc["recomb_t", :].iloc[cell_succeed_recomb].astype(int)
    n_recomb = len(cell_succeed_recomb)
    recomb_rate = n_recomb / n_cells


def func_gauss(x: np.ndarray, a: float, b: float, mu: float, sigma: float) -> np.ndarray:
    """
    Gaussian model: a + b * exp(-0.5 * ((x - mu) / sigma)^2).
    """
    return a + b * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def poly_features_from_coeffs(coeffs, x_domain):
    """
    Given coeffs = [a0, a1, a2, a3, a4] for
        f(x) = a0 + a1 x + … + a4 x^4
    and x_domain = (xmin, xmax),
    returns dict with:
      - 'maxima': list of (x, y) local maxima
      - 'minima': list of (x, y) local minima
      - 'inflections': list of x inflection points
    """
    # Build a Poly1d object (highest power first)
    p = np.poly1d(coeffs[::-1])  # reverse: [a4, a3, a2, a1, a0]

    # First and second derivatives
    dp = p.deriv(1)  # f'
    ddp = p.deriv(2)  # f''

    # Solve f'(x)=0 → up to 3 roots
    crit_pts = np.roots(dp)
    real_crit = crit_pts[np.isreal(crit_pts)].real

    maxima, minima = [], []
    for x0 in real_crit:
        if x_domain[0] <= x0 <= x_domain[1]:
            y0 = p(x0)
            # second‐derivative test
            if ddp(x0) < 0:
                maxima.append((x0, y0))
            elif ddp(x0) > 0:
                minima.append((x0, y0))

    # Solve f''(x)=0 → up to 2 inflections
    infl_pts = np.roots(ddp)
    real_infl = infl_pts[np.isreal(infl_pts)].real
    inflections = [(x0, p(x0)) for x0 in real_infl
                   if x_domain[0] <= x0 <= x_domain[1]]

    return {
        'maxima': sorted(maxima, key=lambda t: t[0]),
        'minima': sorted(minima, key=lambda t: t[0]),
        'inflections': sorted(inflections)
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



