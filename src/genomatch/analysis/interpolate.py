from __future__ import annotations

from typing import List, Dict, Any, Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import convolve


# -----------------------------------------------------------------------------
# Fitting functions
# -----------------------------------------------------------------------------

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



# -----------------------------------------------------------------------------
# Main routine
# -----------------------------------------------------------------------------

def find_best_fit(
    mat: np.ndarray,
    kernel_size: int = None,
    plot: bool = False
) -> Dict[str, Any]:
    """
    Fit multiple models (2nd–4th degree polynomials, exp, gauss) to a single donor trace.

    Parameters
    ----------
    mat : 1D array of length n_timepoints
        Raw trace for one donor.
    kernel_size : int, optional
        Smoothing window size; defaults to n_timepoints // 100.
    plot : bool
        If True, plots raw, smoothed, and all model fits in one figure.

    Returns
    -------
    dict
        {'name': best_model, 'params': popt, 'mse': float, 'kernel_size': int}
    """
    n_tp = mat.shape[0]
    if kernel_size is None:
        kernel_size = max(1, n_tp // 100)

    # Smooth the trace
    kernel = np.ones(kernel_size, dtype=float) / kernel_size
    smoothed = convolve(mat, kernel, mode='same')
    x = np.arange(n_tp)

    # Define candidate functions and initial guesses
    models = {}
    for deg in range(2, 5):  # 2nd, 3rd, 4th degree
        name = f"poly_{deg}th"
        func = poly_func_generator(deg)
        # p0: mean for constant term, 1 for linear, zeros otherwise
        p0 = [np.mean(smoothed)] + [1.0 if i == 1 else 0.0 for i in range(1, deg + 1)]
        models[name] = (func, p0)

    models['exp'] = (func_exp, [np.min(smoothed), np.ptp(smoothed), -0.01])
    models['gauss'] = (func_gauss, [np.min(smoothed), np.ptp(smoothed), np.argmax(smoothed), n_tp / 4])

    best = {'name': None, 'params': None, 'mse': np.inf, 'kernel_size': kernel_size}

    # Fit and select best
    for name, (func, p0) in models.items():
        try:
            popt, _ = curve_fit(func, x, smoothed, p0=p0, maxfev=10000)
            fit = func(x, *popt)
            mse = np.mean((smoothed - fit) ** 2)
            if mse < best['mse']:
                best = {'name': name, 'params': popt, 'mse': mse, 'kernel_size': kernel_size}
        except Exception:
            continue

    # Single-figure diagnostic plot
    if plot:
        plt.figure(figsize=(10, 6))
        plt.plot(x, mat, label='Raw', alpha=0.3, color="blue")
        plt.plot(x, smoothed, label=f'Smoothed (k={kernel_size})', linewidth=2, color="darkblue")
        for name, (func, _) in models.items():
            try:
                popt = best['params'] if name == best['name'] else curve_fit(func, x, smoothed, p0=models[name][1], maxfev=10000)[0]
                style = '-' if name == best['name'] else '--'
                plt.plot(x, func(x, *popt), linestyle=style, label=f"{name}{' (best)' if name==best['name'] else ''}")
            except Exception:
                continue
        plt.title(f"Best: {best['name']} (MSE={best['mse']:.2e}), kernel={kernel_size}")
        plt.xlabel('Timepoint')
        plt.ylabel('Value')
        plt.legend()
        plt.tight_layout()
        plt.show()

    return best

# -----------------------------------------------------------------------------
# Script entry point (optional convenience)
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # Example usage

    # Load your data
    npz_path = "/home/adminico/Documents/projects-data/genomatch/outputs/2025-04-08-10-39-38/3144911848/records/LY_aggregated.npz"
    data = np.load(npz_path)

    best = find_best_fit(data, kernel_size=120, plot=True)
    print("Global best fit:", best)
