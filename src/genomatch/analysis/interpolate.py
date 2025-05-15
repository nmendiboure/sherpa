from typing import List

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import convolve


# -----------------------------------------------------------------------------
# Fitting functions
# -----------------------------------------------------------------------------

def func_2nd_degree(x, *params):
    """Second-degree polynomial: a + bx + cx²"""
    return params[0] + params[1] * x + params[2] * x ** 2


def func_3rd_degree(x, *params):
    """Third-degree polynomial: a + bx + cx² + dx³"""
    return params[0] + params[1] * x + params[2] * x ** 2 + params[3] * x ** 3


def func_exp(x, *params):
    """Shifted exponential: a + b · exp(c · x) with overflow protection"""
    capped_arg = np.clip(params[2] * x, -700, 700)
    return params[0] + params[1] * np.exp(capped_arg)


def func_gauss(x, *params):
    """Gaussian: a + b · exp(-0.5 ((x − µ)/σ)²)"""
    return params[0] + params[1] * np.exp(-0.5 * ((x - params[2]) / params[3]) ** 2)


# -----------------------------------------------------------------------------
# Main routine
# -----------------------------------------------------------------------------

def find_best_fit(
        npz_path: str,
        i_donor: int,
        kernel_sizes : List[int] = None,
        plot: bool = False
):
    """Return the best-fitting analytic form for a donor trace.

    Parameters
    ----------
    npz_path : str
        Path to the .npz file containing an ``aggr_dlc`` array.
    i_donor : int
        Index of the donor in the first dimension of ``aggr_dlc``.
    kernel_sizes : list of int
        List of kernel sizes to test for convolution
    plot : bool, default False
        If *True*, show diagnostic plots for each kernel size.

    Returns
    -------
    dict
        A dictionary with keys ``name`` (str), ``params`` (tuple),
        ``mse`` (float) and ``kernel_size`` (int) describing the global best
        fit across all tested kernel sizes.
    """

    # ---------------------------------------------------------------------
    # Load data
    # ---------------------------------------------------------------------
    data = np.load(npz_path)
    if "aggr_dlc" not in data:
        raise KeyError("Key 'aggr_dlc' not found in the npz file. Available keys: " f"{list(data.keys())}")
    mat = data["aggr_dlc"][i_donor]

    # ---------------------------------------------------------------------
    # Define kernels and candidate models
    # ---------------------------------------------------------------------
    fitting_functions = {
        "2nd_degree": (func_2nd_degree, [np.mean(mat), 1, 0.01]),
        "3rd_degree": (func_3rd_degree, [np.mean(mat), 1, 1, 0.01]),
        "exp": (func_exp, [np.min(mat), np.max(mat) - np.min(mat), -0.01]),
        "gauss": (func_gauss, [np.min(mat), np.max(mat) - np.min(mat), np.argmax(mat), len(mat) // 4]),
    }

    if kernel_sizes is None:
        kernel_sizes = [5, 10, 100, 250, 500, 1000, 2000]

    # Prepare plotting grid once, if requested
    if plot:
        ncol = 3
        nrow = len(kernel_sizes) // ncol + (len(kernel_sizes) % ncol > 0)

        fig, axes = plt.subplots(nrow, ncol, figsize=(24, 16))
        axes = axes.flatten()

    # Track the overall best model across kernel sizes
    global_best = {"name": None, "params": None, "mse": np.inf, "kernel_size": None}

    for idx, kernel_size in enumerate(kernel_sizes):
        kernel = np.ones(kernel_size, dtype=float) / kernel_size
        convolved = convolve(mat, kernel, mode="same")

        local_best_name = None
        local_best_params = None
        local_best_mse = np.inf

        # -----------------------------------------------------------------
        # Fit each candidate model to the smoothed trace
        # -----------------------------------------------------------------
        for name, (func, p0) in fitting_functions.items():
            try:
                popt, _ = curve_fit(func, np.arange(len(convolved)), convolved, p0=p0, maxfev=10000)
                fitted = func(np.arange(len(convolved)), *popt)
                mse = np.mean((convolved - fitted) ** 2)
            except Exception:
                mse, popt = np.inf, None

            if mse < local_best_mse:
                local_best_name, local_best_params, local_best_mse = name, popt, mse

            # Store global best if this one beats it
            if mse < global_best["mse"]:
                global_best = {
                    "name": name,
                    "params": popt,
                    "mse": mse,
                    "kernel_size": int(kernel_size),
                }

        # -----------------------------------------------------------------
        # Diagnostic plots for this kernel size
        # -----------------------------------------------------------------
        if plot:
            ax = axes[idx]
            ax.plot(convolved, label="Convolved", linewidth=1, color="black")
            for name, (func, _) in fitting_functions.items():
                # Skip models that failed on this kernel size
                if name == local_best_name or name not in fitting_functions:
                    pass
                try:
                    fitted = func(np.arange(len(convolved)), *curve_fit(func, np.arange(len(convolved)), convolved, p0=fitting_functions[name][1], maxfev=10000)[0])
                    ax.plot(fitted, linestyle="--", label=name)
                except Exception:
                    continue
            ax.set_title(f"Kernel={kernel_size}\nBest={local_best_name} (MSE={local_best_mse:.2e})")
            ax.set_xlabel("Frame")
            ax.set_ylabel("Value")
            ax.legend(fontsize="small")

    if plot:
        plt.tight_layout()
        plt.show()

    return global_best


# -----------------------------------------------------------------------------
# Script entry point (optional convenience)
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    best = find_best_fit(
        "/home/adminico/Documents/projects-data/genomatch/IFB/2025-05-13-10-07-32/935547775/records/LY_aggregated.npz",
        i_donor=0,
        plot=True,
    )
    print("Global best fit:", best)
