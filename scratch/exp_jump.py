#!/usr/bin/env python3
# plot_kcis_ktrans.py
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import argparse

def exp_model(t, alpha, lambd, beta):
    return alpha * np.exp(-lambd * t) + beta

def main():
    ap = argparse.ArgumentParser(description="Plot kcis(t) and ktrans(t) from an exponential fit.")
    ap.add_argument("--t-start", type=int, default=0, help="Start time (inclusive)")
    ap.add_argument("--t-end",   type=int, default=12000, help="End time (inclusive)")
    ap.add_argument("--n-timepoints", type=int, default=12000, help="Total timepoints for the plot")
    ap.add_argument("--kjump", type=float, default=0.01, help="Base jump rate (scales probabilities)")
    args = ap.parse_args()

    # --- Experimental anchor points (same as your snippet) ---
    t_points = np.linspace(args.t_start, args.t_end, 5, dtype=int)
    p_cis_targets = np.array([0.99, 0.4, 0.25, 0.2, 0.15], dtype=float)

    # --- Fit exponential model to targets ---
    p0 = [1.0, 5e-4, 0.05]
    bounds = ([0.0, 0.0, 0.0], [1.5, 1.0, 1.0])
    (alpha, lambd, beta), _ = curve_fit(exp_model, t_points, p_cis_targets, p0=p0, bounds=bounds)

    # --- Evaluate on a dense time axis ---
    t = np.linspace(args.t_start, args.t_end, args.n_timepoints)
    p_cis = np.clip(exp_model(t, alpha, lambd, beta), 0.0, 1.0)
    p_trans = 1.0 - p_cis

    kcis_t = np.clip(args.kjump * p_cis, 0.0, 1.0)
    ktrans_t = np.clip(args.kjump * p_trans, 0.0, 1.0)

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t, kcis_t, label=r"$k_{\mathrm{cis}}(t)$")
    ax.plot(t, ktrans_t, label=r"$k_{\mathrm{trans}}(t)$", linestyle="--")
    ax.scatter(t_points, args.kjump * p_cis_targets, s=40, marker="o", label="anchors (kcis targets)")

    ax.set_xlabel("Time")
    ax.set_ylabel("Rate")
    ax.set_title(
        rf"Exponential fit → $p_{{cis}}(t)=\alpha e^{{-\lambda t}}+\beta$  "
        rf"($\alpha={alpha:.3f}$, $\lambda={lambd:.4g}$, $\beta={beta:.3f}$, $k_{{jump}}={args.kjump}$)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()

