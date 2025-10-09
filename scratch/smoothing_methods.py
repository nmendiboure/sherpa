#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator, CubicSpline, UnivariateSpline


def dlc_like(x: np.ndarray,
             A: float = 0.012,      # niveau de plateau ~ pic (≈ 1.2e-2)
             t0: float = 1800,      # centre de la montée sigmoïde
             k: float = 0.004,      # raideur de la montée
             decay_start: float = 6000,
             tau_decay: float = 8000,
             bumps=((3000, 700, 0.0020),
                    (5000, 600, 0.0025),
                    (6500, 500, 0.0015)),
             ripple_amp: float = 6e-4,
             ripple_per: float = 450.0,
             ripple_amp2: float = 3e-4,
             ripple_per2: float = 150.0) -> np.ndarray:
    """
    Courbe synthétique ressemblant à un agrégat DLC:
    - montée logistique -> plateau
    - quelques bosses locales (gaussiennes)
    - décroissance lente après `decay_start`
    - ondulations fines (ripple)
    Les valeurs sont ~[0, 0.014].
    """
    x = np.asarray(x, dtype=float)

    # Montée logistique (phase d'apparition)
    rise = A / (1.0 + np.exp(-k * (x - t0)))

    # Bosses locales sur le plateau (événements transitoires)
    gauss = np.zeros_like(x, dtype=float)
    for mu, sigma, amp in bumps:
        gauss += amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    # Décroissance lente (enveloppe) après une certaine borne
    decay = np.ones_like(x)
    mask = x > decay_start
    decay[mask] = np.exp(-(x[mask] - decay_start) / tau_decay)

    # Micro-ondulations (bruit “physiologique” structuré)
    ripple = (ripple_amp * np.sin(2 * np.pi * x / ripple_per) +
              ripple_amp2 * np.sin(2 * np.pi * x / ripple_per2))

    y = (rise + gauss) * decay + ripple

    # Pas de valeurs négatives
    return np.clip(y, 0.0, None)


def add_measurement_noise(y: np.ndarray, sigma: float = 3.5e-4, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(y + rng.normal(0.0, sigma, size=y.size), 0.0, None)

# -------------------------------
# 1. Generate synthetic noisy data
# -------------------------------
np.random.seed(42)

x = np.arange(0, 12001)                        # comme ta figure
y_true  = dlc_like(x)
y_noisy = add_measurement_noise(y_true, sigma=3.5e-4, seed=1)
y = y_true + y_noisy


# -------------------------------
# 2. Fit with different methods
# -------------------------------
x_eval = np.linspace(x.min(), x.max(), 400)  # smaller n_eval → visible shape

# PCHIP
pchip = PchipInterpolator(x, y)
y_pchip = pchip(x_eval)

# Natural spline
natural = CubicSpline(x, y, bc_type='natural')
y_nat = natural(x_eval)

# Smoothing spline
spline = UnivariateSpline(x, y, s=len(x) * 0.002)
y_smooth = spline(x_eval)

# Polynomial fits
polyfits = {}
for deg in [2, 3, 4]:
    coeffs = np.polyfit(x, y, deg)
    polyfits[deg] = np.polyval(coeffs, x_eval)

import matplotlib.patheffects as pe

plt.figure(figsize=(10, 6))

# --- raw : visible mais discret
plt.plot(x, y, color="0.3", lw=1.1, alpha=0.6, label="Raw noisy data", zorder=1)

# --- PCHIP : très visible (marqueurs + stroke blanc + au-dessus)
pchip_line, = plt.plot(
    x_eval, y_pchip,
    color="#1B5E20", lw=1.6, label="PCHIP (shape-preserving)", alpha=0.68,
    zorder=5,
)
pchip_line.set_path_effects([pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()])

# --- Natural cubic spline : lisse, sans marqueur, couleur chaude
plt.plot(
    x_eval, y_nat,
    color="#EF6C00", lw=1.8, ls="-", label="Natural cubic spline",
    alpha=0.95, zorder=3
)

# --- Smoothing spline : bleu en tirets longs
plt.plot(
    x_eval, y_smooth,
    color="#1565C0", lw=2.0, ls=(0, (6, 2)), label="Smoothing spline",
    zorder=4
)

# --- Polynomials : styles bien distincts
poly_styles = {
    2: dict(color="#C2185B", ls="--"),
    3: dict(color="#7B1FA2", ls=(0, (3, 2))),
    4: dict(color="#512DA8", ls=":"),
}
for deg, y_fit in polyfits.items():
    st = poly_styles[deg]
    plt.plot(x_eval, y_fit, lw=1.7, label=f"Polynomial deg {deg}", zorder=2, **st)

plt.title("Comparison of smoothing/interpolation methods", fontsize=14, pad=12)
plt.xlabel("x (time or index)")
plt.ylabel("Aggregated proportion")
plt.legend(frameon=True, fontsize=9, loc="upper left")
plt.grid(True, alpha=0.22)
plt.tight_layout()
plt.show()
