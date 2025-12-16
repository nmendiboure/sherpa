from __future__ import annotations

import math
import os
from concurrent.futures import as_completed, ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.ticker import ScalarFormatter
from scipy.interpolate import PchipInterpolator, interp1d, CubicSpline, UnivariateSpline
from scipy.signal import convolve
from tqdm import tqdm

import genomatch.analysis.surrogate as sg
import genomatch.utils as utils


# -----------------------------
# Utilities & math helpers
# -----------------------------


def _sigmoid_soft_penalty(n_pass: float, target: float, alpha: float = 0.5) -> float:
    """
    Smooth penalty in [0,1], larger when n_pass << target.
    - alpha controls steepness. Smaller alpha = smoother transition.
    - alpha=0.5 (softer than 0.75) avoids hammering near-threshold cases.
    """
    x = (target - float(n_pass))
    return 1.0 / (1.0 + math.exp(-alpha * x))


def _crps_like_shape_score(y: np.ndarray, y_ref: np.ndarray) -> float:
    """
    Simple CRPS-like shape score for transient proportions.
    - Build cumulative curves of both series (normalized to [0,1] domain).
    - Return the L2-distance between those cumulative curves.
    Lower is better.
    """
    y = np.asarray(y, dtype=float)
    y_ref = np.asarray(y_ref, dtype=float)
    n = len(y)
    if n == 0 or n != len(y_ref):
        return float("inf")

    # Normalize time to [0,1] so the integral has a stable scale
    grid = np.linspace(0.0, 1.0, n)

    # Cumulative (make strictly non-decreasing and scale by final value to be comparable)
    c_sim = np.cumsum(np.clip(y, 0.0, None))
    c_exp = np.cumsum(np.clip(y_ref, 0.0, None))

    # Avoid dividing by zero if curves are flat
    if c_sim[-1] > 0:
        c_sim = c_sim / c_sim[-1]
    if c_exp[-1] > 0:
        c_exp = c_exp / c_exp[-1]

    # L2 area between cumulative curves
    return float(np.trapezoid((c_sim - c_exp) ** 2, x=grid))

def compute_nmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mse = float(np.mean((y_true - y_pred) ** 2))
    var = float(np.var(y_true))
    return (mse / var) if var > 0 else float("inf")


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def smooth_moving_average(y, k, edge="reflect"):

    k = int(max(1, k))
    y = np.asarray(y, dtype=float)
    if k == 1:
        return y

    # symmetric padding so that the 'valid' convolution returns the same length
    left = k // 2
    right = k - 1 - left
    ypad = np.pad(y, (left, right), mode=edge)  # <-- no zeros at edges
    kernel = np.ones(k, dtype=float) / k
    smoothed = convolve(ypad, kernel, mode="valid")
    return smoothed


# -----------------------------
# Curve fitting
# -----------------------------

@dataclass
class FitResult:
    """Container for best fit information."""
    kind: str
    params: Dict[str, Any]
    fitted: np.ndarray
    mse: float
    nmse: float
    r2: float
    kernel_size: int


def fit_curve(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "pchip",
    poly_degree: int = 4,
    smooth_k: Optional[int] = None,
    n_eval: Optional[int] = None,
    spline_s: Optional[float] = None,
    spline_k: int = 3,
) -> FitResult:
    """Fit a smooth curve through (x, y).

    Parameters
    ----------
    x, y : arrays
        Raw discrete series (x must be strictly increasing).
    method : {"pchip", "natural", "poly", "spline"}
        - "pchip": shape-preserving piecewise cubic Hermite (robust)
        - "natural": natural cubic spline (C2 smooth)
        - "poly": polynomial fit of degree `poly_degree`
        - "spline": smoothing spline (UnivariateSpline) with smoothness `spline_s`
    poly_degree : int
        Used only if method == "poly".
    smooth_k : int or None
        Optional moving-average window before fitting (0/None = no smoothing).
    n_eval : int or None
        Number of evaluation points on [x.min, x.max]. If None -> len(x).
    spline_s : float or None
        Smoothing factor for UnivariateSpline. Larger -> plus lisse.
        If None, a scale-aware heuristic is used: var(y)*len(x).
    spline_k : int
        Polynomial degree of the smoothing spline (1..5). Usually 3.

    Returns
    -------
    FitResult
    """
    if smooth_k and smooth_k > 1:
        y = smooth_moving_average(y, smooth_k)

    n_eval = int(n_eval or len(x))
    x_eval = np.linspace(x.min(), x.max(), n_eval)

    if method == "pchip":
        f = PchipInterpolator(x, y, extrapolate=False)
        fitted = np.nan_to_num(f(x_eval), nan=np.nanmean(y))
        kind = "pchip"
        params: Dict = {}

    elif method == "natural":
        f = CubicSpline(x, y, bc_type="natural", extrapolate=False)
        fitted = np.nan_to_num(f(x_eval), nan=np.nanmean(y))
        kind = "natural"
        params = {}

    elif method == "poly":
        deg = int(poly_degree)
        coeffs = np.polyfit(x, y, deg=deg)
        fitted = np.polyval(coeffs, x_eval)
        kind = f"poly_{deg}"
        params = {"coeffs": coeffs.tolist()}

    elif method == "spline":
        # Heuristic : s ~= Var(y) * N (univariate scale)
        s = float(spline_s) if spline_s is not None else float(np.nanvar(y) * len(x))
        k = int(np.clip(spline_k, 1, 5))
        spl = UnivariateSpline(x, y, s=s, k=k, ext=3)   # ext=3 -> clamp at borders
        fitted = spl(x_eval)
        # Guard NaNs (rare)
        if not np.all(np.isfinite(fitted)):
            fitted = np.nan_to_num(fitted, nan=np.nanmean(y))
        kind = f"spline_k{k}"
        params = {"s": s, "k": k}

    else:
        raise ValueError(f"Unknown method: {method}")

    # Score sur la grille originale
    yhat_on_x = np.interp(x, x_eval, fitted)
    mse = float(np.mean((yhat_on_x - y) ** 2))
    nmse = compute_nmse(y, yhat_on_x)
    r2 = compute_r2(y, yhat_on_x)

    return FitResult(
        kind=kind, params=params, fitted=fitted,
        mse=mse, nmse=nmse, r2=r2,
        kernel_size=int(smooth_k or 1),
    )

# -----------------------------
# Feature extraction (peak/inflections)
# -----------------------------

def extract_peak_features(y: np.ndarray) -> Dict[str, int | float | None]:
    """Return peak index/value for a fitted series y (argmax)."""
    if y.size == 0:
        return {"peak_idx": None, "peak_val": None}
    i = int(np.argmax(y))
    return {"peak_idx": i, "peak_val": float(y[i])}


# -----------------------------
# Scoring
# -----------------------------

def check_pass_threshold(
    fitted: np.ndarray,
    df_exp: pd.DataFrame,
    peak_idx: Optional[int],
    peak_val: Optional[float],
    time_sd: float = 0.05,
    sd_floor: float = 0.0,
) -> int:
    """Return the number of success criteria satisfied.

    Criteria:
    - For each experimental point i: ((fitted(t_i) - mean_i)/max(sd_i, sd_floor))^2 <= 1
    - Add two extra passes if peak level/time are within 1 standardized unit each.
    """
    n = fitted.size
    denom = max(1, n - 1)

    t_frac = df_exp["time_frac"].to_numpy(dtype=float)
    means = df_exp["mean"].to_numpy(dtype=float)
    sds = df_exp["sd"].to_numpy(dtype=float)
    if sd_floor > 0:
        sds = np.maximum(sds, sd_floor)

    idxs = np.clip((t_frac * denom).astype(int), 0, n - 1)
    score_i = ((fitted[idxs] - means) / (sds + 1e-9)) ** 2

    n_pass = int(np.sum(score_i <= 1.0))

    if peak_idx is not None and peak_val is not None:
        exp_peak_id = int(df_exp["mean"].idxmax())
        exp_peak_frac = float(df_exp["time_frac"].iloc[exp_peak_id])
        exp_peak_val = float(df_exp["mean"].iloc[exp_peak_id])
        exp_peak_sd = max(float(df_exp["sd"].iloc[exp_peak_id]), sd_floor)

        simu_peak_frac = peak_idx / denom
        level = ((peak_val - exp_peak_val) / (exp_peak_sd + 1e-9)) ** 2
        time_peak = ((simu_peak_frac - exp_peak_frac) / time_sd) ** 2
        n_pass += int(level <= 1.0) + int(time_peak <= 1.0)

    return n_pass


def compute_scores(
    fitted: np.ndarray,
    df_exp: pd.DataFrame,
    n_hours: int,
    peak_idx: Optional[int],
    peak_val: Optional[float],
    time_sd: float = 0.05,
    sd_floor: float = 0.0,
) -> Dict[str, float]:
    """
    DLC scoring for a transient (rise-then-fall) curve.

    Components (all lower is better):
    - Per-point chi^2-like distances at experimental timepoints with a time tolerance:
      for each exp point, search ±time_sd in [0,1] and take the MIN standardized error.
    - Peak time/level penalties with Huber loss (robust to outliers)
    - Global shape mismatch: (1) L1 area  and  (2) CRPS-like cumulative shape score
    """
    def huber(e: np.ndarray | float, delta: float = 1.0) -> np.ndarray | float:
        ae = np.abs(e)
        return np.where(ae <= delta, 0.5 * ae**2, delta * (ae - 0.5 * delta))

    n = int(fitted.size)
    n = max(n, 2)
    denom = n - 1
    res: Dict[str, float] = {}

    # Experimental points
    t_frac = df_exp["time_frac"].to_numpy(dtype=float)
    means  = df_exp["mean"].to_numpy(dtype=float)
    sds    = df_exp["sd"].to_numpy(dtype=float)
    if sd_floor > 0:
        sds = np.maximum(sds, sd_floor)

    # --- Windowed pointwise distances (time tolerance = ±time_sd) ---
    # Convert half-window in fraction to bins; ensure at least 3 bins total
    half_bins   = int(round(abs(time_sd) * denom))
    total_bins  = max(2 * half_bins + 1, 3)

    dists = np.empty_like(means, dtype=float)
    for k, ti in enumerate(t_frac):
        center = int(np.clip(round(ti * denom), 0, n - 1))
        L = max(0, center - (total_bins // 2))
        R = min(n, L + total_bins)
        L = max(0, R - total_bins)  # recenter if we hit the right edge

        sd_k = max(float(sds[k]), 1e-9)
        err_window = ((fitted[L:R] - means[k]) / sd_k) ** 2
        dists[k] = float(np.min(err_window))

    # Store per-hour pointwise scores
    hours = df_exp["time_hour"].to_numpy(dtype=int)
    for hr, d in zip(hours, dists):
        res[f"score_calib_{hr}_{n_hours}"] = float(d)

    # Peak penalties with Huber
    if peak_idx is not None and peak_val is not None:
        exp_peak_id   = int(df_exp["mean"].idxmax())
        exp_peak_frac = float(df_exp["time_frac"].iloc[exp_peak_id])
        exp_peak_val  = float(df_exp["mean"].iloc[exp_peak_id])
        exp_peak_sd   = max(float(df_exp["sd"].iloc[exp_peak_id]), sd_floor)

        simu_peak_frac = peak_idx / denom

        level_z  = (peak_val - exp_peak_val) / (exp_peak_sd + 1e-9)
        time_err = (simu_peak_frac - exp_peak_frac) / float(time_sd)

        res["score_peak_level"] = float(huber(level_z,  delta=1.0))
        res["score_peak_time"]  = float(huber(time_err, delta=1.0))
    else:
        res["score_peak_level"] = float("inf")
        res["score_peak_time"]  = float("inf")

    # Sum of (windowed) pointwise distances
    res["score_pts_sum"] = float(np.sum(dists))

    # Global shape terms on a common grid in [0,1]
    grid = np.linspace(0.0, 1.0, n)
    exp_on_grid = np.interp(grid, t_frac, means, left=means[0], right=means[-1])
    exp_on_grid = np.clip(exp_on_grid, 0.0, 1.0)

    # (1) L1 area
    res["score_l1_area"] = float(np.trapezoid(np.abs(fitted - exp_on_grid), x=grid))

    # (2) CRPS-like cumulative shape score
    res["score_shape_crps"] = _crps_like_shape_score(fitted, exp_on_grid)

    return res


# -----------------------------
# Plot helpers (2D scatter + profile)
# -----------------------------

def plot_simu_vs_exp_for_top(
    df_fit: pd.DataFrame,
    mat_dlc_dict: Dict[int, np.ndarray],
    exp_df: pd.DataFrame,
    output_dir: str,
    donor_name: str,
    top_n: int = 15,
    # Fit options (doivent matcher ceux utilisés dans main/_process_one)
    fit_method: str = "pchip",
    poly_degree: int = 4,
    smooth_k: Optional[int] = None,
    n_eval: Optional[int] = None,
    # Scoring/normalisation
    sd_floor: float = 0.0,
    # Plot
    label: str = "DLC Proportion (Mean ± SD)",
    title: str = "Score Calibration Analysis - DLC",
    plot_format: str = "pdf",
) -> None:

    df_top = df_fit.head(int(top_n)).copy()
    mat_dict_crosslinks: Dict[int, np.ndarray] = {int(uid): mat[donor_name] for uid, mat in mat_dlc_dict.items()}
    scores_plot_dir = os.path.join(output_dir, "scores_plots")
    os.makedirs(scores_plot_dir, exist_ok=True)


    for _, row in df_top.iterrows():
        uid = int(row["uid"])
        best_crosslink = int(row["crosslinker"])
        y = mat_dlc_dict[uid][donor_name][best_crosslink].astype(float)

        n = len(y)
        x = np.linspace(0, n - 1, num=n)

        fit = fit_curve(
            x, y,
            method=fit_method,
            poly_degree=poly_degree,
            smooth_k=smooth_k,
            n_eval=n_eval or n,
        )
        fitted = fit.fitted
        N = len(fitted)
        x_eval = np.linspace(0, 1, N)

        t_frac = exp_df["time_frac"].to_numpy(dtype=float)
        means  = exp_df["mean"].to_numpy(dtype=float)
        sds    = exp_df["sd"].to_numpy(dtype=float)
        if sd_floor > 0:
            sds = np.maximum(sds, sd_floor)

        f_fn = interp1d(x_eval, fitted, kind="linear", bounds_error=False,
                        fill_value=(float(fitted[0]), float(fitted[-1])))
        fitted_at_exp = f_fn(t_frac)
        dists = ((fitted_at_exp - means) / (sds + 1e-9)) ** 2

        denom = max(1, N - 1)
        feat = extract_peak_features(fitted)  # {'peak_idx', 'peak_val'}
        peak_idx, peak_val = feat["peak_idx"], feat["peak_val"]

        exp_peak_id   = int(exp_df["mean"].idxmax())
        exp_peak_frac = float(exp_df["time_frac"].iloc[exp_peak_id])
        exp_peak_val  = float(exp_df["mean"].iloc[exp_peak_id])

        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(nrows=1, ncols=2, width_ratios=[14, 1], wspace=0.1)
        ax = fig.add_subplot(gs[0, 0])

        ax.errorbar(
            t_frac, means, yerr=sds,
            fmt="o-", capsize=6, label="Experimental Data",
            zorder=3, lw=3,
        )
        ax.plot(x_eval, fitted, label="Model Fit", alpha=0.9, zorder=2, lw=2)

        for i, (xpt, y_true, y_fit, d) in enumerate(zip(t_frac, means, fitted_at_exp, dists)):
            offset_x = 0.02 if i % 2 == 0 else -0.02
            ha = "left" if i % 2 == 0 else "right"
            ax.annotate("", xy=(xpt, y_fit), xytext=(xpt, y_true),
                        arrowprops=dict(arrowstyle="<->", lw=2.5, alpha=0.8))
            ax.text(xpt + offset_x, (y_true + y_fit) / 2, f"d={d:.5f}",
                    fontsize=13, ha=ha, va="center")

        if peak_idx is not None and peak_val is not None:
            ax.axvline(x=exp_peak_frac, linestyle="--", alpha=0.7)
            ax.axhline(y=exp_peak_val,  linestyle="--", alpha=0.7)
            ax.axvline(x=peak_idx / denom, linestyle="--", alpha=0.7)
            ax.axhline(y=peak_val, linestyle="--", alpha=0.7)

        ax.set_xlabel("Normalized Time")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=12)

        ax_stats = fig.add_subplot(gs[0, 1])
        ax_stats.axis("off")
        lines = ["CALIBRATION DISTANCES SIMU/EXP", "-" * 25]
        lines.append("For a crosslink density of {}: \n".format(best_crosslink))
        for i, d in enumerate(dists):
            lines.append(f"Point {i + 1}: {d:.5f}")
        score_pts_sum = float(row.get("score_pts_sum", np.nan))
        lines += ["", "TOTAL SCORE", "=" * 25, f"{score_pts_sum:.5f}"]
        ax_stats.text(0.05, 0.95, "\n".join(lines), transform=ax_stats.transAxes,
                      fontsize=15, va="top")

        # Titre
        ttl = f"{title}"
        if donor_name:
            ttl += f" ({donor_name})"
        ttl += f" - Model {uid}"
        fig.suptitle(ttl, fontsize=22, weight="bold", y=0.95)

        out_path = os.path.join(scores_plot_dir, f"{uid}_{donor_name}_scores_dlc.{plot_format}")
        plt.savefig(out_path, bbox_inches="tight", dpi=300, facecolor="white")
        plt.close()


def plot_2d_scores(
    df: pd.DataFrame,
    output_dir: str,
    k1: str,
    k2: str,
    k3: Optional[str] = None,
    k3_val: Optional[float | int] = None,
    criteria: List[Tuple[str, str]] | None = None,
    top_n: int = 10,
    typ: str = "dlc",
    plot_format: str = "pdf",
) -> None:
    if criteria is None:
        raise ValueError("No criteria provided for 2D scores plot.")

    n = len(criteria)
    ncols = 3 if n <= 3 else int(math.ceil(math.sqrt(n)))
    nrows = 1 if n <= 3 else int(math.ceil(n / ncols))

    x_vals = sorted(df[k1].unique())
    y_vals = sorted(df[k2].unique())

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6 * nrows), sharex=True, sharey=True)
    axes = np.ravel(axes)

    title = f"{k1} vs {k2}"
    if k3 is not None:
        title += f" (filtered by {k3}={k3_val})"
    fig.suptitle(title, fontsize=16)

    for ax, (col, order) in zip(axes, criteria):
        ascending = (order == "ascending")
        vals = df[col].values
        norm = Normalize(vmin=np.min(vals), vmax=np.max(vals))

        sc = ax.scatter(df[k1], df[k2], c=df[col], cmap="viridis", norm=norm, s=80, edgecolor="k", alpha=0.8)
        df_top = df.sort_values(by=col, ascending=ascending).head(top_n)
        ax.scatter(df_top[k1], df_top[k2], facecolors="none", edgecolors="red", s=140, linewidths=2, label=f"Top {top_n}")

        note = "lower is better" if ascending else "higher is better"
        ax.set_title(f"{col}\n({note})")
        ax.set_xlabel(k1)
        ax.set_ylabel(k2)

        fmt = ScalarFormatter(); fmt.set_scientific(True); fmt.set_powerlimits((-3, 3))
        if max(x_vals) <= 1: ax.set_xscale("log")
        if max(y_vals) <= 1: ax.set_yscale("log")
        ax.tick_params(axis="x", rotation=90, labelsize=8)
        ax.grid(True, linestyle="--", alpha=0.3)
        cb = fig.colorbar(sc, ax=ax, shrink=0.8, format=None); cb.set_label(col)
        ax.legend(loc="upper right")

    for ax in axes[n:]:
        ax.axis("off")

    plt.tight_layout(rect=(0, 0.03, 1, 0.95))
    if k3 is None:
        path = os.path.join(output_dir, f"{typ}_scores_plot_{k1}_{k2}.{plot_format}")
    else:
        path = os.path.join(output_dir, f"{typ}_scores_plot_{k1}_{k2}_for_{k3}_{k3_val}.{plot_format}")
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def plot_profiles(
        df: pd.DataFrame,
        output_path: str,
        top_n: int,
        score_cols: List[str]
) -> None:
    """
    Plot score profiles:
      - Background: all simulations as faint scatter (per-column for speed)
      - Foreground: top-N simulations as colored lines + a side panel with IDs/scores

    This version is optimized for large df (e.g., 16k x 50):
      * Replaces row-wise scatter (O[n_rows]) with column-wise scatter (O[n_cols])
      * Uses vectorized lookups for top-N lines and side panel
    """
    # --- Precompute / sanitize -------------------------------------------------
    x_labels = list(score_cols)
    x_ticks = np.arange(len(x_labels))
    n_rows = len(df)
    m_cols = len(x_labels)
    top_n = int(min(top_n, n_rows))

    # Numeric 2D array of the scores (rows = sims, cols = score metrics)
    # If your columns are already numeric, this is zero-copy or light-copy.
    vals = df.loc[:, x_labels].to_numpy(dtype=float, copy=False)

    # Subset for top-N (keep original order/head semantics)
    df_top = df.sort_values(by="score_total").head(top_n)
    vals_top = vals[:top_n, :]

    # --- Figure layout ---------------------------------------------------------
    fig, (ax_plot, ax_text) = plt.subplots(1, 2, figsize=(16, 6), width_ratios=[4, 1])

    # --- Fast background scatter: one scatter per column ----------------------
    # This reduces ~16k scatter calls to ~50.
    # Also rasterize the background to keep vector output lightweight.
    for j in range(m_cols):
        xj = np.full(n_rows, x_ticks[j], dtype=float)
        sc = ax_plot.scatter(xj, vals[:, j], s=10, alpha=0.3, color="black", linewidths=0, zorder=1)
        sc.set_rasterized(True)  # helps a lot when saving PDFs/SVGs

    # --- Foreground: top-N colored line profiles ------------------------------
    palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf", "#999999",
               "#8dd3c7", "#bebada", "#fb8072", "#80b1d3", "#fdb462", "#b3de69", "#fccde5", "#d9d9d9",
               "#bc80bd", "#ccebc5", "#1f78b4", "#6a3d9a"]
    colors = [palette[i % len(palette)] for i in range(top_n)]

    for i in range(top_n):
        ax_plot.plot(x_ticks, vals_top[i], color=colors[i], alpha=0.9, linewidth=1.8, zorder=2)

    # --- Axes cosmetics --------------------------------------------------------
    ax_plot.set_xticks(x_ticks)
    ax_plot.set_xticklabels(x_labels, rotation=45, ha="right")
    ax_plot.set_yscale("log")
    ax_plot.set_ylabel("Score values (log scale)")
    ax_plot.set_title(f"Score profiles (top {top_n} simulation{'s' if top_n > 1 else ''})")
    ax_plot.grid(True, linestyle="--", alpha=0.5)

    # --- Right panel: compact text info for top-N ------------------------------
    ax_text.axis("off")
    ax_text.text(0.0, 1.0, f"Top {top_n} optimal:", fontsize=11, va="top", ha="left", family="monospace")
    ax_text.text(0.0, 0.95, "-" * 25, fontsize=11, va="top", ha="left", family="monospace")

    # Vectorized fetch with safe fallbacks
    if "uid" in df_top.columns:
        uids = df_top["uid"].to_numpy()
    else:
        uids = df_top.index.to_numpy()

    n_pass = df_top["n_pass"].to_numpy()
    score_pts_sum = df_top["score_total"].to_numpy()

    y_pos = 0.90
    line_h = 0.08
    for i in range(top_n):
        uid_i = int(uids[i]) if not pd.isna(uids[i]) else -1
        n_i = int(n_pass[i]) if not pd.isna(n_pass[i]) else -1
        s_i = float(score_pts_sum[i]) if not pd.isna(score_pts_sum[i]) else float("nan")
        ax_text.text(
            0.0, y_pos - i * line_h, f"{uid_i:<8} pts={n_i} St={s_i:.3f}",
            fontsize=11, color=colors[i], va="top", ha="left", family="monospace"
        )

    # --- Save ------------------------------------------------------------------
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()



# -----------------------------
# Worker for a single simulation
# -----------------------------

def _process_one(
    item: tuple[int, np.ndarray],
    df_params: pd.DataFrame,
    param_cols: List[str],
    donor_name: str,
    exp_df: pd.DataFrame,
    n_timepoints: int,
    crosslinkers: List[int],
    fit_method: str,
    poly_degree: int,
    smooth_k: Optional[int],
    n_eval: Optional[int],
    time_sd: float,
    sd_floor: float
) -> Tuple[int, Dict[str, Any], int]:

    uid, mat = item
    # extract params for record
    row = df_params.loc[df_params["uid"] == uid, param_cols]
    pvals = {k: float(row.iloc[0][k]) for k in param_cols}

    # pick donor trace
    mat_dict_crosslinkers = mat[donor_name]

    best = {
        "score_pts_sum": float("inf"),
        "record": None
    }

    for xc in crosslinkers:
        if xc not in mat_dict_crosslinkers:
            print(f"[DLC] Warning: crosslinker {xc} not found for uid {uid}. Skipping.")
            continue

        y = mat_dict_crosslinkers[xc].astype(float)

        x = np.linspace(0, n_timepoints - 1, num=n_timepoints)
        fit = fit_curve(
            x,
            y,
            method=fit_method,
            poly_degree=poly_degree,
            smooth_k=smooth_k,
            n_eval=n_eval if n_eval is not None else n_timepoints,
        )

        features = extract_peak_features(fit.fitted)

        n_pass = check_pass_threshold(
            fitted=fit.fitted,
            df_exp=exp_df,
            peak_idx=features["peak_idx"],
            peak_val=features["peak_val"],
            time_sd=time_sd,
            sd_floor=sd_floor,
        )

        scores = compute_scores(
            fitted=fit.fitted,
            df_exp=exp_df,
            n_hours=int(exp_df["time_hour"].max()),
            peak_idx=features["peak_idx"],
            peak_val=features["peak_val"],
            time_sd=time_sd,
            sd_floor=sd_floor,
        )

        record: Dict[str, Any] = {
            **pvals,
            "uid": int(uid),
            "crosslinker": int(xc),
            "fit_func": fit.kind,
            "fit_mse": float(fit.mse),
            "fit_nmse": float(fit.nmse),
            "fit_r2": float(fit.r2),
            "fit_kernel_size": int(fit.kernel_size),
            **features,
            "n_pass": int(n_pass),
            **scores,
        }

        if record["score_pts_sum"] < best["score_pts_sum"]:
            best["score_pts_sum"] = record["score_pts_sum"]
            best["record"] = record

    record = best["record"]
    valid = int(np.isfinite(record["score_pts_sum"]))
    return uid, record, valid



# -----------------------------
# Public API: DLC calibration main
# -----------------------------

def main(
    mat_dlc_dict: dict[int, np.ndarray],
    df_params: pd.DataFrame,
    output_dir: str,
    n_timepoints: int,
    crosslinkers: list[int],
    changing_params: Dict[str, List[float | int]],
    donor_name: str,
    exp_df_dlc: pd.DataFrame,
    num_workers: int = 1,
    plot: bool = True,
    plot_format: str = "pdf",
    # Fit options
    fit_method: str = "pchip",
    poly_degree: int = 4,
    smooth_k: Optional[int] = None,
    n_eval: Optional[int] = None,
    # Scoring options
    top_n: int = 15,
    time_sd: float = 0.05,
    sd_floor: float = 0.0,
    criteria: List[Tuple[str, str]] = None,
    do_surrogate: bool = True,
    n_candidates: int = 100000,
    n_estimators: int = 200,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 5,
    max_features_clf: float | str = "sqrt",
    max_features_reg: float | str = 0.5,
    jitter_std: float = 0.03,
    pad_range: float = 0.05,
    exploit_ratio: float = 0.7,
    n_keep: int = 50,
    class_threshold: int = 5,
    prob_min: float = 0.6,
    diversity_min_dist: float = 0.15,
    rf_n_jobs: int = 1,
) -> pd.DataFrame:
    """Run DLC calibration end-to-end for a single donor and return the results DF.

    This mirrors the DLC part of your previous `calibration.main` so it can be
    called directly from `pipeline.py`.
    """
    os.makedirs(output_dir, exist_ok=True)
    scores_plot_dir = os.path.join(output_dir, "scores_plots"); os.makedirs(scores_plot_dir, exist_ok=True)

    # Which parameter columns matter (vary across sims)
    ignore = {"uid", "n_cells", "capture_every"}
    param_cols = [c for c in df_params.columns if c not in ignore and df_params[c].nunique(dropna=True) > 1]

    # Parallel map
    fn = partial(
        _process_one,
        df_params=df_params,
        param_cols=param_cols,
        donor_name=donor_name,
        exp_df=exp_df_dlc,
        n_timepoints=n_timepoints,
        crosslinkers=crosslinkers,
        fit_method=fit_method,
        poly_degree=poly_degree,
        smooth_k=smooth_k,
        n_eval=n_eval,
        time_sd=time_sd,
        sd_floor=sd_floor
    )

    res: Dict[int, Dict[str, Any]] = {}
    n_valid = 0
    with ProcessPoolExecutor(max_workers=min(int(num_workers), 12)) as ex:
        futures = [ex.submit(fn, item) for item in mat_dlc_dict.items()]
        for f in tqdm(as_completed(futures), total=len(futures), desc=f"[DLC Calibration]".ljust(18), colour="green", ncols=120):
            uid, rec, v = f.result()
            if v > 0:
                res[uid] = rec
                n_valid += 1

    if n_valid == 0:
        print("[DLC] No valid fits produced scores. Check inputs and tolerances.")
        return pd.DataFrame()

    df_fit = pd.DataFrame.from_dict(res, orient="index").reset_index(drop=True)

    # --- Robust normalization of scores (p95) ---
    # Include the new 'score_shape_crps' in the normalization list
    to_norm = [
        "score_pts_sum",  # sum of per-point chi^2-like distances
        "score_peak_time",  # peak timing mismatch
        "score_peak_level",  # peak amplitude mismatch
        "score_l1_area",  # L1 area difference on a common grid
        "score_shape_crps",  # CRPS-like cumulative shape mismatch
    ]

    for col in to_norm:
        p95 = df_fit[col].quantile(0.95)
        df_fit[col + "_norm"] = df_fit[col] / p95 if (np.isfinite(p95) and p95 > 0) else df_fit[col]

    # --- Soft penalty on n_pass (no hard jumps) ---
    # target close to the #experimental points + peak checks; adjust if you want stricter/easier target
    pass_target = int(df_fit.filter(like="score_calib_").shape[1]) + 2
    df_fit["pen_pass_soft"] = df_fit["n_pass"].apply(
        lambda v: _sigmoid_soft_penalty(v, target=pass_target, alpha=0.5)
    )
    df_fit["pen_pass_soft"] = df_fit["pen_pass_soft"].clip(0., 1.)

    # --- Auto-weights: inverse variance of normalized components ---
    weights = {
        "score_pts_sum_norm"    : 0.15,
        "score_peak_time_norm"  : 0.12,
        "score_peak_level_norm" : 0.12,
        "score_l1_area_norm"    : 0.23,
        "score_shape_crps_norm" : 0.28,
        "pen_pass_soft"         : 0.10,
    }


    comp_cols = list(weights.keys())
    df_fit["score_total_raw"] = sum(weights[c] * df_fit[c] for c in comp_cols)

    # Winsorize extreme tails and log1p for surrogate-friendly target
    p99 = df_fit["score_total_raw"].quantile(0.99)
    if np.isfinite(p99) and p99 > 0:
        df_fit["score_total_raw"] = np.minimum(df_fit["score_total_raw"], p99)

    df_fit["score_total"] = np.log1p(df_fit["score_total_raw"])

    df_fit = utils.rank_simulations(
        df=df_fit,
        criteria=criteria,
    )
    df_fit = df_fit.reset_index(drop=True)

    # Export table
    out_tsv = os.path.join(output_dir, f"dlc_calibration_{donor_name}_scores.tsv")
    df_fit.to_csv(out_tsv, sep="\t", index=False)
    print(f"[DLC] Saved calibration table to {out_tsv}")

    # Plots
    score_cols = [c for c in df_fit.columns if c.startswith("score_") and not c.endswith("_norm")]
    print(f"[DLC] Plotting score profiles for top {top_n}…")
    plot_profiles(
        df_fit,
        os.path.join(output_dir, f"scores_dlc_top_{top_n}.{plot_format}"),
        top_n=top_n,
        score_cols=score_cols
    )

    if plot:
        top_for_detail = min(top_n, len(df_fit))
        print(f"[DLC] Plotting detailed simu-vs-exp for top {top_for_detail} …")
        plot_simu_vs_exp_for_top(
            df_fit=df_fit,
            mat_dlc_dict=mat_dlc_dict,
            exp_df=exp_df_dlc,
            output_dir=output_dir,
            donor_name=donor_name,
            top_n=top_for_detail,
            fit_method=fit_method,
            poly_degree=poly_degree,
            smooth_k=smooth_k,
            n_eval=n_eval,
            sd_floor=sd_floor,
            plot_format=plot_format,
        )

    n_params = len(changing_params)
    if 2 <= n_params <= 3:
        keys = list(changing_params.keys())
        if n_params == 2:
            k1, k2 = keys
            plot_2d_scores(df_fit, output_dir, k1, k2, criteria=criteria, top_n=10, typ="dlc", plot_format=plot_format)
        else:
            k1, k2, k3 = keys
            for val in sorted(df_fit[k3].unique()):
                plot_2d_scores(df_fit[df_fit[k3] == val], output_dir, k1, k2, k3=k3, k3_val=val, criteria=criteria, top_n=10, typ="dlc", plot_format=plot_format)

    # Surrogate suggestions
    if do_surrogate:
        print("[DLC] Running surrogate search for next simulations recommendations …")
        rec = sg.surrogate_suggest(
            df_fit=df_fit,
            param_cols=param_cols,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features_clf=max_features_clf,
            max_features_reg=max_features_reg,
            n_candidates=n_candidates,
            n_keep=n_keep,
            class_threshold=class_threshold,
            prob_min=prob_min,
            diversity_min_dist=diversity_min_dist,
            jitter_std=jitter_std,
            pad_range=pad_range,
            exploit_ratio=exploit_ratio,
            rf_n_jobs=int(rf_n_jobs)
        )
        out_rec = os.path.join(output_dir, f"dlc_surrogate_next_sims.tsv")
        rec.drop_duplicates(keep="first", inplace=True)
        rec.to_csv(out_rec, sep="\t", index=False)
        print(f"[DLC] Wrote surrogate recommendations to {out_rec} (n={len(rec)})")

    return df_fit
