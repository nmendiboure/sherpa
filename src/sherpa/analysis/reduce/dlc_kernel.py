"""DLC per-sim scoring kernel. Fit each crosslinked D-loop-candidate curve, score
it against the experimental DLC, keep the best crosslinker. Math ported verbatim
from the old dlc.py; plotting + surrogate moved to the inference/figures stages."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator, CubicSpline, UnivariateSpline
from scipy.signal import convolve


def _crps_like_shape_score(y: np.ndarray, y_ref: np.ndarray) -> float:
    """L2 distance between the normalized cumulative curves of y and y_ref."""
    y = np.asarray(y, dtype=float)
    y_ref = np.asarray(y_ref, dtype=float)
    n = len(y)
    if n == 0 or n != len(y_ref):
        return float("inf")
    grid = np.linspace(0.0, 1.0, n)
    c_sim = np.cumsum(np.clip(y, 0.0, None))
    c_exp = np.cumsum(np.clip(y_ref, 0.0, None))
    if c_sim[-1] > 0:
        c_sim = c_sim / c_sim[-1]
    if c_exp[-1] > 0:
        c_exp = c_exp / c_exp[-1]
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
    left = k // 2
    right = k - 1 - left
    ypad = np.pad(y, (left, right), mode=edge)
    kernel = np.ones(k, dtype=float) / k
    return convolve(ypad, kernel, mode="valid")


@dataclass
class FitResult:
    kind: str
    params: Dict[str, Any]
    fitted: np.ndarray
    mse: float
    nmse: float
    r2: float
    kernel_size: int


def fit_curve(x, y, method="pchip", smooth_k=None, n_eval=None, spline_s=None, spline_k=3) -> FitResult:
    """Fit a smooth curve through (x, y). method in {pchip, natural, spline}."""
    if smooth_k and smooth_k > 1:
        y = smooth_moving_average(y, smooth_k)

    n_eval = int(n_eval or len(x))
    x_eval = np.linspace(x.min(), x.max(), n_eval)

    if method == "pchip":
        f = PchipInterpolator(x, y, extrapolate=False)
        fitted = np.nan_to_num(f(x_eval), nan=np.nanmean(y))
        kind, params = "pchip", {}
    elif method == "natural":
        f = CubicSpline(x, y, bc_type="natural", extrapolate=False)
        fitted = np.nan_to_num(f(x_eval), nan=np.nanmean(y))
        kind, params = "natural", {}
    elif method == "spline":
        s = float(spline_s) if spline_s is not None else float(np.nanvar(y) * len(x))
        k = int(np.clip(spline_k, 1, 5))
        spl = UnivariateSpline(x, y, s=s, k=k, ext=3)
        fitted = spl(x_eval)
        if not np.all(np.isfinite(fitted)):
            fitted = np.nan_to_num(fitted, nan=np.nanmean(y))
        kind, params = f"spline_k{k}", {"s": s, "k": k}
    else:
        raise ValueError(f"Unknown method: {method}")

    yhat_on_x = np.interp(x, x_eval, fitted)
    mse = float(np.mean((yhat_on_x - y) ** 2))
    return FitResult(kind=kind, params=params, fitted=fitted, mse=mse,
                     nmse=compute_nmse(y, yhat_on_x), r2=compute_r2(y, yhat_on_x),
                     kernel_size=int(smooth_k or 1))


def extract_peak_features(y: np.ndarray) -> Dict[str, Any]:
    if y.size == 0:
        return {"peak_idx": None, "peak_val": None}
    i = int(np.argmax(y))
    return {"peak_idx": i, "peak_val": float(y[i])}


def check_pass_threshold(fitted, df_exp, peak_idx, peak_val, time_sd=0.05, sd_floor=0.0) -> int:
    """# success criteria satisfied: per-point chi^2 <= 1, + peak level/time within 1 SD."""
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


def compute_scores(fitted, df_exp, n_hours, peak_idx, peak_val, time_sd=0.05, sd_floor=0.0) -> Dict[str, float]:
    """Transient (rise-then-fall) DLC scores; all components lower-is-better."""
    def huber(e, delta=1.0):
        ae = np.abs(e)
        return np.where(ae <= delta, 0.5 * ae ** 2, delta * (ae - 0.5 * delta))

    n = max(int(fitted.size), 2)
    denom = n - 1
    res: Dict[str, float] = {}

    t_frac = df_exp["time_frac"].to_numpy(dtype=float)
    means = df_exp["mean"].to_numpy(dtype=float)
    sds = df_exp["sd"].to_numpy(dtype=float)
    if sd_floor > 0:
        sds = np.maximum(sds, sd_floor)

    # windowed pointwise distances (time tolerance +/- time_sd, take min in window)
    half_bins = int(round(abs(time_sd) * denom))
    total_bins = max(2 * half_bins + 1, 3)
    dists = np.empty_like(means, dtype=float)
    for k, ti in enumerate(t_frac):
        center = int(np.clip(round(ti * denom), 0, n - 1))
        L = max(0, center - (total_bins // 2))
        R = min(n, L + total_bins)
        L = max(0, R - total_bins)
        sd_k = max(float(sds[k]), 1e-9)
        dists[k] = float(np.min(((fitted[L:R] - means[k]) / sd_k) ** 2))

    for hr, d in zip(df_exp["time_hour"].to_numpy(dtype=int), dists):
        res[f"score_calib_{hr}_{n_hours}"] = float(d)

    if peak_idx is not None and peak_val is not None:
        exp_peak_id = int(df_exp["mean"].idxmax())
        exp_peak_frac = float(df_exp["time_frac"].iloc[exp_peak_id])
        exp_peak_val = float(df_exp["mean"].iloc[exp_peak_id])
        exp_peak_sd = max(float(df_exp["sd"].iloc[exp_peak_id]), sd_floor)
        simu_peak_frac = peak_idx / denom
        res["score_peak_level"] = float(huber((peak_val - exp_peak_val) / (exp_peak_sd + 1e-9), 1.0))
        res["score_peak_time"] = float(huber((simu_peak_frac - exp_peak_frac) / float(time_sd), 1.0))
    else:
        res["score_peak_level"] = float("inf")
        res["score_peak_time"] = float("inf")

    res["score_pts_sum"] = float(np.sum(dists))

    grid = np.linspace(0.0, 1.0, n)
    exp_on_grid = np.clip(np.interp(grid, t_frac, means, left=means[0], right=means[-1]), 0.0, 1.0)
    res["score_l1_area"] = float(np.trapezoid(np.abs(fitted - exp_on_grid), x=grid))
    res["score_shape_crps"] = _crps_like_shape_score(fitted, exp_on_grid)
    return res


def reduce_dlc(sim, param_row, ctx):
    """Engine reduce: per donor, fit every crosslinker curve, keep the best (lowest
    score_pts_sum) -> one record. Returns a list (one row per donor)."""
    exp = ctx["exp_dlc"]
    n_hours = int(exp["time_hour"].max())
    pcols = ctx["param_cols"]
    pvals = {c: (float(param_row[c]) if param_row and c in param_row else np.nan) for c in pcols}
    crosslinkers = ctx.get("crosslinkers")

    out = []
    for donor in ctx["donors"]:
        mat = (sim.dlc or {}).get(donor)
        if not mat:
            continue
        xcs = crosslinkers if crosslinkers else [k for k in sorted(mat) if k != 1]
        best = None
        for xc in xcs:
            y = mat.get(xc)
            if y is None:
                continue
            y = np.asarray(y, dtype=float)
            if y.size < 2:
                continue
            x = np.linspace(0, y.size - 1, num=y.size)
            fit = fit_curve(x, y, method=ctx["fit_method"], smooth_k=ctx["smooth_k"], n_eval=y.size)
            feats = extract_peak_features(fit.fitted)
            n_pass = check_pass_threshold(fit.fitted, exp, feats["peak_idx"], feats["peak_val"],
                                          ctx["time_sd"], ctx["sd_floor"])
            scores = compute_scores(fit.fitted, exp, n_hours, feats["peak_idx"], feats["peak_val"],
                                    ctx["time_sd"], ctx["sd_floor"])
            rec = {**pvals, "uid": sim.uid, "donor": donor, "crosslinker": int(xc),
                   "fit_func": fit.kind, "fit_mse": fit.mse, "fit_nmse": fit.nmse,
                   "fit_r2": fit.r2, "fit_kernel_size": fit.kernel_size,
                   **feats, "n_pass": int(n_pass), **scores}
            if best is None or rec["score_pts_sum"] < best["score_pts_sum"]:
                best = rec
        if best is not None and np.isfinite(best["score_pts_sum"]):
            out.append(best)
    return out
