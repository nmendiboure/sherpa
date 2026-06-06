"""DLE per-sim scoring kernel. Compare each sim's recombination-time ECDF to the
experimental WT ECDF (local pointwise chi^2 + global Wasserstein-like area). Math
ported verbatim from the old dle.py; plotting + surrogate moved downstream."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd


def ecdf_from_recomb_times(recomb_tp_norm: np.ndarray, n_timepoints: int, n_cells: int) -> np.ndarray:
    """Sim ECDF on a uniform [0,1] grid: (#events <= t)/n_cells. (kept for callers
    that have raw normalized times rather than a pre-aggregated ECDF)."""
    if recomb_tp_norm.size == 0:
        return np.zeros(int(n_timepoints), dtype=float)
    t = np.sort(np.clip(recomb_tp_norm.astype(float), 0.0, 1.0))
    grid = np.linspace(0.0, 1.0, int(n_timepoints))
    y = np.arange(1, t.size + 1, dtype=float) / float(max(1, int(n_cells)))
    return np.clip(np.interp(grid, t, y, left=0.0, right=y[-1]), 0.0, 1.0)


def _wasserstein_area_on_grid(cdf_sim: np.ndarray, cdf_exp: np.ndarray, grid: np.ndarray) -> float:
    """1D Wasserstein-like area between two CDFs on a shared grid: int |F_sim - F_exp| dt."""
    s = np.clip(np.asarray(cdf_sim, dtype=float), 0.0, 1.0)
    e = np.clip(np.asarray(cdf_exp, dtype=float), 0.0, 1.0)
    return float(np.trapezoid(np.abs(s - e), x=grid))


@dataclass
class ScoreResult:
    uid: int
    n_pass: int
    scores: Dict[str, float]


def score_ecdf_against_exp(ecdf_sim, exp_df, n_hours, sd_floor=0.0, enforce_monotone=True) -> ScoreResult:
    """Local (pointwise chi^2 at exp timepoints) + global (Wasserstein area) fit."""
    n = int(max(2, ecdf_sim.size))
    grid = np.linspace(0.0, 1.0, n)
    denom = n - 1

    t_frac = exp_df["time_frac"].to_numpy(dtype=float)
    means = exp_df["mean"].to_numpy(dtype=float)
    sds = exp_df["sd"].to_numpy(dtype=float) if "sd" in exp_df.columns else np.ones_like(means)
    if sd_floor > 0:
        sds = np.maximum(sds, float(sd_floor))

    exp_curve = np.interp(grid, t_frac, means, left=means[0], right=means[-1])
    if enforce_monotone:
        exp_curve = np.maximum.accumulate(exp_curve)
    exp_curve = np.clip(exp_curve, 0.0, 1.0)

    idxs = np.clip((t_frac * denom).astype(int), 0, n - 1)
    dists = ((ecdf_sim[idxs] - means) / (sds + 1e-9)) ** 2

    scores: Dict[str, float] = {}
    for hr, d in zip(exp_df["time_hour"].to_numpy(dtype=int), dists):
        scores[f"score_calib_{int(hr)}_{int(n_hours)}"] = float(d)
    scores["score_pts_sum"] = float(np.sum(dists))
    scores["score_wasserstein"] = _wasserstein_area_on_grid(ecdf_sim, exp_curve, grid)

    return ScoreResult(uid=-1, n_pass=int(np.sum(dists <= 1.0)), scores=scores)


def reduce_dle(sim, param_row, ctx):
    """Engine reduce: score the recombination-time ECDF per donor -> one row each."""
    exp = ctx["exp_dle"]
    n_hours = int(exp["time_hour"].max())
    pcols = ctx["param_cols"]
    pvals = {c: (float(param_row[c]) if param_row and c in param_row else np.nan) for c in pcols}

    out = []
    for donor in ctx["donors"]:
        ecdf_sim = (sim.ecdf or {}).get(f"{donor}_t_recombination")
        if ecdf_sim is None:
            continue
        res = score_ecdf_against_exp(ecdf_sim, exp, n_hours, sd_floor=ctx["sd_floor"])
        rec = {**pvals, "uid": sim.uid, "donor": donor, "n_pass": int(res.n_pass), **res.scores}
        if np.isfinite(rec["score_pts_sum"]) and np.isfinite(rec["score_wasserstein"]):
            out.append(rec)
    return out
