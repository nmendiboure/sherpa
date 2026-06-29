"""The ONE definition of distance-to-WT, per experiment, in one file you can defend in a
sentence. Pure functions on curves: no combined objective, no weights, no I/O, no plotting.

  score_dlc  (D-loop capture): summed weighted chi^2 between the fitted simulated curve and
             the experimental WT (mean, sd) at the experimental timepoints. The sd is floored
             at `sd_floor_frac` of the WT peak so a near-zero sd can't blow up chi^2. The
             simulated curve is the BEST-MATCHING crosslinker per sim (argmin chi^2) -- the
             data picks it, there is no manual crosslinker list. One number, lower = better.
             A loose consistency band, not a fine ranking (see score_dlc_curve).

  score_dle  (recombination timing): the 1D Wasserstein (earth-mover) area between the
             simulated recombination-time CDF and the WT CDF. The natural distance between two
             CDFs; parameter-free, needs no sd. One number in [0,1]-ish units, lower = better.

DLC and DLE are SEPARATE experiments and are scored SEPARATELY -- they are never combined
into one objective. Both distances are on a fixed, batch-independent scale (they depend only
on the fixed WT curve), so a re-merge or a bigger sweep never moves a published number. What
value counts as "a good fit" is set by the noise floor, not by anything in this file.
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional, Tuple

import numpy as np
import pandas as pd


def _smooth(y: np.ndarray, k: int) -> np.ndarray:
    """Centred moving average of half-width k: each point becomes the mean of itself and its k
    neighbours on each side, the window SHRINKING at the two ends (a point near an edge is the
    mean of the neighbours it actually has -- no boundary bias, no padding). k=0 returns y
    unchanged. A fixed, batch-independent denoiser of the simulated curve (depends only on the
    curve, like sd_floor_frac), not a fitted bandwidth."""
    y = np.asarray(y, dtype=float)
    k = int(k)
    if k <= 0 or y.size < 3:
        return y
    kernel = np.ones(2 * k + 1)
    num = np.convolve(y, kernel, mode="same")
    den = np.convolve(np.ones_like(y), kernel, mode="same")  # how many real points fell in each window
    return num / den


def _exp_arrays(exp: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (exp["time_frac"].to_numpy(dtype=float),
            exp["mean"].to_numpy(dtype=float),
            exp["sd"].to_numpy(dtype=float))


def score_dlc_curve(curve: np.ndarray, exp_dlc: pd.DataFrame, *, sd_floor_frac: float = 0.05,
                    k_smoothing: int = 0) -> float:
    """Weighted chi^2 of the simulated curve vs the WT (mean, sd) at the experimental timepoints,
    sd floored at `sd_floor_frac` of the WT peak. The simulated curve is moving-average smoothed
    with half-width `k_smoothing` first (0 = no smoothing). Lower = better"""
    t_frac, mean, sd = _exp_arrays(exp_dlc)
    sd = np.maximum(sd, float(sd_floor_frac) * float(mean.max()))
    sim_curve = _smooth(curve, k_smoothing)
    if sim_curve.size < 2:
        return float("inf")
    sim = np.interp(t_frac, np.linspace(0.0, 1.0, sim_curve.size), sim_curve)   # sim curve at the WT timepoints
    return float(np.sum(((sim - mean) / sd) ** 2))


def score_dlc(curves_by_xc: Mapping[int, np.ndarray], exp_dlc: pd.DataFrame,
              *, sd_floor_frac: float = 0.05, allowed_xc: Optional[Iterable[int]] = None,
              k_smoothing: int = 0) -> Tuple[float, int]:
    """Best-matching crosslinker per sim. Returns (distance, crosslinker). The argmin over
    crosslinkers is a data-driven choice (reported in the score table), not a tunable knob.
    allowed_xc restricts the argmin to a subset of the densities stored in the npz (None => all);
    it can only SUBSET what aggregation baked in. k_smoothing is forwarded to score_dlc_curve."""
    allow = {int(x) for x in allowed_xc} if allowed_xc is not None else None
    best: Tuple[float, int] | None = None
    for xc, curve in curves_by_xc.items():
        if allow is not None and int(xc) not in allow:
            continue
        c = np.asarray(curve, dtype=float)
        if c.size < 2:
            continue
        d = score_dlc_curve(c, exp_dlc, sd_floor_frac=sd_floor_frac, k_smoothing=k_smoothing)
        if np.isfinite(d) and (best is None or d < best[0]):
            best = (d, int(xc))
    return best if best is not None else (float("inf"), -1)


def score_dle(ecdf_sim: np.ndarray, exp_dle: pd.DataFrame) -> float:
    """1D Wasserstein area between the simulated recombination CDF and the WT CDF.
    Both are cumulative fractions in [0,1] on a shared [0,1] time grid. Lower = better."""
    s = np.clip(np.asarray(ecdf_sim, dtype=float), 0.0, 1.0)
    if s.size < 2:
        return float("inf")
    grid = np.linspace(0.0, 1.0, s.size)
    t_frac, mean, _sd = _exp_arrays(exp_dle)
    e = np.interp(grid, t_frac, mean, left=mean[0], right=mean[-1])
    e = np.clip(np.maximum.accumulate(e), 0.0, 1.0)   # a CDF: monotone non-decreasing
    return float(np.trapezoid(np.abs(s - e), x=grid))


def score_dle_cumulative(curve_sim: np.ndarray, exp_dle: pd.DataFrame) -> float:
    """L1 area between the simulated cumulative-DLE curve and the WT, on a shared
    [0,1] time grid. Cumulative DLE is a COUNT (mean extensions per cell), NOT a
    fraction: it is level-sensitive and may exceed 1, so -- unlike score_dle --
    nothing is clipped to [0,1] (clipping would throw away the >1 plateau that
    identifies p_recomb). Monotone-accumulate the WT only. Knob-free. Lower = better."""
    s = np.asarray(curve_sim, dtype=float)
    if s.size < 2:
        return float("inf")
    grid = np.linspace(0.0, 1.0, s.size)
    t_frac, mean, _sd = _exp_arrays(exp_dle)
    e = np.interp(grid, t_frac, mean, left=mean[0], right=mean[-1])
    e = np.maximum.accumulate(e)   # cumulative: monotone, NOT clipped to 1
    return float(np.trapezoid(np.abs(s - e), x=grid))
