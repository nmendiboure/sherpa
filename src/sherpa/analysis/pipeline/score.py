"""Distance-to-WT: one chi^2 per experiment, on the measured timepoints.

Both channels are the same object -- a chi^2 weighted by sqrt(sd_exp^2 + sd_sim^2), summed over
the experimental timepoints. A model that is exactly right scores chi2_{n_timepoints}, so the
acceptance is analytic (`accept`) and depends on the experiment alone: no bootstrap, no tuning,
no reference to the sims.

DLC and DLE are separate experiments, scored separately, never combined.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Optional, Tuple

import numpy as np
import pandas as pd


def _smooth(y: np.ndarray, k: int) -> np.ndarray:
    """Centred moving average of half-width k; the window shrinks at the edges (no padding bias)."""
    y = np.asarray(y, dtype=float)
    k = int(k)
    if k <= 0 or y.size < 3:
        return y
    kernel = np.ones(2 * k + 1)
    return np.convolve(y, kernel, mode="same") / np.convolve(np.ones_like(y), kernel, mode="same")


def _exp_arrays(exp: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (exp["time_frac"].to_numpy(dtype=float),
            exp["mean"].to_numpy(dtype=float),
            exp["sd"].to_numpy(dtype=float))


def sigma(sim: np.ndarray, exp: pd.DataFrame, *, sd_floor_frac: float = 0.05,
          n_cells: int = 0) -> np.ndarray:
    """chi^2 denominator: both sides of the comparison are noisy, so both belong in it.

    sd_exp is the reported replicate spread, floored at `sd_floor_frac` of the curve's OWN median
    sd so a reported zero cannot blow up chi^2. Relative to the sd scale, not the curve's peak:
    a peak-relative floor is a no-op on a fraction curve (DLC, peak ~0.01) but clobbers a CDF
    (DLE, peak 1 by construction). sd_sim is the binomial error over n_cells, read off the
    simulated curve; mildly conservative, it ignores the smoothing.
    """
    _t, mean, sd = _exp_arrays(exp)
    pos = sd[sd > 0]
    sd = np.maximum(sd, float(sd_floor_frac) * float(np.median(pos)) if pos.size else 0.0)
    if int(n_cells) <= 0:
        return sd
    p = np.clip(np.asarray(sim, dtype=float), 0.0, 1.0)
    return np.sqrt(sd ** 2 + p * (1.0 - p) / int(n_cells))


def chi2_curve(curve: np.ndarray, exp: pd.DataFrame, *, sd_floor_frac: float = 0.05,
               k_smoothing: int = 0, n_cells: int = 0) -> float:
    """chi^2 of one simulated curve against a WT curve, at the experimental timepoints.
    Lower = better, and a correct model scores ~n_timepoints, not ~0."""
    t_frac, mean, _sd = _exp_arrays(exp)
    c = _smooth(curve, k_smoothing)
    if c.size < 2:
        return float("inf")
    sim = np.interp(t_frac, np.linspace(0.0, 1.0, c.size), c)
    s = sigma(sim, exp, sd_floor_frac=sd_floor_frac, n_cells=n_cells)
    return float(np.sum(((sim - mean) / s) ** 2))


def accept(exp: pd.DataFrame, *, quantile: float = 0.95) -> float:
    """The chi^2 a correct model stays under with probability `quantile`. One dof per timepoint."""
    from scipy.stats import chi2
    return float(chi2.ppf(float(quantile), int(len(exp))))


def accept_joint(exp_dlc: pd.DataFrame, exp_dle: pd.DataFrame, *, quantile: float = 0.95) -> float:
    """Joint acceptance for the SUM of the two channel chi^2. DLC and DLE are separate,
    independent experiments (different assays), so at the true theta their standardised
    residuals are independent and d_dlc + d_dle ~ chi2_{n_dlc + n_dle}. The quantile of that
    combined distribution is the calibrated 'compatible with BOTH at once' threshold -- a real
    95% false-positive rate, unlike a Euclidean ball. Depends on the experiments alone."""
    from scipy.stats import chi2
    return float(chi2.ppf(float(quantile), int(len(exp_dlc)) + int(len(exp_dle))))


def score_dlc(curves_by_xc: Mapping[int, np.ndarray], exp_dlc: pd.DataFrame, *,
              sd_floor_frac: float = 0.05, allowed_xc: Optional[Iterable[int]] = None,
              k_smoothing: int = 0, n_cells: int = 0) -> Tuple[float, int]:
    """Best-matching crosslinker per sim -> (chi^2, crosslinker). The argmin is data-driven and
    reported, not a knob; allowed_xc can only subset what aggregation stored."""
    allow = {int(x) for x in allowed_xc} if allowed_xc is not None else None
    best: Tuple[float, int] | None = None
    for xc, curve in curves_by_xc.items():
        if allow is not None and int(xc) not in allow:
            continue
        c = np.asarray(curve, dtype=float)
        if c.size < 2:
            continue
        d = chi2_curve(c, exp_dlc, sd_floor_frac=sd_floor_frac, k_smoothing=k_smoothing,
                       n_cells=n_cells)
        if np.isfinite(d) and (best is None or d < best[0]):
            best = (d, int(xc))
    return best if best is not None else (float("inf"), -1)


def score_dle(ecdf_sim: np.ndarray, exp_dle: pd.DataFrame, *, sd_floor_frac: float = 0.05,
              n_cells: int = 0) -> float:
    """chi^2 of the simulated recombination ECDF against the WT, at the measured timepoints only.

    Not a whole-curve distance: the WT has four points and everything between them is
    interpolation, not data. Scoring the shape in between would penalise a sim for not being a
    straight line from 4 h to 6 h.
    """
    return chi2_curve(np.clip(np.asarray(ecdf_sim, dtype=float), 0.0, 1.0), exp_dle,
                      sd_floor_frac=sd_floor_frac, n_cells=n_cells)
