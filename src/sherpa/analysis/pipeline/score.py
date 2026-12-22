"""Score a simulated curve (DLC, DLE) against the measured one: chi2, and what is accepted."""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Tuple

import numpy as np
import pandas as pd


def smooth(y: np.ndarray, k: int) -> np.ndarray:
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


def sigma(exp: pd.DataFrame, *, max_weight_ratio: float = 4.0, n_cells: int = 0) -> np.ndarray:
    """chi^2 denominator: ONE frozen vector per curve, read off the experiment alone.

    Two terms, both evaluated at the MEASURED value:
      - sd_exp, the reported replicate spread;
      - the simulation's own sampling noise over n_cells (binomial). Evaluated at the candidate's
        own value instead, it would be a moving target -- a sim that overshoots buys itself a
        wider error bar, so overshooting costs less than undershooting -- and every candidate
        would be scored on its own weights, which is not a distance.

    Then the BAND, which is what this function is really about. sigma is clipped to
    [median/c, median*c] with c = max_weight_ratio**(1/4), so no timepoint's weight 1/sigma^2
    exceeds `max_weight_ratio` times another's. Unclipped, the WT DLE (SEM, 5000 cells) hands
    2 h 96.6% of the total weight and leaves 0.5% for 8 h: a 200:1 ratio, so that curve is not
    fitted, its first point is. The reported spread cannot support that ratio. It rests on a
    handful of replicates, and on a DIFFERENT handful per timepoint -- the sd/sem ratio of the WT
    files puts n at 2, 17, 3, 12, 7, 2 along the DLC curve and 7, 8, 12, 11 along the DLE -- so an
    error bar that is 10x another's is mostly telling us how many replicates that timepoint got.
    The band keeps the part of the difference the replicates can support and drops the rest.

    This is a statement about the error model, not a re-weighting of a correct one, so the
    acceptance stays chi2_{n} (`accept`). max_weight_ratio = 1 makes every timepoint weigh the
    same (a plain Euclidean distance, one scale for the curve); a large value restores the raw
    1/sd^2 weighting. The lower clip subsumes the old sd floor: a reported zero cannot blow up
    chi^2 because it lands on median/c. A missing sd (a single-replicate timepoint) has no spread
    of its own and gets the median, i.e. an average weight.

    `sd` is whatever error the experiment table carries: the SD, or the SEM when it was read with
    `sem=True` (io.experiment.read_exp_curve).
    """
    _t, mean, sd = _exp_arrays(exp)
    s = np.asarray(sd, dtype=float)
    if int(n_cells) > 0:
        p = np.clip(mean, 0.0, 1.0)
        s = np.sqrt(s ** 2 + p * (1.0 - p) / int(n_cells))
    pos = s[s > 0]
    if not pos.size:
        return s                                     # degenerate curve: caller's guard applies
    med = float(np.median(pos))
    s = np.where(np.isfinite(s), s, med)
    r = float(max_weight_ratio)
    if r <= 1.0:
        return np.full_like(s, med)
    c = r ** 0.25                                    # ratio in sigma is c^2, in weight c^4 = r
    return np.clip(s, med / c, med * c)


def chi2_curve(curve: np.ndarray, exp: pd.DataFrame, *, max_weight_ratio: float = 4.0,
               k_smoothing: int = 0, n_cells: int = 0) -> float:
    """chi^2 of one simulated curve against a WT curve, at the experimental timepoints.
    Lower = better, and a correct model scores ~n_timepoints, not ~0. sigma does not depend on
    the candidate, so this is a weighted Euclidean distance: two sims are directly comparable."""
    t_frac, mean, _sd = _exp_arrays(exp)
    c = smooth(curve, k_smoothing)
    if c.size < 2:
        return float("inf")
    sim = np.interp(t_frac, np.linspace(0.0, 1.0, c.size), c)
    s = sigma(exp, max_weight_ratio=max_weight_ratio, n_cells=n_cells)
    return float(np.sum(((sim - mean) / s) ** 2))


def accept(exp: pd.DataFrame, *, quantile: float = 0.95) -> float:
    """The chi^2 a correct model stays under with probability `quantile`. One dof per timepoint."""
    from scipy.stats import chi2
    return float(chi2.ppf(float(quantile), int(len(exp))))


def accept_joint(*exps: Optional[pd.DataFrame], quantile: float = 0.95) -> float:
    """Joint acceptance for the SUM of the channel chi^2. DLC and DLE are separate,
    independent experiments (different assays), so at the true theta their standardised
    residuals are independent and d_dlc + d_dle ~ chi2_{n_dlc + n_dle}. The quantile of that
    combined distribution is the calibrated 'compatible with ALL at once' threshold -- a real
    95% false-positive rate, unlike a Euclidean ball. Depends on the experiments alone.

    Takes any number of curves; a missing one (None) contributes no dof, so with a single curve
    this is just `accept` of that curve."""
    from scipy.stats import chi2
    n = sum(int(len(e)) for e in exps if e is not None)
    if n <= 0:
        raise ValueError("accept_joint needs at least one experimental curve")
    return float(chi2.ppf(float(quantile), n))


def score_dlc(curves_by_xc: Mapping[int, np.ndarray], exp_dlc: pd.DataFrame, *,
              max_weight_ratio: float = 4.0, allowed_xc: Optional[Iterable[int]] = None,
              k_smoothing: int = 0, n_cells: int = 0) -> Tuple[float, int]:
    """Best-matching crosslinker per sim -> (chi^2, crosslinker). The argmin is data-driven and
    reported, not a knob; allowed_xc can only subset what aggregation stored, and a density it
    names that was not stored is an error, never a silent skip (FitStage checks it up front).
    xc <= 1 is the raw-bp reference channel, not a capture probability: never scored."""
    allow = {int(x) for x in allowed_xc} if allowed_xc is not None else None
    if allow is not None:
        missing = allow - {int(x) for x in curves_by_xc}
        if missing:
            raise ValueError(f"crosslinker density {sorted(missing)} not stored for this sim "
                             f"(stored: {sorted(int(x) for x in curves_by_xc if int(x) > 1)})")
    best: Tuple[float, int] | None = None
    for xc, curve in curves_by_xc.items():
        if int(xc) <= 1 or (allow is not None and int(xc) not in allow):
            continue
        c = np.asarray(curve, dtype=float)
        if c.size < 2:
            continue
        d = chi2_curve(c, exp_dlc, max_weight_ratio=max_weight_ratio, k_smoothing=k_smoothing,
                       n_cells=n_cells)
        if np.isfinite(d) and (best is None or d < best[0]):
            best = (d, int(xc))
    return best if best is not None else (float("inf"), -1)


def score_dle(ecdf_sim: np.ndarray, exp_dle: pd.DataFrame, *, max_weight_ratio: float = 4.0,
              n_cells: int = 0) -> float:
    """chi^2 of the simulated D-loop extension ECDF against the WT, at the measured timepoints only.

    Not a whole-curve distance: the WT has four points and everything between them is
    interpolation, not data. Scoring the shape in between would penalise a sim for not being a
    straight line from 4 h to 6 h.
    """
    return chi2_curve(np.clip(np.asarray(ecdf_sim, dtype=float), 0.0, 1.0), exp_dle,
                      max_weight_ratio=max_weight_ratio, n_cells=n_cells)


def weight_table(exp: pd.DataFrame, *, max_weight_ratio: float = 4.0, n_cells: int = 0,
                 quantile: float = 0.95) -> pd.DataFrame:
    """Who actually decides the ranking, one row per measured timepoint.

    `weight_share` is that point's share of sum(1/sigma^2) -- the fraction of the ranking it owns
    when a model is off by the same absolute amount everywhere. `tol_alone` is the flip side and
    the one to read: how far off a model may be AT THAT POINT ALONE, everything else perfect,
    before it spends the whole chi2_{n,q} budget. A curve whose tolerances differ by an order of
    magnitude is not being fitted as a curve, and that is what the band exists to prevent.
    """
    t, mean, sd = _exp_arrays(exp)
    s = sigma(exp, max_weight_ratio=max_weight_ratio, n_cells=n_cells)
    w = 1.0 / s ** 2
    tol = float(np.sqrt(accept(exp, quantile=quantile))) * s
    amp = float(np.max(np.abs(mean))) or 1.0
    return pd.DataFrame({
        "time_hour": exp["time_hour"].to_numpy() if "time_hour" in exp.columns else t,
        "mean": mean, "sd_reported": sd, "sigma_used": s,
        "weight_share": w / w.sum(),
        "tol_alone": tol, "tol_alone_pct_amplitude": 100.0 * tol / amp,
    })
