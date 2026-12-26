"""Score a simulated curve (DLC, DLE) against the measured one, with a chi2:

    chi2 = sum over the measured points of ((simulated - measured) / sigma)^2

A correct model scores about the number of points, not 0. sigma depends on the experiment and on the
number of cells only, so the scores of two simulations can be compared.
"""

import numpy as np
import pandas as pd

from sherpa.analysis.observables import threshold


def curve_sigma(exp: pd.DataFrame, *, n_cells: int, max_weight_ratio: float) -> np.ndarray:
    """The error at each measured point: the spread between replicates, and the sampling noise of
    n_cells simulated cells.

    It is then kept within a band around its median, so that no point weighs more than
    `max_weight_ratio` times another (weight = 1 / sigma^2). The replicates are few, and not as many at
    each point: one very small error would otherwise decide the whole score. A point without sd takes
    the median."""
    p = np.clip(exp["mean"].to_numpy(dtype=float), 0.0, 1.0)
    s = np.sqrt(exp["sd"].to_numpy(dtype=float) ** 2 + p * (1.0 - p) / n_cells)
    median = np.median(s[s > 0])
    s = np.where(np.isfinite(s), s, median)
    band = max_weight_ratio ** 0.25
    return np.clip(s, median / band, median * band)


def chi2_curve(curve: np.ndarray, exp: pd.DataFrame, sigma: np.ndarray) -> float:
    """`curve` covers the whole simulation, evenly spaced; it is read at the measured times."""
    simulated = np.interp(exp["time_frac"], np.linspace(0.0, 1.0, len(curve)), curve)
    return float(np.sum(((simulated - exp["mean"].to_numpy(dtype=float)) / sigma) ** 2))


def weight_table(exp: pd.DataFrame, sigma: np.ndarray, quantile: float) -> pd.DataFrame:
    """What each measured point weighs in the score (weight_share), and how far a model may be from it,
    perfect everywhere else, and still be accepted (tol_alone)."""
    weight = 1.0 / sigma ** 2
    alone = np.sqrt(threshold(len(exp), quantile)) * sigma
    return pd.DataFrame({
        "time_hour": exp.get("time_hour", exp["time_frac"]), "mean": exp["mean"], "sd_reported": exp["sd"],
        "sigma_used": sigma, "weight_share": weight / weight.sum(),
        "tol_alone": alone, "tol_alone_pct_amplitude": 100.0 * alone / (exp["mean"].abs().max() or 1.0)})
