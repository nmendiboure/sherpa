"""Single source of truth for the combined DLC+DLE calibration objective.

`reduce/distances.py` writes, per donor, a DLC and a DLE ``score_total`` (lower =
better) on a FIXED, batch-independent scale -- so a sim's distance does not drift
when the batch is re-merged or grown by active learning. Everything downstream
(ABC posterior, Sobol/Borgonovo target, the surrogate target, the phase-diagram
colour) needs ONE scalar per sim that balances the two curves. There are two ways
to collapse the pair, and the choice is scientific, so it lives in one place:

  scale="rank" (default, current behaviour)
      Rank-normalise each objective to (0, 1] and combine. Robust to the two
      scores living on different scales. BUT the ranks depend on the sampled
      population, so a given sim's combined value CHANGES if the batch is
      re-merged / grown -- exactly the drift distances.py was built to avoid.
      Correct only WITHIN one fixed batch.

  scale="fixed"  (recommended for cross-batch / active-learning work)
      Combine the raw (already batch-independent) ``score_total`` values
      directly. Comparable across batches/merges -- matches the contract in
      distances.py -- at the cost of letting whichever score has the larger
      spread weigh more in the sum.

Pick one per study and keep it. Because abc / active / variance / phase_diagram
now all import from here, the acceptance threshold, the Sobol target, the
surrogate target and the phase-diagram colour are byte-identical instead of four
silently-diverging copies of ``_rank01(a) + _rank01(b)``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def rank01(s) -> np.ndarray:
    """Rank-normalise to (0, 1] using average ranks (robust to the raw scale)."""
    s = pd.Series(s)
    return s.rank(method="average").to_numpy(dtype=float) / max(1, len(s))


def combine(d_dlc, d_dle, *, scale: str = "rank", how: str = "sum") -> np.ndarray:
    """Collapse the per-donor DLC and DLE distances into one (lower = better).

    scale : "rank" rank-normalises each side first (within-batch);
            "fixed" uses the raw, batch-independent score_totals (cross-batch).
    how   : "sum" balances both curves; "max" is the worst-of-the-two.
    """
    a = np.asarray(d_dlc, dtype=float)
    b = np.asarray(d_dle, dtype=float)
    if scale == "rank":
        a, b = rank01(a), rank01(b)
    elif scale != "fixed":
        raise ValueError(f"scale must be 'rank' or 'fixed', got {scale!r}")
    if how == "max":
        return np.maximum(a, b)
    if how == "sum":
        return a + b
    raise ValueError(f"how must be 'sum' or 'max', got {how!r}")


def load(calib_dir, donor: str, *, scale: str = "rank", how: str = "sum") -> pd.DataFrame:
    """Read a donor's two score tables and return one row per sim.

    Columns: uid, score_total_dlc, score_total_dle, objective (the combined
    distance per :func:`combine`).
    """
    calib_dir = Path(calib_dir)
    dlc = pd.read_csv(calib_dir / f"dlc_calibration_{donor}_scores.tsv",
                      sep="\t", dtype={"uid": str})[["uid", "score_total"]]
    dle = pd.read_csv(calib_dir / f"dle_calibration_{donor}_scores.tsv",
                      sep="\t", dtype={"uid": str})[["uid", "score_total"]]
    m = dlc.merge(dle, on="uid", suffixes=("_dlc", "_dle"))
    m["objective"] = combine(m["score_total_dlc"], m["score_total_dle"], scale=scale, how=how)
    return m
