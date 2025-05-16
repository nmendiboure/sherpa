from __future__ import annotations

from typing import Optional, Dict
from scipy.signal import convolve

import matplotlib.pyplot as plt
import numpy as np


# -----------------------------------------------------------------------------
# Deterministic plateau detection on fitted curve
# -----------------------------------------------------------------------------
def find_plateau(
    x: np.ndarray,
    y: np.ndarray,
    kernel_size: int,
    tol_step: float = 0.01,
    min_duration: float = 0.05
) -> Optional[Dict[str, any]]:
    """
    Sweeps tolerance from 0 up by tol_step to find the first steady-state region
    where smoothed y >= (1 - tol) * peak for at least min_duration fraction of x.

    Returns start_x, end_x, threshold_value or None if not found.
    """
    # Smooth signal
    kernel = np.ones(kernel_size) / kernel_size
    smoothed = convolve(y, kernel, mode='same')
    peak = smoothed.max()
    n = len(x)
    min_len = int(np.ceil(min_duration * n))

    # Precompute boolean masks for efficiency
    for tol in np.arange(0.0, 1.0 + tol_step, tol_step):
        thresh = (1 - tol) * peak
        mask = smoothed >= thresh
        # find contiguous True runs
        diff = np.diff(np.concatenate(([0], mask.view(np.int8), [0])))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        lengths = ends - starts
        valid = lengths >= min_len
        if np.any(valid):
            idx = np.where(valid)[0][0]
            return {
                "start": int(starts[idx]),
                "end": int(ends[idx]) - 1,
                "threshold": float(thresh),
                "tolerance": float(tol),
                "duration": float(lengths[idx] / n),
            }
    return None
