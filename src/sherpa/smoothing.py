"""The one smoothing of the project, for the figures of a run and for the analyses.

A window slides along the curve, centred on each point. Its width is given ON EACH SIDE, in the unit
of the axis: seconds for a curve in time, bp along the genome, levels for a parameter. 0 = none.
"""

from typing import Callable

import numpy as np

from sherpa.model.kinetics import times_in


def points_each_side(width: float, step: float, name: str) -> int:
    """`width` in points of a curve that has one every `step`. Refused if it falls between two."""
    if width < 0:
        raise ValueError(f"{name} must be >= 0 (0 = no smoothing), got {width:g}")
    return times_in(width, step, name)


def smooth(curve, each_side: int, average: Callable = np.nanmean) -> np.ndarray:
    """The average of each point and its `each_side` neighbours on each side; np.nanmedian ignores
    the isolated peaks. At the ends the window is cut, and a missing value is left out."""
    curve = np.asarray(curve, dtype=float)
    if each_side == 0 or curve.size == 0:
        return curve
    padded = np.pad(curve, each_side, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * each_side + 1)
    out = np.full(curve.size, np.nan)
    known = np.isfinite(windows).any(axis=1)
    out[known] = average(windows[known], axis=1)
    return out
