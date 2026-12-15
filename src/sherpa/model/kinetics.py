"""Time grid and rate -> per-step probability conversion.

TimeGrid owns (n_hours, dt, capture_every) and exposes n_timepoints. It
maps a rate k (1/min) to the per-step Bernoulli probability

    p = 1 - exp(-k * dt / 60)

The dimensionless mu = k * dt / 60 measures the tau-leaping bias:
diagnose_rates() warns when mu >= 0.1 ("biased", >5% off) or
mu >= 0.5 ("severe", >20% off). Below 0.1 the Bernoulli scheme
matches the underlying Poisson process within typical Monte-Carlo noise.

n_timepoints is **snapped** to a multiple of ``capture_every`` so that the
recording stride divides the simulation horizon exactly. The actual
simulated duration is exposed as ``effective_n_hours`` for traceability;
it can differ from the requested ``n_hours`` by at most
``capture_every * dt_seconds`` (a few seconds in practice).
"""

from __future__ import annotations

import math
import warnings
from typing import Mapping

import numpy as np


class TimeGrid:
    """Maps (n_hours, dt) to n_timepoints and converts rates to probabilities.

    Parameters
    ----------
    n_hours : float
        Target simulated duration, in hours.
    dt_seconds : float
        Integration timestep, in seconds.
    capture_every : int, default 1
        Recording stride (in steps). ``n_timepoints`` is snapped to the
        nearest multiple of ``capture_every`` so that the invariant
        ``n_timepoints % capture_every == 0`` holds by construction.
    """

    __slots__ = (
        "n_hours",
        "dt_seconds",
        "dt_minutes",
        "n_timepoints",
        "capture_every",
        "effective_n_hours",
    )

    def __init__(
        self,
        n_hours: float,
        dt_seconds: float,
        capture_every: int = 1,
    ) -> None:
        if n_hours <= 0.0 or dt_seconds <= 0.0:
            raise ValueError(
                f"n_hours and dt_seconds must be strictly positive "
                f"(got n_hours={n_hours}, dt_seconds={dt_seconds})."
            )
        capture_every = int(capture_every)
        if capture_every < 1:
            raise ValueError(
                f"capture_every must be >= 1 (got {capture_every})."
            )

        self.n_hours: float    = float(n_hours)
        self.dt_seconds: float = float(dt_seconds)
        self.dt_minutes: float = self.dt_seconds / 60.0
        self.capture_every: int = capture_every

        # Number of raw steps that best matches the requested duration, then
        # snap to the nearest multiple of capture_every so the simulation
        # invariant n_timepoints % capture_every == 0 holds by construction.
        n_raw = round(self.n_hours * 3600.0 / self.dt_seconds)
        if n_raw < capture_every:
            # The requested horizon is shorter than one capture window:
            # snap up to exactly one window so we still emit one record.
            n_blocks = 1
        else:
            n_blocks = round(n_raw / capture_every)
        self.n_timepoints: int     = n_blocks * capture_every
        self.effective_n_hours: float = self.n_timepoints * self.dt_seconds / 3600.0

    def __repr__(self) -> str:
        return (
            f"TimeGrid(n_hours={self.n_hours}, dt={self.dt_seconds}s "
            f"[={self.dt_minutes:.4f} min], n_timepoints={self.n_timepoints}, "
            f"capture_every={self.capture_every}, "
            f"effective_n_hours={self.effective_n_hours:.6f})"
        )

    # ------------------------------------------------------------------
    # Conversions
    # ------------------------------------------------------------------
    def rate_to_prob(self, k_per_min: float) -> float:
        """Rate (min^-1) -> per-step Bernoulli probability."""
        if k_per_min <= 0.0:
            return 0.0
        return 1.0 - math.exp(-k_per_min * self.dt_minutes)

    def competing_rates_to_probs(
        self, rate_a_per_min: float, rate_b_per_min: float,
    ) -> tuple[float, float]:
        """Convert two competing rates into mutually exclusive probabilities."""
        rate_a = max(0.0, float(rate_a_per_min))
        rate_b = max(0.0, float(rate_b_per_min))
        total_rate = rate_a + rate_b
        if total_rate == 0.0:
            return 0.0, 0.0

        p_any = -math.expm1(-total_rate * self.dt_minutes)
        return p_any * rate_a / total_rate, p_any * rate_b / total_rate

    def minutes_to_steps(self, t_minutes: float) -> float:
        return float(t_minutes) / self.dt_minutes

    # ------------------------------------------------------------------
    # Calibration diagnostic
    # ------------------------------------------------------------------
    def diagnose_rates(self, rates: Mapping[str, float], *, strict: bool = False) -> None:
        """Warn -- or, if ``strict``, raise -- per rate whose mu = k * dt / 60 is high.

        mu >= 0.1 ("biased", >5% off the underlying Poisson process) always warns.
        mu >= 0.5 ("severe", >20% off) is quantitatively meaningless; with
        ``strict=True`` it raises a ValueError so a calibration sweep fails fast at
        setup instead of silently emitting biased trajectories that the user may
        never notice (the per-Simu warning is only printed, not raised). ``strict``
        defaults to False for back-compat; enable it with ``strict_rates: true`` in
        the YAML parameters.
        """
        severe_hits: list[str] = []
        for name, k in rates.items():
            if k is None:
                continue
            k = float(k)
            mu = k * self.dt_minutes
            if mu < 0.1:
                continue
            level = "severe" if mu >= 0.5 else "biased"
            suggested = 60.0 * 0.1 / k
            msg = (
                f"[Kinetics] {name}={k:.4g} min^-1 with dt={self.dt_seconds:.3g}s "
                f"-> mu={mu:.3f} ({level}). Suggest dt <= {suggested:.3g}s."
            )
            if level == "severe" and strict:
                severe_hits.append(msg)
                continue
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

        if severe_hits:
            raise ValueError(
                "Severe tau-leaping bias (mu >= 0.5, >20% rate error) with "
                "strict_rates enabled:\n  " + "\n  ".join(severe_hits)
            )


def build_time_grid(parameters: Mapping[str, object]) -> TimeGrid:
    """Build a TimeGrid from a YAML parameters dict.

    Both ``n_hours`` (hours) and ``dt`` (seconds) are required.
    ``capture_every`` (steps) and ``capture_every_min`` (minutes) are
    mutually exclusive -- if both are present, they must agree within
    one step, otherwise a ValueError is raised. ``capture_every_min`` is
    preferred as the canonical input; ``capture_every`` (steps) is then
    derived. Defaults to 1 (record every step) if neither is set.
    """
    if "n_hours" not in parameters or "dt" not in parameters:
        raise KeyError("Parameters must contain 'n_hours' (h) and 'dt' (s).")

    n_hours    = float(parameters["n_hours"])      # type: ignore[arg-type]
    dt_seconds = float(parameters["dt"])           # type: ignore[arg-type]
    dt_minutes = dt_seconds / 60.0

    has_min   = "capture_every_min" in parameters
    has_steps = "capture_every" in parameters

    if has_min:
        ce_from_min = max(1, round(
            float(parameters["capture_every_min"]) * 60.0 / dt_seconds   # type: ignore[arg-type]
        ))
        if has_steps:
            ce_from_steps = int(parameters["capture_every"])             # type: ignore[arg-type]
            if abs(ce_from_min - ce_from_steps) > 1:
                raise ValueError(
                    f"capture_every_min ({parameters['capture_every_min']} min "
                    f"-> {ce_from_min} steps) disagrees with capture_every "
                    f"({ce_from_steps} steps). Specify only one."
                )
        capture_every = ce_from_min
    elif has_steps:
        capture_every = max(1, int(parameters["capture_every"]))         # type: ignore[arg-type]
    else:
        capture_every = 1

    return TimeGrid(
        n_hours=n_hours,
        dt_seconds=dt_seconds,
        capture_every=capture_every,
    )


def crosslink_capture(bp, xc: int):
    """Probability that a cell with `bp` nt of heteroduplex at the donor is captured by the DLC
    assay: psoralen crosslinks fall as a Poisson process of density 1/xc along the DNA, and one
    crosslink in any of the cell's joints links the two molecules, so P = 1 - exp(-bp/xc).
    xc <= 1 is the reference channel: the raw bp, no capture model."""
    bp = np.asarray(bp, dtype=np.float64)
    return bp if xc <= 1 else -np.expm1(-bp / float(xc))


def apply_crosslinks(arr2d: np.ndarray, crosslinkers, n_cells) -> np.ndarray:
    """DLC curve per crosslinker density: (len(crosslinkers), timepoints), each the mean over
    `n_cells` of crosslink_capture(bp of that cell at that time).

    arr2d is [cells x timepoints] engaged bp, almost all zeros (a few % of cells hold a joint at
    any time) and capture(0) = 0, so only the non-zero entries are visited -- once, for every
    density. No dense float copy of the matrix is ever made."""
    rows, cols = np.nonzero(arr2d)
    vals = arr2d[rows, cols]
    out = np.zeros((len(crosslinkers), arr2d.shape[1]), dtype=np.float32)
    for i, xc in enumerate(crosslinkers):
        out[i] = np.bincount(cols, weights=crosslink_capture(vals, xc), minlength=arr2d.shape[1])
    out /= n_cells
    return out


def apply_crosslink(arr2d: np.ndarray, xc: int, n_cells) -> np.ndarray:
    """One density of apply_crosslinks."""
    return apply_crosslinks(arr2d, [xc], n_cells)[0]
