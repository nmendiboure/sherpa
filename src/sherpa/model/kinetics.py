"""The clock of a simulation, and the crosslinks of the DLC.

    dt           the model moves by steps of dt: every event falls on a step
    dump_every   the curves and the contacts are recorded at 0, dump_every, 2 dump_every ... n_hours

An event of step t is at the time (t + 1) dt, the end of this step. The tables give these times in
seconds, exact to one dt; dump_every only sets how fine the curves are.

A rate k (1/min) becomes the probability of an event during one step, p = 1 - exp(-k dt). At most
one event per step: this is right as long as k dt is small (warn_fast_rates).
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Mapping

import numpy as np


def times_in(duration: float, step: float, what: str) -> int:
    """How many `step` there are in `duration`. Refuse a part of a step: nothing is rounded."""
    n = round(duration / step)
    if abs(n * step - duration) > 1e-6 * step:
        raise ValueError(f"{what}: {duration:g} is not a multiple of {step:g}")
    return n


def _number(x: float) -> int | float:
    """2.0 -> 2: times that are whole seconds are written as such."""
    return int(x) if float(x).is_integer() else float(x)


class TimeGrid:
    """The steps and the dumps of a simulation. n_hours is in hours, dt and dump_every in seconds."""

    __slots__ = ("n_hours", "dt", "dt_minutes", "dump_every", "n_steps", "steps_per_dump", "n_dumps")

    def __init__(self, n_hours: float, dt: float, dump_every: float) -> None:
        if min(n_hours, dt, dump_every) <= 0:
            raise ValueError(f"n_hours ({n_hours}), dt ({dt}) and dump_every ({dump_every}) must be > 0")
        self.n_hours = _number(n_hours)
        self.dt = _number(dt)
        self.dt_minutes = self.dt / 60.0
        self.dump_every = _number(dump_every)
        self.steps_per_dump = times_in(dump_every, dt, "dump_every (s), in steps of dt")
        # one more dump than intervals: the first is at 0, the last at n_hours
        self.n_dumps = times_in(n_hours * 3600, dump_every, "n_hours (in s), in dumps of dump_every") + 1
        self.n_steps = (self.n_dumps - 1) * self.steps_per_dump

    # ------------------------------------------------------------------
    # Time
    # ------------------------------------------------------------------
    def seconds(self, step):
        """The time of the events of a step, or of an array of steps. -1 (never) stays -1."""
        step = np.asarray(step, dtype=np.int64)
        times = np.where(step < 0, -1, (step + 1) * self.dt)
        kind = np.int32 if isinstance(self.dt, int) else np.float32
        return times.astype(kind) if times.ndim else times.item()

    def at_dumps(self, curve: np.ndarray, start=0) -> np.ndarray:
        """The dumps of a curve [..., steps]: `start`, then its value at the end of each interval."""
        first = np.full((*curve.shape[:-1], 1), start, curve.dtype)
        k = self.steps_per_dump
        return np.concatenate([first, curve[..., k - 1::k]], axis=-1)

    def minutes_to_steps(self, t_minutes: float) -> float:
        return float(t_minutes) / self.dt_minutes

    # ------------------------------------------------------------------
    # Rates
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

    # ------------------------------------------------------------------
    # Is dt short enough?
    # ------------------------------------------------------------------
    def warn_fast_rates(self, rates: Mapping[str, float]) -> None:
        """Warn for each rate (1/min) with mu = k dt >= 0.1: more than 5 % off the underlying
        Poisson process, and more than 20 % off from mu = 0.5."""
        for name, k in rates.items():
            mu = float(k) * self.dt_minutes
            if mu >= 0.1:
                level = "severe" if mu >= 0.5 else "biased"
                warnings.warn(f"[Kinetics] {name}={k:.4g} min^-1 with dt={self.dt:.3g}s "
                              f"-> mu={mu:.3f} ({level}). Suggest dt <= {6.0 / k:.3g}s.",
                              RuntimeWarning, stacklevel=2)


def build_time_grid(parameters: Mapping[str, Any]) -> TimeGrid:
    """The TimeGrid of the `parameters:` of a yaml."""
    return TimeGrid(*(float(parameters[key]) for key in ("n_hours", "dt", "dump_every")))


def crosslink_capture(bp, xc: int):
    """Probability that a cell with `bp` nt of heteroduplex at the donor is captured by the DLC
    assay: psoralen crosslinks fall as a Poisson process of density 1/xc along the DNA, and one
    crosslink in any of the cell's joints links the two molecules, so P = 1 - exp(-bp/xc).
    xc <= 1 is the reference channel: the raw bp, no capture model."""
    bp = np.asarray(bp, dtype=np.float64)
    return bp if xc <= 1 else -np.expm1(-bp / float(xc))


def apply_crosslinks(arr2d: np.ndarray, crosslinkers, n_cells) -> np.ndarray:
    """DLC curve per crosslinker density: (len(crosslinkers), dumps), each the mean over
    `n_cells` of crosslink_capture(bp of that cell at that time).

    arr2d is [cells x dumps] engaged bp, almost all zeros (a few % of cells hold a joint at
    any time) and capture(0) = 0, so only the non-zero entries are visited -- once, for every
    density. No dense float copy of the matrix is ever made."""
    rows, cols = np.nonzero(arr2d)
    vals = arr2d[rows, cols]
    out = np.zeros((len(crosslinkers), arr2d.shape[1]), dtype=np.float32)
    for i, xc in enumerate(crosslinkers):
        out[i] = np.bincount(cols, weights=crosslink_capture(vals, xc), minlength=arr2d.shape[1])
    out /= n_cells
    return out
