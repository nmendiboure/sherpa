"""
Time grid and rate -> per-step probability conversion.

TimeGrid owns (n_hours, dt) and exposes n_timepoints. It maps a rate
k (1/min) to the per-step Bernoulli probability

    p = 1 - exp(-k * dt / 60)

The dimensionless mu = k * dt / 60 measures the tau-leaping bias:
diagnose_rates() warns when mu >= 0.1 ("biased", >5% off) or
mu >= 0.5 ("severe", >20% off). Below 0.1 the Bernoulli scheme
matches the underlying Poisson process within typical Monte-Carlo noise.
"""
from __future__ import annotations

import math
import warnings
from typing import Mapping


class TimeGrid:
    """Maps (n_hours, dt) to n_timepoints and converts rates to probabilities."""

    __slots__ = ("n_hours", "dt_seconds", "dt_minutes", "n_timepoints")

    def __init__(self, n_hours: float, dt_seconds: float) -> None:
        if n_hours <= 0.0 or dt_seconds <= 0.0:
            raise ValueError(
                f"n_hours and dt_seconds must be strictly positive "
                f"(got n_hours={n_hours}, dt_seconds={dt_seconds})."
            )
        self.n_hours: float    = float(n_hours)
        self.dt_seconds: float = float(dt_seconds)
        self.dt_minutes: float = self.dt_seconds / 60.0
        self.n_timepoints: int = int(round(self.n_hours * 3600.0 / self.dt_seconds))
        if self.n_timepoints < 1:
            raise ValueError(
                f"n_hours={n_hours} and dt={dt_seconds}s yield "
                f"{self.n_timepoints} steps; at least 1 is required."
            )

    def __repr__(self) -> str:
        return (
            f"TimeGrid(n_hours={self.n_hours}, dt={self.dt_seconds}s "
            f"[={self.dt_minutes:.4f} min], n_timepoints={self.n_timepoints})"
        )

    # ------------------------------------------------------------------
    # Conversions
    # ------------------------------------------------------------------
    def rate_to_prob(self, k_per_min: float) -> float:
        """Rate (min^-1) -> per-step Bernoulli probability."""
        if k_per_min <= 0.0:
            return 0.0
        return 1.0 - math.exp(-k_per_min * self.dt_minutes)

    def minutes_to_steps(self, t_minutes: float) -> float:
        return float(t_minutes) / self.dt_minutes

    def gamma_shape_scale_from_min(
        self, mean_minutes: float, sd_minutes: float,
    ) -> tuple[float, float]:
        """(mean, sd) in minutes -> (shape, scale) of a Gamma in step units."""
        if mean_minutes <= 0.0 or sd_minutes <= 0.0:
            raise ValueError(
                f"mean and sd must be > 0 (got mean={mean_minutes}, sd={sd_minutes})."
            )
        mean_steps = self.minutes_to_steps(mean_minutes)
        sd_steps   = self.minutes_to_steps(sd_minutes)
        shape = (mean_steps / sd_steps) ** 2
        scale = (sd_steps ** 2) / mean_steps
        return shape, scale

    # ------------------------------------------------------------------
    # Calibration diagnostic
    # ------------------------------------------------------------------
    def diagnose_rates(self, rates: Mapping[str, float]) -> None:
        """Warn once per rate whose mu = k * dt / 60 exceeds 0.1."""
        for name, k in rates.items():
            if k is None:
                continue
            k = float(k)
            mu = k * self.dt_minutes
            if mu < 0.1:
                continue
            level = "severe" if mu >= 0.5 else "biased"
            suggested = 60.0 * 0.1 / k
            warnings.warn(
                f"[Kinetics] {name}={k:.4g} min^-1 with dt={self.dt_seconds:.3g}s "
                f"-> mu={mu:.3f} ({level}). Suggest dt <= {suggested:.3g}s.",
                RuntimeWarning,
                stacklevel=2,
            )


def build_time_grid(parameters: Mapping[str, object]) -> TimeGrid:
    """Build a TimeGrid from a YAML parameters dict. n_timepoints is derived."""
    if "n_hours" not in parameters or "dt" not in parameters:
        raise KeyError("Parameters must contain 'n_hours' (h) and 'dt' (s).")
    return TimeGrid(
        n_hours=float(parameters["n_hours"]),     # type: ignore[arg-type]
        dt_seconds=float(parameters["dt"]),       # type: ignore[arg-type]
    )
