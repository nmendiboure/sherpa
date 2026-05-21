"""Unit tests for sherpa.classes.kinetics.

Cover:
  - rate_to_prob       : exact formula and boundary cases
  - TimeGrid.__init__  : derivation, capture_every snap, error paths
  - gamma_shape_scale_from_min
  - build_time_grid    : missing keys, mutual exclusion of capture_every*
  - diagnose_rates     : warning regimes
"""
from __future__ import annotations

import math
import warnings

import pytest

from sherpa.classes.kinetics import TimeGrid, build_time_grid


# ----------------------------------------------------------------------------
# rate_to_prob
# ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "k_per_min, dt_seconds, expected",
    [
        # Canonical SHERPA values: round-trip with the legacy probabilities.
        (0.8505,  2.88,  0.04),    # kon
        (1.7371,  2.88,  0.08),    # koff1
        (0.0208,  2.88,  0.001),   # koff2
        (2.1950,  2.88,  0.10),    # kdloop
        (0.1044,  2.88,  0.005),   # kjump
        (0.1673,  2.88,  0.008),   # krec
    ],
)
def test_rate_to_prob_matches_legacy(k_per_min, dt_seconds, expected):
    tg = TimeGrid(n_hours=8, dt_seconds=dt_seconds)
    p = tg.rate_to_prob(k_per_min)
    assert p == pytest.approx(expected, abs=1e-4)


def test_rate_to_prob_zero_rate():
    tg = TimeGrid(n_hours=1, dt_seconds=1)
    assert tg.rate_to_prob(0.0) == 0.0


def test_rate_to_prob_negative_returns_zero():
    """Negative rate is treated as 0 (silently). Defensive contract."""
    tg = TimeGrid(n_hours=1, dt_seconds=1)
    assert tg.rate_to_prob(-1.5) == 0.0


def test_rate_to_prob_small_dt_linear_limit():
    """For mu << 1, p ≈ k * dt / 60 (linear regime)."""
    tg = TimeGrid(n_hours=1, dt_seconds=0.01)  # dt_min = 1.667e-4
    k = 0.5
    p = tg.rate_to_prob(k)
    assert p == pytest.approx(k * tg.dt_minutes, rel=1e-4)


def test_rate_to_prob_large_dt_saturates_close_to_one():
    """For mu of order 10, p is very close to 1 (within float64 precision)."""
    tg = TimeGrid(n_hours=1, dt_seconds=60.0)  # dt_min = 1
    p = tg.rate_to_prob(10.0)  # mu = 10
    assert 1.0 - p < 1e-3
    assert p < 1.0


# ----------------------------------------------------------------------------
# TimeGrid construction and snap
# ----------------------------------------------------------------------------
def test_timegrid_canonical_legacy():
    tg = TimeGrid(n_hours=8, dt_seconds=2.88)
    assert tg.n_timepoints == 10000
    assert tg.dt_minutes == pytest.approx(0.048)
    assert tg.capture_every == 1
    assert tg.effective_n_hours == pytest.approx(8.0, abs=1e-6)


def test_timegrid_snaps_to_capture_every():
    """n_timepoints must be a multiple of capture_every by construction."""
    tg = TimeGrid(n_hours=8, dt_seconds=2.88, capture_every=50)
    assert tg.n_timepoints % 50 == 0
    assert tg.n_timepoints == 10000


def test_timegrid_snaps_non_divisor():
    """n_raw = 16941 with capture_every=50 -> round(16941/50)*50 = 16950."""
    # n_hours = 8, dt = 1.7 -> n_raw = round(28800/1.7) = 16941
    tg = TimeGrid(n_hours=8, dt_seconds=1.7, capture_every=50)
    assert tg.n_timepoints % 50 == 0
    # snap should keep us close to 16941
    assert abs(tg.n_timepoints - 16941) <= 50


def test_timegrid_minimum_one_capture_window():
    """If n_raw < capture_every, snap up to one window so we still record."""
    tg = TimeGrid(n_hours=0.001, dt_seconds=2.88, capture_every=100)
    assert tg.n_timepoints == 100


def test_timegrid_rejects_nonpositive_n_hours():
    with pytest.raises(ValueError):
        TimeGrid(n_hours=0, dt_seconds=1)
    with pytest.raises(ValueError):
        TimeGrid(n_hours=-1, dt_seconds=1)


def test_timegrid_rejects_nonpositive_dt():
    with pytest.raises(ValueError):
        TimeGrid(n_hours=1, dt_seconds=0)
    with pytest.raises(ValueError):
        TimeGrid(n_hours=1, dt_seconds=-0.5)


def test_timegrid_rejects_capture_every_zero():
    with pytest.raises(ValueError):
        TimeGrid(n_hours=1, dt_seconds=1, capture_every=0)


def test_timegrid_effective_n_hours_close_to_target():
    """The snap-induced drift must be smaller than one capture window."""
    tg = TimeGrid(n_hours=8, dt_seconds=1.7, capture_every=50)
    one_window_hours = tg.capture_every * tg.dt_seconds / 3600.0
    assert abs(tg.effective_n_hours - 8.0) <= one_window_hours


# ----------------------------------------------------------------------------
# minutes_to_steps and gamma_shape_scale_from_min
# ----------------------------------------------------------------------------
def test_minutes_to_steps_inverse_of_dt_minutes():
    tg = TimeGrid(n_hours=8, dt_seconds=2.88)
    assert tg.minutes_to_steps(45.0) == pytest.approx(45.0 / tg.dt_minutes)


def test_gamma_shape_scale_matches_45_15_legacy():
    """Resection: 45 +/- 15 min on the 8h/10000-step grid -> shape=9, scale~104."""
    tg = TimeGrid(n_hours=8, dt_seconds=2.88)
    shape, scale = tg.gamma_shape_scale_from_min(45.0, 15.0)
    assert shape == pytest.approx(9.0)
    assert scale == pytest.approx(937.5 / 9.0, rel=1e-6)


def test_gamma_shape_scale_rescales_with_dt():
    """Shape is dt-invariant; scale follows dt linearly."""
    tg1 = TimeGrid(n_hours=8, dt_seconds=2.88)
    tg2 = TimeGrid(n_hours=8, dt_seconds=0.5)
    s1, _ = tg1.gamma_shape_scale_from_min(45.0, 15.0)
    s2, _ = tg2.gamma_shape_scale_from_min(45.0, 15.0)
    assert s1 == pytest.approx(s2)


def test_gamma_shape_scale_rejects_nonpositive():
    tg = TimeGrid(n_hours=1, dt_seconds=1)
    with pytest.raises(ValueError):
        tg.gamma_shape_scale_from_min(0, 15)
    with pytest.raises(ValueError):
        tg.gamma_shape_scale_from_min(45, -1)


# ----------------------------------------------------------------------------
# build_time_grid
# ----------------------------------------------------------------------------
def test_build_time_grid_minimal():
    tg = build_time_grid({"n_hours": 8, "dt": 2.88})
    assert tg.n_timepoints == 10000
    assert tg.capture_every == 1


def test_build_time_grid_with_capture_every_min():
    tg = build_time_grid({"n_hours": 8, "dt": 2.88, "capture_every_min": 2.4})
    assert tg.capture_every == 50
    assert tg.n_timepoints % 50 == 0


def test_build_time_grid_with_legacy_capture_every():
    tg = build_time_grid({"n_hours": 8, "dt": 2.88, "capture_every": 50})
    assert tg.capture_every == 50
    assert tg.n_timepoints % 50 == 0


def test_build_time_grid_missing_n_hours():
    with pytest.raises(KeyError):
        build_time_grid({"dt": 1.0})


def test_build_time_grid_missing_dt():
    with pytest.raises(KeyError):
        build_time_grid({"n_hours": 8})


def test_build_time_grid_conflict_capture_every():
    """capture_every and capture_every_min disagree -> ValueError."""
    with pytest.raises(ValueError):
        build_time_grid({
            "n_hours": 8, "dt": 2.88,
            "capture_every_min": 2.4,   # -> 50 steps
            "capture_every": 100,       # explicitly disagrees
        })


def test_build_time_grid_both_agree_is_ok():
    """capture_every and capture_every_min present but consistent: no error."""
    tg = build_time_grid({
        "n_hours": 8, "dt": 2.88,
        "capture_every_min": 2.4,   # -> 50 steps
        "capture_every": 50,        # agrees
    })
    assert tg.capture_every == 50


# ----------------------------------------------------------------------------
# diagnose_rates
# ----------------------------------------------------------------------------
def test_diagnose_rates_silent_below_threshold():
    tg = TimeGrid(n_hours=8, dt_seconds=2.88)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tg.diagnose_rates({"r_safe": 0.5})  # mu = 0.024
    assert caught == []


def test_diagnose_rates_warns_biased():
    tg = TimeGrid(n_hours=8, dt_seconds=2.88)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tg.diagnose_rates({"r_borderline": 2.5})  # mu = 0.12
    assert len(caught) == 1
    assert "biased" in str(caught[0].message)


def test_diagnose_rates_warns_severe():
    tg = TimeGrid(n_hours=8, dt_seconds=2.88)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tg.diagnose_rates({"r_fast": 15.0})  # mu = 0.72
    assert len(caught) == 1
    assert "severe" in str(caught[0].message)


def test_diagnose_rates_skips_zero_and_none():
    tg = TimeGrid(n_hours=8, dt_seconds=2.88)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tg.diagnose_rates({"r_zero": 0.0, "r_none": None})
    assert caught == []
