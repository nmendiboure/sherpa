"""Time grid and crosslink capture."""

import numpy as np
import pytest

import sherpa.classes.kinetics as kn
import sherpa.utils as ut


def test_time_grid_from_minutes():
    tg = kn.build_time_grid({"n_hours": 2, "dt": 2, "capture_every_min": 2})
    assert tg.capture_every == 60
    assert tg.n_timepoints == 3600
    assert tg.n_timepoints % tg.capture_every == 0


def test_time_grid_snaps_to_capture_stride():
    tg = kn.build_time_grid({"n_hours": 1.01, "dt": 2, "capture_every_min": 2})
    assert tg.n_timepoints % tg.capture_every == 0


def test_time_grid_refuses_inconsistent_capture():
    with pytest.raises(ValueError):
        kn.build_time_grid({"n_hours": 1, "dt": 2, "capture_every_min": 2, "capture_every": 10})


def test_time_grid_needs_duration_and_step():
    with pytest.raises(KeyError):
        kn.build_time_grid({"n_hours": 1})


def test_crosslink_capture():
    bp = np.array([0.0, 500.0, 1e9])
    np.testing.assert_allclose(ut.crosslink_capture(bp, 500), [0.0, 1 - np.exp(-1), 1.0])
    # xc <= 1 is the reference channel: raw bp
    np.testing.assert_array_equal(ut.crosslink_capture(bp, 1), bp)


def test_apply_crosslinks_matches_dense_mean():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 2000, size=(20, 7)) * (rng.random((20, 7)) < 0.2)
    out = ut.apply_crosslinks(arr, [1, 250, 1000], n_cells=20)
    for i, xc in enumerate([1, 250, 1000]):
        np.testing.assert_allclose(out[i], ut.crosslink_capture(arr, xc).mean(axis=0), rtol=1e-6)
