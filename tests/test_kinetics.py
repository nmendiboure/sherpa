"""Clock of a simulation and crosslink capture."""

import numpy as np
import pytest

import sherpa.model.kinetics as kn


def grid(n_hours=2, dt=2, dump_every=120):
    return kn.build_time_grid({"n_hours": n_hours, "dt": dt, "dump_every": dump_every})


def test_time_grid():
    g = grid()
    assert (g.n_steps, g.steps_per_dump, g.n_dumps) == (3600, 60, 61)
    assert grid(dt=0.5, dump_every=1.5).steps_per_dump == 3


@pytest.mark.parametrize("wrong", [{"dump_every": 45}, {"n_hours": 1.01}, {"dt": 7}, {"dt": 0}])
def test_time_grid_rounds_nothing(wrong):
    with pytest.raises(ValueError):
        grid(**wrong)


def test_an_event_is_at_the_end_of_its_step():
    g = grid()
    assert g.seconds(0) == 2 and g.seconds(g.n_steps - 1) == 7200
    np.testing.assert_array_equal(g.seconds(np.array([-1, 59, 60])), [-1, 120, 122])
    assert grid(dt=0.5, dump_every=1).seconds(0) == 0.5


def test_a_curve_at_the_dumps():
    """What happened in the step that ends at a dump is in this dump."""
    curve = np.arange(3600) >= 59                 # an event of the step 59, at 120 s
    np.testing.assert_array_equal(grid().at_dumps(curve)[:3], [False, True, True])
    assert grid().at_dumps(curve).shape == (61,)
    assert grid().at_dumps(np.stack([curve, curve])).shape == (2, 61)


def test_fast_rates_warn():
    with pytest.warns(RuntimeWarning, match="k_on=2.*biased"):
        grid(dt=6).warn_fast_rates({"k_on": 2.0, "k_off1": 0.5})


def test_crosslink_capture():
    bp = np.array([0.0, 500.0, 1e9])
    np.testing.assert_allclose(kn.crosslink_capture(bp, 500), [0.0, 1 - np.exp(-1), 1.0])
    # xc <= 1 is the reference channel: raw bp
    np.testing.assert_array_equal(kn.crosslink_capture(bp, 1), bp)


def test_apply_crosslinks_matches_dense_mean():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 2000, size=(20, 7)) * (rng.random((20, 7)) < 0.2)
    out = kn.apply_crosslinks(arr, [1, 250, 1000], n_cells=20)
    for i, xc in enumerate([1, 250, 1000]):
        np.testing.assert_allclose(out[i], kn.crosslink_capture(arr, xc).mean(axis=0), rtol=1e-6)
