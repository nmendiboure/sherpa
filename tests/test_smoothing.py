"""The smoothing shared by the figures and the analyses."""

import numpy as np
import pytest

from sherpa.smoothing import points_each_side, smooth


def test_width_is_given_on_each_side():
    assert points_each_side(0, 120, "x") == 0
    assert points_each_side(240, 120, "x") == 2
    for wrong in (100, -120):
        with pytest.raises(ValueError, match="x"):
            points_each_side(wrong, 120, "x")


def test_smooth():
    peak = np.array([0.0, 0, 0, 3, 0, 0, 0])
    np.testing.assert_array_equal(smooth(peak, 0), peak)
    np.testing.assert_allclose(smooth(peak, 1), [0, 0, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(smooth(peak, 1, np.nanmedian), np.zeros(7))


def test_the_window_is_cut_at_the_ends_and_skips_missing_values():
    np.testing.assert_allclose(smooth(np.ones(5), 3), np.ones(5))
    np.testing.assert_allclose(smooth([1, np.nan, 3], 1), [1, 2, 3])
    np.testing.assert_array_equal(smooth([np.nan, np.nan, np.nan, 1], 1), [np.nan, np.nan, 1, 1])
