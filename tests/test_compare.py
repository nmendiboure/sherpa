"""`sherpa compare`: the accepted sets it follows."""

import pytest

from sherpa.analysis.compare.report import followed_set


@pytest.mark.parametrize("observables, followed", [
    (["dlc"], "dlc"),
    (["dlc", "dle"], "dlc+dle"),
    (["dlc", "dle", "4c2h"], "all"),
])
def test_all_is_the_set_that_fits_every_curve(observables, followed):
    assert followed_set("all", observables) == followed


def test_a_set_that_a_calibration_lacks_is_refused():
    with pytest.raises(ValueError, match="They share dlc, dle, dlc.dle"):
        followed_set("4c2h", ["dlc", "dle"])
