"""`sherpa compare`: the accepted sets it follows."""

from types import SimpleNamespace

import pytest

from sherpa.analysis.compare.report import _accepted_set


def follow(asked, accepted, channels):
    views = [SimpleNamespace(accepted=dict.fromkeys(accepted))] * 2
    return _accepted_set(SimpleNamespace(posterior_set=asked), views, channels)


@pytest.mark.parametrize("accepted, channels, followed", [
    (["dlc"], ["dlc"], "dlc"),
    (["dlc", "dle", "dlc+dle"], ["dlc", "dle"], "dlc+dle"),
    (["dlc", "dle", "dlc+dle", "4c2h", "all"], ["dlc", "dle", "4c2h"], "all"),
])
def test_all_is_the_set_that_fits_every_curve(accepted, channels, followed):
    assert follow("all", accepted, channels) == followed


def test_a_set_that_a_calibration_lacks_is_refused():
    with pytest.raises(ValueError, match="They share dlc, dle"):
        follow("4c2h", ["dlc", "dle"], ["dlc", "dle"])
