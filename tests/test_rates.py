"""koff2, the reversal of a nascent D-loop: its own yaml rate k_off2, independent of k_dext."""

import pytest

import sherpa.model.kinetics as kn
from conftest import PARAMETERS
from sherpa.model.rates import Rates

KEYS = ("k_off1", "k_dloop", "koff1_adj", "l_commit", "rdh54_per_kb", "k_off2", "k_dext",
        "k_clip", "l_flap", "l_ref", "l_half", "s_mm")


def rates(**changes):
    params = {**PARAMETERS, **changes}
    return Rates(ksize=8, size=300, time_grid=kn.build_time_grid(params),
                 **{k: params[k] for k in KEYS})


def test_k_off2_is_the_rate_at_l_ref_and_halves_every_l_half():
    r = rates(k_off2=0.07)
    assert r.koff2[100] == pytest.approx(0.07)
    assert r.koff2[100 + 25] == pytest.approx(0.035)
    assert r.koff2[100 - 25] == pytest.approx(0.14)


def test_k_dext_does_not_change_koff2():
    assert rates(k_dext=0.02).koff2 == rates(k_dext=0.2).koff2


def test_k_off2_scales_every_length_alike():
    assert rates(k_off2=0.1).koff2 == pytest.approx([x / 2 for x in rates(k_off2=0.2).koff2])


def test_one_of_the_two_rates_may_be_zero():
    assert set(rates(k_off2=0.0).koff2) == {0.0}
    rates(k_dext=0.0)
    with pytest.raises(ValueError, match="never resolve"):
        rates(k_off2=0.0, k_dext=0.0)
    with pytest.raises(ValueError, match=">= 0"):
        rates(k_off2=-0.1)
