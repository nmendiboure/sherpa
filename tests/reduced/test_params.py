"""
registry.tsv must know every parameter of the SHERPA yaml in use, put each in one layer, and
the theta coordinates (natural, work, unit cube) must go back and forth without loss.
"""

import glob

import numpy as np
import pytest
import yaml

from sherpa.reduced.params.registry import Registry
from sherpa.reduced.params.theta import ThetaM, ThetaN, ThetaObs, split

YAMLS = ["yaml/Lys2_LY.yaml", *sorted(glob.glob("yaml/X/*.yaml")), *sorted(glob.glob("yaml/variants/*.yaml"))]


def _params(path):
    with open(path) as fh:
        return yaml.safe_load(fh)["parameters"]


def test_free_ones_have_their_ref_inside_the_prior():
    df = Registry().free.df
    ref = df.ref.astype(float)
    assert ((df.lo <= ref) & (ref <= df.hi)).all(), df[(ref < df.lo) | (ref > df.hi)].index.tolist()
    assert (df.lo[df.scale == "log"] > 0).all()


@pytest.mark.parametrize("path", YAMLS)
def test_every_sherpa_key_is_known(path):
    assert Registry().unknown(_params(path)) == []


def test_ref_is_lys2_ly():
    reg = Registry()
    p = _params("yaml/Lys2_LY.yaml")
    for name, v in reg.from_sherpa(p).items():
        key = reg[name].sherpa
        if key in p:
            assert v == p[key], name


def test_layers_do_not_overlap():
    m, n, o = ThetaM(), ThetaN(), ThetaObs()
    assert set(m.names) == {"r_on", "r_off1", "r_dloop", "r_elong", "l_min", "rdh54_per_kb"}
    assert not (set(m.names) & set(n.names)) and not (set(n.names) & set(o.names))
    assert "r_off2" in n.names and "onset_k" in n.names and o.names == ["xc"]


@pytest.mark.parametrize("cls", [ThetaM, ThetaN, ThetaObs])
def test_unit_cube_round_trip(cls):
    t = cls()
    x = t.from_unit(np.random.default_rng(0).random((50_000, len(t))))
    assert t.inside(x).all()
    assert np.allclose(t.from_unit(t.to_unit(x)), x)
    assert np.allclose(t.to_unit(t.ref), t.to_unit(t.from_unit(t.to_unit(t.ref))))


def test_integers_share_the_cube_evenly():
    t = ThetaM()
    j = t.names.index("l_min")
    x = t.from_unit(np.random.default_rng(1).random((100_000, len(t))))[:, j]
    values, counts = np.unique(x, return_counts=True)
    assert np.array_equal(values, np.arange(12, 37))
    assert counts.min() > 0.9 * counts.mean()


def test_full_gives_the_visit_overrides():
    t = ThetaM()
    full = t.full(t.ref)
    assert full["l_min"] == 20 and isinstance(full["l_min"], int)
    assert full["rdh54_blocks_elongation"] is True and full["koff1_adj"] == 0.7


def test_sherpa_yaml_round_trip(tmp_path):
    reg = Registry()
    values = dict(reg.ref, r_on=0.5, l_min=25, onset_mean=40.0)
    path = tmp_path / "theta.yaml"
    reg.write_sherpa(values, "yaml/Lys2_LY.yaml", str(path))
    with open(path) as fh:
        conf = yaml.safe_load(fh)
    assert conf["filament"]["name"] == "LY" and conf["parameters"]["t_cut_tau"] == 40.0
    back = reg.from_sherpa(conf["parameters"])
    assert back["r_on"] == 0.5 and back["l_min"] == 25 and back["onset_mean"] == 40.0
    assert all(np.allclose(a, b) for a, b in zip(split(back), split(values)))


def test_classic_cut_is_one_stage():
    reg = Registry()
    with pytest.raises(ValueError, match="onset_k"):
        reg.to_sherpa(dict(reg.ref, onset_k=3), "yaml/Lys2_LY.yaml")
