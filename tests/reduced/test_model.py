"""
The model on the real caches, when they are here: numbers of the version checked against the classic
(docs/etat_des_lieux_reduit.md). A change here is a change of the model: make it on purpose.
"""

import warnings
from os.path import exists

import numpy as np
import pytest
import yaml

from sherpa.reduced.construct import Construct
from sherpa.reduced.model import Model
from sherpa.reduced.params.registry import Registry


def np_row(x):
    return np.array([x], dtype=np.int64)


def np_max_row(w):
    # a detail row with at least 3 mismatches
    return np.flatnonzero(np.diff(np.asarray(w.mm_ptr)) >= 3)[0]


I = "/home/nicolas/Documents/projects-data/sherpa/inputs"
HIC = "AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb__5kb_raw"
Q = f"{I}/qmap/Lys2_LY__{HIC}__eps0.01"
needs_data = pytest.mark.skipif(not exists(Q), reason="real inputs not found")


@pytest.fixture(scope="module")
def model():
    return Model(Construct(f"{I}/walls/LY__S288c-Lys2_k8__mm4", Q, f"{I}/hicmap/{HIC}"))


@pytest.fixture(scope="module")
def params():
    with open("yaml/Lys2_LY.yaml") as fh:
        return Registry().from_sherpa(yaml.safe_load(fh)["parameters"])


@needs_data
def test_reference_numbers(model, params):
    res = model.run(params, 3000, seed=7)
    assert res.dlc.mean() == pytest.approx(3.135437, rel=1e-5)
    assert (res.t_ext[0] < 1e9).mean() == pytest.approx(0.793667, rel=1e-5)
    assert res.n_ext.mean() == pytest.approx(1.031667, rel=1e-5)


@needs_data
def test_reference_numbers_of_the_master_equation(model, params):
    cur = model.solve(params)
    assert cur.dle[0, -1] == pytest.approx(0.787529, rel=1e-5)
    assert cur.dlc[0].mean() == pytest.approx(3.210892, rel=1e-5)
    assert cur.n_ext[-1] == pytest.approx(1.018227, rel=1e-5)


@needs_data
def test_the_koff1_cap_follows_the_yaml(model, params):
    assert model.table(dict(params, koff1_clip_nt=21)) is not model.table(params)
    a, b = model.solve(params), model.solve(dict(params, koff1_clip_nt=21))
    assert b.dle[0, -1] != a.dle[0, -1]


@needs_data
def test_a_value_the_model_holds_is_refused(model, params):
    with pytest.raises(ValueError, match="koff1_adj"):
        model.solve(dict(params, koff1_adj=0.8))
    with pytest.raises(ValueError, match="set by its cache"):
        model.solve(dict(params, mm_gap_rad51=2))


@needs_data
def test_yaml_of_another_construction_is_refused(model):
    model.C.check("yaml/Lys2_LY.yaml")
    with pytest.raises(ValueError, match="DSB or donors"):
        model.C.check("yaml/variants/Can1_LY.yaml")
    with pytest.raises(ValueError, match="filament"):
        model.C.check("yaml/variants/Lys2_L500.yaml")


@needs_data
def test_l_min_under_the_walls_is_refused(model, params):
    with pytest.raises(ValueError, match="walls"):
        model.solve(dict(params, l_min=8))


@needs_data
def test_outside_the_prior_is_said_once(model, params):
    with pytest.warns(UserWarning, match="r_on = 40.0 is outside"):
        model.check(dict(params, r_on=40.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.check(dict(params, r_on=40.0))


@needs_data
def test_mismatches_of_a_pair_are_the_walls(model):
    C = model.C
    w = C.walls
    r = int(np_max_row(w))
    pos = w.mm_pos[w.mm_ptr[r]:w.mm_ptr[r + 1]]
    lo, hi = int(pos[0]), int(pos[-1])
    rows = np_row(r)
    assert C.n_mm(rows, np_row(lo), np_row(hi))[0] == len(pos)
    assert C.n_mm(rows, np_row(lo + 1), np_row(hi - 1))[0] == len(pos) - 2


@needs_data
def test_table_is_kept(model, params):
    assert model.table(params) is model.table(dict(params, r_dext=0.5))     # theta_N does not touch it
    assert model.table(params) is not model.table(dict(params, r_on=2.0))


@needs_data
def test_qmap_of_another_filament_is_refused():
    with pytest.raises(ValueError):
        Construct(f"{I}/walls/L__S288c-Lys2_k8__mm4", Q, f"{I}/hicmap/{HIC}")
