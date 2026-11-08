"""
A sweep: the plan, the folder it leaves, carrying on after a stop. On the real caches when they are
here, a point of a sweep is the same number as a run alone.
"""

from os.path import exists, join
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest
import yaml

from sherpa.classic import commands as classic
from sherpa.reduced import sweep
from sherpa.reduced.nuclear.master import XC
from sherpa.reduced.outputs import curves as cv
from sherpa.reduced.outputs import sweep as store
from sherpa.reduced.params import design
from sherpa.reduced.params.registry import Registry
from sherpa.reduced.run import main as run_main
from sherpa.reduced.run import read
from test_model import HIC, Q, I, needs_data


@pytest.fixture
def base():
    with open("yaml/Lys2_LY.yaml") as fh:
        return Registry().from_sherpa(yaml.safe_load(fh)["parameters"])


def test_factorial_is_every_combination_in_order(base):
    s = design.plan(dict(base, r_on=[1, 2], l_min=[14.0, 20.0, 26.0]), "factorial", 6)
    assert s.r_on.tolist() == [1, 1, 1, 2, 2, 2] and s.l_min.tolist() == [14, 20, 26] * 2      # the order of the yaml
    assert len(s) == 6 and s.uid.is_unique
    assert s.l_min.dtype.kind == "i" and s.r_on.dtype.kind == "f"       # the types of the registry
    assert (s.drop(columns=["uid", "r_on", "l_min"]).nunique() == 1).all()


def test_sequential_is_one_point_per_position(base):
    s = design.plan(dict(base, r_on=[1, 2], l_min=[14, 20]), "sequential", 1)
    assert list(zip(s.r_on, s.l_min)) == [(1.0, 14), (2.0, 20)]
    with pytest.raises(SystemExit, match="different lengths"):
        design.plan(dict(base, r_on=[1, 2], l_min=[14, 20, 26]), "sequential", 10)


def test_budget_is_held(base):
    with pytest.raises(SystemExit, match="over the budget"):
        design.plan(dict(base, r_on=[1, 2], l_min=[14, 20]), "factorial", 3)
    with pytest.raises(SystemExit, match="under the budget"):
        design.plan(dict(base, r_on=[1, 2], l_min=[14, 20]), "qmc", 5)
    with pytest.raises(SystemExit, match="nothing to sweep"):
        design.plan(base, "factorial", 5)


def test_qmc_is_the_stream_of_the_classic(base):
    lists = {"r_on": [0.1, 0.2, 0.4, 0.8], "r_off1": [0.1, 0.3, 1.0], "r_stop": [0.01, 0.1, 0.2, 0.3, 0.4]}
    got = design.plan(dict(base, **lists), "qmc", 40)
    fixed = {"seed_zero": base["seed_zero"]}
    drawn, _ = classic._qmc_grid_sampling({"parameters": fixed}, lists, fixed, list(lists), set(), set(), [], 40)
    want = pd.DataFrame([d["parameters"] for d in drawn])[list(lists)]
    pd.testing.assert_frame_equal(got[list(lists)], want)


def test_a_bigger_qmc_budget_keeps_the_first_points(base):
    p = dict(base, r_on=list(np.geomspace(0.1, 3, 20)), r_stop=list(np.geomspace(0.01, 0.1, 20)))
    assert design.plan(p, "qmc", 100).uid.tolist() == design.plan(p, "qmc", 150).uid.tolist()[:100]


def test_only_what_changes_the_curves_varies(base):
    for k, why in (("koff1_adj", "cannot vary"), ("mm_gap_rad51", "walls cache"), ("hic_epsilon", "qmap cache"),
                   ("n_hours", "cannot vary"), ("r_resec", "cannot vary"), ("xc", "cannot vary")):
        with pytest.raises(SystemExit, match=why):
            design.plan(dict(base, **{k: [1, 2]}), "factorial", 10)


def test_uid_follows_the_model_not_the_run(base):
    p = dict(base, r_on=[1, 2])
    assert design.plan(p, "factorial", 2).uid.tolist() == design.plan(dict(p, n_cells=9), "factorial", 2).uid.tolist()
    assert design.plan(p, "factorial", 2).uid.tolist() != design.plan(dict(p, r_dext=0.3), "factorial", 2).uid.tolist()


def test_read_lists_and_sets():
    p, _, _ = read("yaml/F/Lys2_LY__r_on__r_off1.yaml", ["r_off1=0.7", "r_stop=0.1,0.2"], lists=True)
    assert p["r_off1"] == 0.7 and p["r_stop"] == [0.1, 0.2] and isinstance(p["r_on"], list)
    with pytest.raises(SystemExit, match="sherpa sweep"):
        read("yaml/F/Lys2_LY__r_on__r_off1.yaml")
    assert read("yaml/F/Lys2_LY__r_on__r_off1.yaml", ["r_on=1", "r_off1=2"])[0]["r_off1"] == 2.0


def test_a_yaml_key_the_registry_does_not_know_is_refused():
    with pytest.raises(SystemExit, match="would be ignored"):
        read("yaml/F/Lys2_LY__mm_gap__dloop_min_size.yaml", lists=True)


def test_read_point_gives_the_same_numbers(base, tmp_path):
    s = design.plan(dict(base, r_on=[0.1 + 0.2, 1 / 3], l_min=[14, 20]), "factorial", 4)
    s.to_csv(tmp_path / "parameters_space.tsv", sep="\t", index=False)
    for row in s.to_dict("records"):
        uid = row.pop("uid")
        got = design.read_point(f"{tmp_path}/{uid}")
        assert got == row and isinstance(got["l_min"], int) and got["shed_frags"] is True
    with pytest.raises(SystemExit, match="no point"):
        design.read_point(f"{tmp_path}/abc")


class Fake:
    # the shape of Model for what a sweep needs: fails on one value of r_on
    names = ["r_on"]

    def __init__(self, bad=None):
        self.bad, self.n = bad, 0

    def solve(self, p):
        self.n += 1
        if p["r_on"] == self.bad:
            raise ValueError("no")
        x = np.linspace(0, p["r_on"], 241)
        return NS(dle=x[None] / x[-1] * 0.5, dlc=x[None] * p["r_off1"], capture=np.ones((1, len(XC), 241)) * p["r_on"],
                  n_ext=x, occupancy=np.ones((16, 241)), group=np.arange(10), dt=2.0)


@pytest.fixture
def plan(base):
    return design.plan(dict(base, r_on=[1.0, 2.0, 3.0, 4.0], r_off1=[0.5, 1.0]), "factorial", 8)


def finish(out, space, failed):
    return store.save(out, space, ["r_on", "r_off1"], ["LYS2"], failed, "factorial")


def test_folder_of_a_sweep(plan, tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "MODEL", Fake())
    out = str(tmp_path / "s")
    assert sweep.solve_all(plan, out, 1) == []
    res = finish(out, plan, [])
    z = np.load(join(out, "curves.npz"))
    assert res.uid.tolist() == plan.uid.tolist() == z["uid"].tolist() and not exists(join(out, "parts"))
    assert z["dle"].shape == (8, 1, 241) and z["capture"].shape == (8, 1, len(XC), 241)
    assert z["occupancy"].shape == (8, 16, 241) and z["n_ext"].shape == (8, 241)
    assert exists(join(out, "sweep_r_on__r_off1.png"))
    first = plan.iloc[0].to_dict()
    cur = Fake().solve(first)
    one = cv.summary(NS(**vars(cur)), ["LYS2"])
    for k, v in one.items():
        assert res[k].iloc[0] == pytest.approx(v, rel=1e-6)
    assert res.LYS2_DLE_t50_h.iloc[0] == pytest.approx(4.0, abs=2 / 60)
    assert res.LYS2_DLC_max.iloc[0] == pytest.approx(cur.dlc.max())


def test_folder_of_two_workers_is_the_same(plan, tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "MODEL", Fake())
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    sweep.solve_all(plan, a, 1)
    sweep.solve_all(plan, b, 2)
    x, y = finish(a, plan, []), finish(b, plan, [])
    pd.testing.assert_frame_equal(x, y)


def test_a_point_that_fails_is_told_and_tried_again(plan, tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "MODEL", Fake(bad=3.0))
    out = str(tmp_path / "s")
    failed = sweep.solve_all(plan, out, 1)
    assert len(failed) == 2 and "no" in failed[0][1]
    assert len(finish(out, plan, failed)) == 6
    assert len(pd.read_csv(join(out, "failed.tsv"), sep="\t")) == 2

    fixed = Fake()
    monkeypatch.setattr(sweep, "MODEL", fixed)
    todo = plan[~plan.uid.isin(store.finished(out))]
    assert sweep.solve_all(todo, out, 1) == [] and fixed.n == 2
    res = finish(out, plan, [])
    assert res.uid.tolist() == plan.uid.tolist() and not exists(join(out, "failed.tsv"))


def test_stopped_in_the_middle_nothing_is_lost(plan, tmp_path, monkeypatch):
    # parts of a stopped sweep, no curves.npz yet
    monkeypatch.setattr(sweep, "CHUNK", 3)
    monkeypatch.setattr(sweep, "MODEL", Fake())
    out = str(tmp_path / "s")
    sweep.solve_all(plan.iloc[:6], out, 1)
    assert len(store.finished(out)) == 6 and not exists(join(out, "curves.npz"))
    sweep.solve_all(plan[~plan.uid.isin(store.finished(out))], out, 1)
    assert finish(out, plan, []).uid.tolist() == plan.uid.tolist()


def test_points_of_a_table_stay_together(plan, monkeypatch):
    monkeypatch.setattr(sweep, "CHUNK", 2)
    monkeypatch.setattr(sweep, "MODEL", Fake())
    for rows in sweep.by_table(plan):
        assert len({r["r_on"] for r in rows}) == 1


def test_a_folder_refuses_another_sweep(plan, tmp_path):
    out = str(tmp_path / "s")
    sheet = {"caches": {"walls": "a"}, "code": "c"}
    sweep.prepare(out, plan, sheet)
    sweep.prepare(out, plan, sheet)
    with pytest.raises(SystemExit, match="other code"):
        sweep.prepare(out, plan, dict(sheet, code="d"))
    with pytest.raises(SystemExit, match="other caches"):
        sweep.prepare(out, plan, dict(sheet, caches={"walls": "b"}))
    with pytest.raises(SystemExit, match="not in this plan"):
        sweep.prepare(out, plan.iloc[:3], sheet)
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "f").write_text("x")
    with pytest.raises(SystemExit, match="holds no sweep"):
        sweep.prepare(str(tmp_path / "other"), plan, sheet)


def test_one_sweep_at_a_time_in_a_folder(tmp_path):
    lock = sweep.hold(str(tmp_path))
    with pytest.raises(SystemExit, match="running there"):
        sweep.hold(str(tmp_path))
    lock.close()
    sweep.hold(str(tmp_path)).close()


@needs_data
def test_a_point_of_a_sweep_is_the_run_alone(tmp_path):
    caches = ["-W", f"{I}/walls/LY__S288c-Lys2_k8__mm4", "-Q", Q, "-H", f"{I}/hicmap/{HIC}"]
    out = str(tmp_path / "s")
    sweep.main(["-y", "yaml/Lys2_LY.yaml", *caches, "-o", out, "-m", "factorial", "-j", "2", "--set", "r_stop=0.01,0.1"])
    res = pd.read_csv(join(out, "results.tsv"), sep="\t", dtype={"uid": str})
    assert res.LYS2_DLE_end[res.r_stop == 0.01].iloc[0] == pytest.approx(0.787529, rel=1e-5)
    uid = res.uid[res.r_stop == 0.1].iloc[0]
    alone = str(tmp_path / "alone")
    run_main(["-y", "yaml/Lys2_LY.yaml", *caches, "-o", alone, "--equations", "--no-plots", "--point", f"{out}/{uid}"])
    with open(join(alone, "alone.yaml")) as fh:
        said = yaml.safe_load(fh)
    assert said["parameters"]["r_stop"] == 0.1
    assert said["summary"]["LYS2_DLE_end"] == pytest.approx(res.LYS2_DLE_end[res.r_stop == 0.1].iloc[0], rel=1e-6)
    assert said["summary"]["LYS2_DLC_mean"] == pytest.approx(res.LYS2_DLC_mean[res.r_stop == 0.1].iloc[0], rel=1e-6)
