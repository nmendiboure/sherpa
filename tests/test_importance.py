"""`sherpa importance`: the metrics, the forests, the effect of doubling a parameter."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sherpa.analysis.io.loader import SimulationData
from sherpa.analysis.pipeline import metrics as M
from sherpa.analysis.pipeline.config import RFConfig
from sherpa.analysis.pipeline.doubling import doubling_table
from sherpa.analysis.pipeline.sensitivity import importance_table, perm_importance


# --- The metrics -------------------------------------------------------------------------------

def simulation(n_cells=100, n_with=50, n_off=60) -> SimulationData:
    """8 h, one record per hour, one donor D. Every other cell never meets it; `n_with` cells have one
    D-loop of 100 or 400 nt on D after 1 h, half of them extended 30 min later; `n_off` D-loops are
    elsewhere."""
    met = np.arange(n_cells) < n_with
    extended = np.arange(n_cells) < n_with // 2
    stats = pd.DataFrame({
        "nt_in_contact": np.full(n_cells, 200.0), "nt_in_contact_inter": np.full(n_cells, 50.0),
        "n_ontarget_dloops": met.astype(int),
        "D_t_1st_association": np.where(met, 3600.0, np.inf),
        "D_t_1st_dext": np.where(extended, 5400.0, np.inf)}).T
    ontarget = pd.DataFrame({"donor": "D", "size": np.where(np.arange(n_with) % 2, 100, 400), "period": 1800,
                             "t_dext": np.where(np.arange(n_with) < n_with // 2, 5400, np.nan)})
    offtarget = pd.DataFrame({"donor": "H", "size": 15, "period": 2, "t_dext": np.nan}, index=range(n_off))
    paired = np.zeros((n_cells, 9))
    paired[met, 2] = 500
    return SimulationData(uid="0", stats=stats, dloops=pd.concat([ontarget, offtarget]), dlc_raw={"D": paired},
                          mi={"cells_ever_mi": np.array(10)}, frac_bp={"frac_bp_associated": np.full(9, 12.5)})


def metrics(sim, n_hours=8) -> dict:
    return M.reduce_metrics(sim, {"n_hours": n_hours, "dump_every": 3600, "k_on": 1.0},
                            {"changing": ["k_on"], "donors": ["D"]})


def test_each_metric():
    row = metrics(simulation())
    expected = {
        "filament_occupancy": 12.5, "interchrom_contacts": 25,
        "encounter_time": 4.5,                      # half after 1 h, half never: 8 h
        "dloop_formation": 100,                     # of the cells that met the donor
        "ontarget_dloops": 100 * 50 / 110, "multi_invasion": 10,
        "dloop_size": 250, "dloop_size_spread": 4, "dloop_lifetime": 30, "dloop_extension": 50,
        "dlc_2h": 50 * (1 - np.exp(-1)), "dlc_6h": 0, "dle_8h": 25,
        "offtarget_extension": 0, "k_on": 1}
    assert {name: row[name] for name in expected} == pytest.approx(expected, abs=1e-5)
    assert {m.name for m in M.METRICS} <= set(row)


def test_a_metric_that_would_be_chance_is_empty():
    few = metrics(simulation(n_with=M.MIN_EVENTS - 1))
    empty = {"dloop_formation", "dloop_size", "dloop_size_spread", "dloop_lifetime", "dloop_extension"}
    assert {name for name, value in few.items() if np.isnan(value)} == empty
    short = metrics(simulation(), n_hours=4)
    assert np.isnan(short["dle_8h"]) and np.isfinite(short["dlc_4h"])


def test_a_dlc_of_zero_is_read_as_half_a_cell():
    table = pd.DataFrame({"n_cells": [200, 200], "dlc_6h": [0.0, 10.0], "dloop_extension": [0.0, 50.0]})
    read = M.on_analysis_scale(table, [m for m in M.METRICS if m.name in table])
    assert read["dlc_6h"].tolist() == pytest.approx([np.log10(0.25), 1])
    assert read["dloop_extension"].tolist() == [0, 50]


# --- What the parameters do --------------------------------------------------------------------

CFG = SimpleNamespace(rf=RFConfig(n_estimators=20), n_workers=1, trust_cv_r2=0.5)


@pytest.fixture(scope="module")
def scan() -> pd.DataFrame:
    """Two metrics that follow a known law: a share, and a size, in log10."""
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"k_on": 10 ** rng.uniform(-1, 1, n), "mm_gap_rad51": rng.integers(0, 10, n),
                       "frags_on_move": rng.integers(0, 2, n), "k_stop": 10 ** rng.uniform(-1, 1, n)})
    df["dloop_formation"] = (50 + 5 * np.log2(df["k_on"]) - 2 * df["mm_gap_rad51"]
                             + 10 * df["frags_on_move"] + rng.normal(0, 1, n))
    df["dloop_size"] = 2 + np.log10(1.5) * np.log2(df["k_on"]) + rng.normal(0, 0.01, n)
    return df


def test_doubling(scan):
    """×2, +1 for a parameter that can be 0, a level against the other for a category."""
    known = [m for m in M.METRICS if m.name in scan]
    table = doubling_table(scan, ["k_on", "mm_gap_rad51", "frags_on_move", "k_stop"], known)
    effect = table.set_index(["metric", "param"])
    assert effect["change"]["dloop_formation"].tolist() == ["×2", "+1", "drop → keep", "×2"]
    assert effect["effect"]["dloop_formation"].tolist() == pytest.approx([5, -2, 10, 0], abs=0.4)
    assert effect["effect"]["dloop_size", "k_on"] == pytest.approx(1.5, abs=0.01)
    inside = effect.loc[("dloop_formation", "k_stop")]
    assert inside["low"] < 0 < inside["high"]


def test_importance_is_the_one_of_sklearn(scan):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    X, y = scan[["k_on", "mm_gap_rad51", "k_stop"]].to_numpy(float), scan["dloop_formation"].to_numpy()
    rf = CFG.rf
    forest = RandomForestRegressor(rf.n_estimators, min_samples_leaf=rf.min_samples_leaf,
                                   max_features=rf.max_features, random_state=3).fit(X, y)
    reference = permutation_importance(forest, X, y, n_repeats=5, random_state=3).importances_mean.clip(0)
    np.testing.assert_allclose(perm_importance(X, y, CFG, seed=3), reference / reference.sum())


def test_importance_does_not_depend_on_the_workers(scan):
    tables = [importance_table(scan, ["k_on", "k_stop"], ["dloop_formation", "dloop_size"],
                               SimpleNamespace(**{**vars(CFG), "n_workers": w})) for w in (1, 2)]
    pd.testing.assert_frame_equal(*tables)
    assert tables[0]["metric"].unique().tolist() == ["dloop_formation", "dloop_size"]
    assert tables[0].set_index(["metric", "param"])["rf_importance"]["dloop_size", "k_on"] > 0.9
