"""
The master equation: its pieces, and against the cells on a toy construction, with and without a
second D-loop.
"""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from sherpa.reduced.molecular.table import TAU, Pool
from sherpa.reduced.nuclear import cells, master

P = {"l_min": 14, "rdh54_per_kb": 3.0, "r_off2": 0.01, "l_half": 25.0, "koff2_ref_nt": 250, "reject_stringency_S": 1.3,
     "r_dext": 0.2, "n_dext": 2, "r_stop": 0.01, "r_jump1_max": 0.3, "r_jump2": 0.05, "tau_open": 60.0,
     "onset_mean": 22.0, "onset_k": 1, "dt": 2.0, "n_hours": 3.0}


def toy(n_bins=40):
    site = np.array([100, 300, 500, 700])
    n = len(site)
    q = np.geomspace(1e-4, 0.3, n_bins)[:, None]
    return NS(site=site, w3=np.full(n, 150), w5=np.full(n, 80), n_mm=lambda rows, lo, hi: np.zeros(len(rows), dtype=np.int64),
              donor=np.zeros(n, dtype=np.int16), bin=np.ones(n, dtype=np.int64), n_nt=1000, donors=["D"], dsb=0,
              valid=np.arange(n_bins), q=q)


def table(C, next_rate):
    q = C.q[:, 0]
    return NS(hazard=np.tile(q[:, None] * 5.0, (1, len(TAU) - 1)), birth=q * next_rate, off_rate=None, off=None, share=None,
              m=np.array([60, 200]), pm=np.array([0.5, 0.5]), donors=[Pool(np.arange(4), np.full(4, 0.25))])


def test_phases_take_as_long_as_the_intervals():
    for dt in (0.1, 0.05):
        of, leave = master.phases(dt)
        assert leave[-1] == 0
        for j in range(len(TAU) - 2):
            assert (1 / leave[of == j]).sum() * dt == pytest.approx(TAU[j + 1] - TAU[j], rel=0.5 if j < 3 else 1e-9)


def test_onset_law_sums_to_the_cells_started():
    law = master.onset_law(dict(P, onset_k=3), 3000, 0.1)
    assert law.sum() == pytest.approx(1.0, abs=1e-6)
    assert (law * np.arange(3000) * 0.1).sum() == pytest.approx(P["onset_mean"], rel=0.01)


def test_groups_cover_the_bins_and_the_dsb_is_alone():
    C = toy()
    g, landing = master.group_bins(C)
    assert (g >= 0).all() and (g == g[C.dsb]).sum() == 1
    assert landing.sum() == pytest.approx(1.0)


def test_same_theta_same_numbers():
    C = toy()
    T = table(C, 0.5)
    a, b = master.solve(P, C, T), master.solve(P, C, T)
    assert np.array_equal(a.dle, b.dle) and np.array_equal(a.dlc, b.dlc)


def test_capture_tends_to_the_bp_over_long_crosslink_spacing():
    c = master.solve(P, toy(), table(toy(), 0.5))
    assert c.capture.shape[1] == len(master.XC)
    assert (np.diff(c.capture[0, :, 60:], axis=0) <= 1e-12).all()      # sparser crosslinks, less capture
    assert (c.capture[0, 0, 30:] <= c.dlc[0, 30:] / master.XC[0] * 1.01).all()


@pytest.mark.parametrize("next_rate", [0.0, 8.0])
def test_against_the_cells(next_rate):
    C = toy()
    T = table(C, next_rate)
    s = cells.run(P, C, T, 30000, seed=4)
    e = master.solve(P, C, T)
    k = min(e.dle.shape[1], s.dlc.shape[2]) - 1
    t = np.arange(k) * e.dt
    d = (s.t_ext[0][:, None] <= t).mean(0)
    assert np.abs(d - e.dle[0, :k]).max() < 0.012
    assert e.n_ext[k - 1] == pytest.approx(s.n_ext.mean(), abs=0.02)
    assert e.dlc[0, :k].mean() == pytest.approx(s.dlc[0][:, :k].mean(), rel=0.05)


def test_no_more_cells_than_cells():
    # everything extends fast and D-loops pile up: an extension in the cloud empties one cell, once
    C = toy()
    fast = dict(P, n_dext=1, r_dext=3.0, r_off2=1e-4, n_hours=6.0, r_stop=0.05)
    T = table(C, 30.0)
    T.hazard = T.hazard * 40
    c = master.solve(fast, C, T)
    assert c.dle.max() <= 1 + 1e-12
    assert (np.diff(c.dle[0]) >= -1e-12).all()


def test_no_koff2():
    c = master.solve(dict(P, r_off2=0.0), toy(), table(toy(), 0.5))
    assert np.isfinite(c.dle).all() and np.isfinite(c.dlc).all()


def test_curves_on_disk(tmp_path):
    from sherpa.reduced.outputs import curves
    C = toy()
    C.walls, C.qmap, C.hicmap = NS(id="w"), NS(id="q"), NS(id="h")
    cur = master.solve(P, C, table(C, 0.5))
    curves.save(cur, C, P, tmp_path / "run", "LY")
    t = curves.table(cur, C.donors)
    assert t.hour.iloc[-1] == pytest.approx(P["n_hours"])
    assert {"D_DLE", "D_DLC", "D_capture_x250", "n_ext"} <= set(t.columns)
    assert (tmp_path / "run" / "curves.tsv").exists() and (tmp_path / "run" / "LY_curves.png").exists()
    assert curves.summary(cur, C.donors)["D_DLE_end"] == pytest.approx(cur.dle[0, -1])
