"""
Cells: where a D-loop lands against the rules of Filament.dloop_formation, koff2 against the classic
formula, fates, onset, jumps, several donors, and the run itself on a toy construction.
"""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from sherpa.reduced.molecular.rates import K
from sherpa.reduced.nuclear import cells, dloop, search

P = {"l_min": 14, "rdh54_per_kb": 0.0, "r_off2": 0.002, "l_half": 25.0, "koff2_ref_nt": 250, "reject_stringency_S": 1.3,
     "r_dext": 0.2, "n_dext": 1, "r_stop": 0.01, "r_jump1_max": 0.16, "r_jump2": 0.05, "tau_open": 180.0,
     "onset_mean": 22.0, "onset_k": 1, "dt": 2.0, "n_hours": 1.0}


def toy(n_pairs=4, donors=("D",), n_bins=5):
    # one pair per row, far apart, long walls
    return NS(site=np.array([100, 300, 500, 700])[:n_pairs], w3=np.full(n_pairs, 150), w5=np.full(n_pairs, 80),
              n_mm=lambda rows, lo, hi: np.zeros(len(rows), dtype=np.int64), donor=np.zeros(n_pairs, dtype=np.int16),
              bin=np.ones(n_pairs, dtype=np.int64), n_nt=1000, donors=list(donors), dsb=0, valid=np.arange(n_bins))


def table(C, m=60):
    return NS(m=np.array([m]), pm=np.array([1.0]))


def test_koff2_as_the_classic_at_the_reference():
    assert dloop.koff2(250, P) == pytest.approx(P["r_off2"])
    assert dloop.koff2(250 + 3 * 25, P) == pytest.approx(P["r_off2"] / 8)
    assert dloop.koff2(250, P, 2) == pytest.approx(P["r_off2"] * 2.0 ** (3 * 1 / 25) * 1.3 ** 2)


def place_one(C, T, S, rows, seed=0, cell=0, p=P):
    dloop.place(S, C, T, p, np.array([cell] * len(rows)), np.array(rows), np.random.default_rng(seed))


def test_dloop_ends_at_the_walls():
    C, S = toy(), dloop.Slots(1)
    place_one(C, table(C), S, [0])
    assert S.end[0, 0] == 100 + 60 - 1              # fragment length before the 3' wall
    assert S.start[0, 0] == 100 - 80                # 5' wall of the pair, no Rdh54
    assert S.size[0, 0] == 60 + 80
    C.w3[:] = 20
    S = dloop.Slots(1)
    place_one(C, table(C), S, [0])
    assert S.end[0, 0] == 100 + K + 20 - 1


def test_rdh54_cuts_the_5_side_not_under_l_min():
    C, S = toy(), dloop.Slots(4000)
    p = dict(P, rdh54_per_kb=20.0)
    cells_ = np.arange(4000)
    dloop.place(S, C, table(C), p, cells_, np.zeros(4000, dtype=np.int64), np.random.default_rng(0))
    x = S.start[cells_, 0]
    assert (S.size[cells_, 0] >= p["l_min"]).all()
    assert 100 - 80 <= x.min() and x.max() <= 100 + K
    rho, cap = 0.02, 80 + K
    assert (100 + K - x).mean() == pytest.approx((1 - (1 - rho) ** cap) / rho - 1, rel=0.05)    # geometric, cut at the wall


def test_next_dloop_is_refused_on_its_foot_and_stops_at_the_previous():
    C, S = toy(), dloop.Slots(1)
    place_one(C, table(C), S, [1])                  # [220, 359]
    C.site[0] = 300
    place_one(C, table(C), S, [0])                  # inside it: refused
    assert (S.size[0] > 0).sum() == 1
    C.site[0] = 400
    C.w5[:] = 300
    place_one(C, table(C), S, [0])
    assert (S.size[0] > 0).sum() == 2 and S.start[0, 1] == 360      # stops at the D-loop before it


def test_refused_under_l_min_with_mismatches():
    C, S = toy(), dloop.Slots(1)
    C.w5[:] = 0
    C.w3[:] = 8
    C.n_mm = lambda rows, lo, hi: np.full(len(rows), 10)
    place_one(C, table(C), S, [0])
    assert (S.size[0] > 0).sum() == 0


def test_mismatches_are_counted_where_they_are():
    # only the ones inside the D-loop count, and koff2 sees them
    C, S = toy(), dloop.Slots(2)
    at = {0: np.array([120, 400]), 1: np.array([200])}      # row -> positions on the filament
    C.n_mm = lambda rows, lo, hi: np.array([((at[r] >= a) & (at[r] <= b)).sum() for r, a, b in zip(rows, lo, hi)])
    place_one(C, table(C), S, [0], cell=0)
    assert S.k2[0, 0] == pytest.approx(dloop.koff2(S.size[0, 0], P, 1))
    place_one(C, table(C), S, [1], cell=1)                  # site 300, [220, 359]: the one at 200 is outside
    assert S.k2[1, 0] == pytest.approx(dloop.koff2(S.size[1, 0], P, 0))


def test_fates_share_koff2_and_extension():
    n = 40000
    S = dloop.Slots(n)
    S.size[:, 0] = 100
    S.k2[:, 0] = 0.3
    p = dict(P, r_dext=0.1, n_dext=1)
    who, slot, donor = dloop.fates(S, np.arange(n), p, np.random.default_rng(0), 1.0)
    tot = 1 - np.exp(-0.4)
    assert len(who) / n == pytest.approx(tot * 0.25, abs=4 * np.sqrt(tot * 0.25 / n))
    assert (S.size[:, 0] == 0).mean() == pytest.approx(tot * 0.75, abs=4 * np.sqrt(tot * 0.75 / n))


def test_extension_takes_n_dext_steps():
    S = dloop.Slots(2)
    S.size[:, 0] = 100
    p = dict(P, r_dext=1e6, n_dext=3)
    done = [len(dloop.fates(S, np.arange(2), p, np.random.default_rng(i), 1.0)[0]) for i in range(3)]
    assert done == [0, 0, 2]


def test_onset_erlang_mean_and_spread():
    p = dict(P, onset_k=4)
    x = search.onset_times(p, 100000, np.random.default_rng(0))
    assert x.mean() == pytest.approx(22, rel=0.01)
    assert x.std() == pytest.approx(22 / 2, rel=0.02)


def test_gate_closed_at_onset_half_at_tau_open():
    assert search.jump1_rate(P, 0.0) == 0
    assert search.jump1_rate(P, 180.0) == pytest.approx(0.08)


def test_two_donors_share_follows_the_bin():
    C = toy(donors=("A", "B"))
    T = NS(donors=[dloop_pool([0, 1]), dloop_pool([2, 3])], share=np.array([[1.0, 1.0], [0.25, 1.0]]))
    rows = cells.draw_pairs(T, C, np.arange(20000), np.ones(20000, dtype=np.int64), np.random.default_rng(0))
    assert (rows < 2).mean() == pytest.approx(0.25, abs=0.01)
    rows = cells.draw_pairs(T, C, np.arange(100), np.zeros(100, dtype=np.int64), np.random.default_rng(0))
    assert (rows < 2).all()


def dloop_pool(rows):
    return NS(rows=np.array(rows), p=np.full(len(rows), 1 / len(rows)))


def run_toy(p=P, n=3000, donors=("D",), record=False):
    C = toy(donors=donors)
    C.donor[2:] = len(donors) - 1
    n_tau = 16
    hazard = np.zeros((5, n_tau))
    hazard[1:] = 0.5
    T = NS(hazard=hazard, birth=np.full(5, 0.5), off_rate=None, off=None, m=np.array([60]), pm=np.array([1.0]),
           share=None if len(donors) == 1 else np.array([[0.5, 1.0]] * 5),
           donors=[dloop_pool([0, 1])] if len(donors) == 1 else [dloop_pool([0, 1]), dloop_pool([2, 3])])
    return cells.run(p, C, T, n, seed=1, record=record), C


def test_anchored_cell_holds_and_extension_restarts():
    res, C = run_toy(dict(P, r_stop=0.0, r_dext=2.0, r_jump1_max=2.5, tau_open=1.0, n_hours=2.0), record=True)
    lg = res.log
    assert (res.n_ext > 0).any()
    ext = lg["extended"] == 1
    assert (lg["t_end"][ext] >= lg["t_creation"][ext]).all()
    assert np.isfinite(res.t_stop).sum() == 0


def test_new_dloop_stays_one_step():
    # the classic draws koff2 on the D-loops of the start of the step: at a huge koff2 one step, no less
    res, _ = run_toy(dict(P, r_off2=1e9, r_stop=0.0, tau_open=1.0), record=True)
    lg = res.log
    gone = lg["t_end"] >= 0
    assert gone.sum() > 100
    assert (lg["t_end"][gone] == lg["t_creation"][gone] + 1).all()


def test_stop_ends_the_cell_and_clears_the_dlc():
    res, _ = run_toy(dict(P, r_stop=5.0, r_dext=2.0, r_jump1_max=2.5, tau_open=1.0, n_hours=2.0))
    stopped = np.isfinite(res.t_stop)
    assert stopped.any()
    assert res.dlc[0][stopped, -1].sum() == 0


def test_same_seed_same_cells_with_or_without_the_log():
    a, _ = run_toy()
    b, _ = run_toy(record=True)
    assert np.array_equal(a.dlc, b.dlc) and np.array_equal(a.t_ext, b.t_ext)


def test_two_donors_are_counted_apart():
    res, _ = run_toy(dict(P, r_dext=2.0, r_jump1_max=2.5, tau_open=1.0, n_hours=2.0), donors=("A", "B"))
    assert res.dlc.shape[0] == 2 and res.t_ext.shape[0] == 2
    ratio = np.isfinite(res.t_ext[0]).sum() / np.isfinite(res.t_ext[1]).sum()
    assert ratio == pytest.approx(1, rel=0.2)
