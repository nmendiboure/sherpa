"""
The computed table: the hard-rod gas against brute force on a small filament, the seed recursion
against a closed form and a direct simulation, and the shape of the table.
"""

import itertools

import numpy as np
import pytest

from sherpa.reduced.molecular import filling, gas, seed, table
from sherpa.classic.classes.filament import n_triplets
from sherpa.reduced.molecular.rates import ADJ, FOOT, K, adj

TH = {"l_min": 14, "r_off1": 0.7, "r_dloop": 0.5, "r_elong": 300.0, "rdh54_per_kb": 2.0, "r_on": 1.2,
      "koff1_clip_nt": 20}
CLIP = TH["koff1_clip_nt"]


def brute(A, u):
    # every set of rods on the filament, weight z per rod, next start >= end + 2
    n_s, n_l = A.shape
    rods = [(i, K + j) for i in range(n_s) for j in range(n_l) if A[i, j] > 0]
    Z = 0.0
    start = np.zeros(n_s)
    empty = np.zeros(n_s)
    for r in range(len(rods) + 1):
        for c in itertools.combinations(rods, r):
            c = sorted(c)
            if any(b[0] < a[0] + a[1] + 1 for a, b in zip(c, c[1:])):
                continue
            w = np.prod([u * A[i, l - K] for i, l in c]) if c else 1.0
            Z += w
            for i, l in c:
                start[i] += w
            for s in range(n_s):
                if all(i + l < s or i > s + FOOT - 1 for i, l in c):
                    empty[s] += w
    return empty / Z, start / Z


def test_rods_match_brute_force():
    rng = np.random.default_rng(3)
    A = np.zeros((14, gas.L_MAX - K + 1))
    A[:, 0] = rng.random(14)
    A[:, 2] = rng.random(14) * (rng.random(14) < 0.5)
    o, _, n = gas.rods(A, 0.4)
    o_b, n_b = brute(A, 0.4)
    assert n == pytest.approx(n_b, rel=1e-9)
    assert o == pytest.approx(o_b, rel=1e-9)


def test_steady_balances_kon_and_koff():
    rng = np.random.default_rng(1)
    A = rng.random((60, gas.L_MAX - K + 1)) * (rng.random((60, gas.L_MAX - K + 1)) < 0.2)
    A /= A.sum()
    pairs = rng.random(60)
    pairs /= pairs.sum()
    x = 1.7
    o, _, nr = gas.steady(A, pairs, x)
    u = x * o.sum() / FOOT / (pairs @ o)
    assert gas.rods(A, u)[2] == pytest.approx(nr, rel=1e-5)


def test_koff1_stops_at_the_clip():
    assert adj(np.array(K), CLIP) == 1.0
    assert adj(np.array(CLIP + 60), CLIP) == adj(np.array(CLIP), CLIP)
    for clip in (18, 20, 21):                       # the table of the classic
        m = np.arange(K, 80)
        want = [ADJ ** min(n_triplets(x, K), n_triplets(clip, K)) for x in m]
        assert adj(m, clip) == pytest.approx(want)


def test_a_later_cap_changes_the_value_of_a_seed():
    a = seed.seed_value(dict(TH, rdh54_per_kb=0.0, r_elong=1e9), np.zeros(400), 200, 0.5)[10]
    b = seed.seed_value(dict(TH, rdh54_per_kb=0.0, r_elong=1e9, koff1_clip_nt=21), np.zeros(400), 200, 0.5)[10]
    assert b > a


def test_seed_value_no_obstacle_closed_form():
    # nothing in the way, very fast growth: a seed reaches the clip, then the race r_dloop / koff1
    th = dict(TH, rdh54_per_kb=0.0, r_elong=1e9)
    V = seed.seed_value(th, np.zeros(400), 200, 0.5)
    a = th["r_off1"] * float(adj(np.array(CLIP), CLIP))
    assert V[10] == pytest.approx(th["r_dloop"] / (th["r_dloop"] + a), rel=1e-4)
    assert V[-1] < V[10]            # cut by the end of the filament, under l_min


def test_seed_value_against_simulation():
    th = dict(TH, r_elong=30.0, rdh54_per_kb=10.0)
    n_s, b_mean, k_obs = 300, 0.02, 0.4
    V = seed.seed_value(th, np.full(n_s + 40, b_mean), n_s, k_obs)[50]
    rng = np.random.default_rng(0)
    M = max(th["l_min"], CLIP)
    br = th["rdh54_per_kb"] / 1000
    win = 0
    N = 40000
    for _ in range(N):
        m = K
        while True:
            a, f = th["r_off1"] * float(adj(np.array(m), CLIP)), th["r_dloop"] if m >= th["l_min"] else 0.0
            if m >= M:                                          # past the clip, only the race is left
                win += rng.random() < f / (f + a)
                break
            r = a + f
            if rng.exponential(1 / r) < 1 / th["r_elong"]:      # ends before the next nt
                win += rng.random() < f / r
                break
            u = rng.random()
            obstacle = b_mean if m > K else 0.0
            if u < obstacle and rng.random() >= k_obs / (k_obs + r):
                win += rng.random() < f / r                     # ends while it waits
                break
            if obstacle <= u < obstacle + br:                   # dead end: only the race is left
                win += f > 0 and rng.random() < f / r
                break
            m += 1
    assert V == pytest.approx(win / N, abs=4 * np.sqrt(V * (1 - V) / N))


def test_length_law_is_a_law_from_l_min():
    m, pm = seed.length_law(TH, 0.02, 0.4, 300)
    assert pm.sum() == pytest.approx(1.0)
    assert pm[m < TH["l_min"]].sum() == 0


def test_ceiling_grows_with_q_and_is_bounded_by_rdh54():
    a, b = filling.ceiling(TH, 0.01, 1.0, 2000), filling.ceiling(TH, 0.1, 1.0, 2000)
    assert a < b
    none = filling.ceiling(dict(TH, rdh54_per_kb=0.0), 1e-6, 1.0, 2000)
    assert filling.ceiling(TH, 1e-6, 1.0, 2000) > none


def test_per_bin_proportional_under_the_grid():
    Hs = np.tile(np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]), (1, 2))
    q = np.array([1e-4, 5e-4, table.Q_GRID[0], table.Q_GRID[-1]])
    out = table.per_bin(Hs, q)
    assert out[0, 0] == pytest.approx(0.1) and out[1, 1] == pytest.approx(0.5)
    assert out[2, 0] == pytest.approx(1.0) and out[3, 0] == pytest.approx(6.0)


def test_span_counts_used_sites():
    site = np.array([3, 3, 9, 20])
    assert table.span(np.ones(4) / 4, np.array([1, 2, 3, 4]), 10) == pytest.approx(4)
    assert table.span(np.array([2.0, 0, 2, 0]), site, 30) == pytest.approx(2)
