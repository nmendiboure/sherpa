"""
The visit table of one theta_M and one construction, what the nuclear layer reads. Computed, no
simulation: a few seconds per theta.

Per bin, through its q:
    hazard[v, j]    first donor D-loop, per tau interval
    birth[v]        next donor D-loops
    off_rate[v]     off-target D-loops
Pairs a D-loop is drawn from: `donors` (rows, p) per donor, `off` (rows, p), and m, pm the length of
the fragment at formation. All rates share one ceiling, r_dloop L / g, with L the span of the
filament the pairs can use, so a small target saturates on its own span.
"""

from typing import NamedTuple

import numpy as np

from sherpa.reduced.molecular.filling import ceiling, follow, levels, next_rate
from sherpa.reduced.molecular.gas import steady
from sherpa.reduced.molecular.rates import FOOT, K
from sherpa.reduced.molecular.seed import length_law, seed_value, wall_value

TAU = np.array([0, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 12, 20, 30, 45, 60])  # min in a visit
Q_GRID = np.array([0.001, 0.003, 0.00958, 0.0316, 0.103, 0.311])
DT, N_STEPS = 1 / 30, 1800      # 60 min


class Pool(NamedTuple):
    rows: np.ndarray
    p: np.ndarray


class Table(NamedTuple):
    hazard: np.ndarray
    birth: np.ndarray
    off_rate: np.ndarray | None
    donors: list
    off: Pool | None
    m: np.ndarray
    pm: np.ndarray
    share: np.ndarray | None        # bins x donors, cumulated, None with one donor
    bp_background: float            # nt of fragments on a filament at steady state
    span_donor: float
    span_off: float
    kappa: float


def per_bin(Hs, q):
    # value at the q of every bin: log-log between two q, proportional to q under the smallest
    lq, x = np.log(Q_GRID), np.log(np.maximum(q, 1e-300))
    out = np.zeros((len(q), Hs.shape[1]))
    for j in range(Hs.shape[1]):
        ly = np.log(np.maximum(Hs[:, j], 1e-30))
        out[:, j] = np.exp(np.interp(x, lq, ly)) * np.where(q < Q_GRID[0], q / Q_GRID[0], 1.0)
    return out


def span(weight, site, n_sites):
    # how many sites the pairs really use: inverse Simpson of the weight per site
    w = np.bincount(site, weight, minlength=n_sites)
    return w.sum() ** 2 / (w ** 2).sum()


def build(th, C):
    l_min = int(th["l_min"])
    n_s = C.n_sites
    x = th["r_on"] / th["r_off1"]
    A, pairs, life = C.background(th["koff1_clip_nt"])
    o, gap, nr = steady(A, pairs, x)
    k_obs = th["r_off1"] / life
    V = seed_value(th, gap, n_s, k_obs)
    F = pairs @ o
    kon = th["r_on"] * o.sum() / FOOT
    b_mean = gap[:n_s].mean()
    tab = levels(A, pairs, th, x * o.sum() / FOOT / F, C.d_site, C.d_m, k_obs)
    k_e = kon / nr.sum()
    m, pm = length_law(th, b_mean, k_obs, C.n_nt)

    # donors
    q_v = C.q.sum(axis=1)
    rows = np.flatnonzero(C.is_don & (C.m >= l_min))
    n_tau = len(TAU) - 1
    if len(rows):
        wd = o[C.site[rows]] * V[C.site[rows]]
        L_d = span(wd, C.site[rows], n_s)
        boost = o[C.d_site].mean() / F
        Hs, bs = [], []
        idx = np.maximum((TAU[1:] / DT).astype(int) - 1, 0)
        for q in Q_GRID:
            H = follow(th, q, DT, N_STEPS, tab, k_e)
            Hs.append(np.r_[0.0, H[idx]])
            top = ceiling(th, q * n_s / L_d, boost, L_d)
            bs.append([next_rate(th, q, DT, N_STEPS, tab, k_e, top, H)])
        H_v = per_bin(np.maximum(np.maximum.accumulate(np.array(Hs), axis=1), 1e-30), q_v)
        hazard = np.diff(H_v, axis=1) / np.diff(TAU)
        birth = per_bin(np.array(bs), q_v)[:, 0]
    else:
        L_d, wd, boost = 0.0, np.zeros(0), o[C.d_site].mean() / F
        hazard, birth = np.zeros((len(q_v), n_tau)), np.zeros(len(q_v))

    n_d = len(C.donors)
    pools, share = [], None
    for d in range(n_d):
        mine = C.donor[rows] == d
        pools.append(Pool(rows[mine], wd[mine] / wd[mine].sum() if mine.any() else wd[mine]))
    if n_d > 1:
        reach = C.q * [len(p.rows) > 0 for p in pools]
        share = np.cumsum(reach, axis=1) / np.maximum(reach.sum(axis=1, keepdims=True), 1e-300)

    # off-target
    fr = np.flatnonzero(C.is_off & (C.m >= l_min))
    off, off_rate, L_o, kappa = None, None, 0.0, 0.0
    if len(fr):
        q_off = C.q_off(l_min)
        cap = min(int(C.m[fr].max()), 60)
        val = wall_value(th, np.arange(l_min, cap + 1), b_mean, k_obs)
        vm = np.array([val[min(int(x), cap)] for x in C.m[fr]])
        wo = o[C.site[fr]] * vm
        kappa = kon * wo.mean() / F
        L_o = span(wo, C.site[fr], n_s)
        top = ceiling(th, np.maximum(q_off, 1e-12) * n_s / L_o, boost, L_o)
        off_rate = 1 / (1 / np.maximum(kappa * q_off, 1e-30) + 1 / top)
        off = Pool(fr, wo / wo.sum())
    bp = float((nr * (K + (A @ np.arange(A.shape[1])) / np.maximum(A.sum(axis=1), 1e-300))).sum())
    return Table(hazard, birth, off_rate, pools, off, m, pm, share, bp, L_d, L_o, kappa)
