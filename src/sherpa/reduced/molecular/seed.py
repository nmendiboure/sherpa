"""
What a seed is worth, by a backward recursion on its length, no random draw. It grows nt by nt at
r_elong; the next nt is free, or the start of another fragment (it waits for it to leave), or an
Rdh54 or the end of the filament (dead end). It dies at koff1 of its matched length; once at l_min
it also forms a D-loop at r_dloop.
"""

import numpy as np

from sherpa.reduced.molecular.rates import K, adj


def koff1(th, m):
    return th["r_off1"] * adj(np.asarray(m), th["koff1_clip_nt"])


def seed_value(th, b, n_s, k_obs):
    # V[s]: chance that a seed at s becomes a D-loop, b[p]: chance a fragment starts at p
    l_min = int(th["l_min"])
    r_d, r_e = th["r_dloop"], th["r_elong"]
    M = max(l_min, th["koff1_clip_nt"])
    rd = lambda m: r_d if m >= l_min else 0.0
    br = th["rdh54_per_kb"] / 1000.0
    V = np.full(n_s, rd(M) / (rd(M) + koff1(th, M)))
    s = np.arange(n_s)
    for m in range(M - 1, K - 1, -1):
        a, f = koff1(th, m), rd(m)
        stuck = f / (f + a)
        go = np.exp(-(a + f) / r_e)
        form = (1 - go) * f / (a + f) if a + f > 0 else 0.0
        p = s + m
        end = p >= n_s + K - 1
        bb = np.where(end, 0.0, b[np.minimum(p, len(b) - 1)]) if m > K else 0.0
        dead = np.where(end, 1.0, br)
        wait = k_obs / (k_obs + a + f)
        V = form + go * ((1 - bb - dead) * V + bb * (wait * V + f / (k_obs + a + f)) + dead * stuck)
    return V


def wall_value(th, walls, b_mean, k_obs):
    # same recursion for a seed that stops at its wall, one value per wall length
    l_min = int(th["l_min"])
    r_d, r_e = th["r_dloop"], th["r_elong"]
    br = th["rdh54_per_kb"] / 1000.0
    k = lambda x: float(koff1(th, x))
    out = {}
    for wall in walls:
        v = r_d / (r_d + k(wall))
        for m in range(wall - 1, K - 1, -1):
            a, f = k(m), (r_d if m >= l_min else 0.0)
            go = np.exp(-(a + f) / r_e)
            form = (1 - go) * f / (a + f)
            bb = b_mean if m > K else 0.0
            w = k_obs / (k_obs + a + f)
            v = form + go * ((1 - bb - br) * v + bb * (w * v + f / (k_obs + a + f)) + br * f / (f + a))
        out[int(wall)] = v
    return out


def length_law(th, b_mean, k_obs, n_nt):
    # P(m): length of the fragment when it forms its D-loop, the same chain walked forward
    l_min = int(th["l_min"])
    r_d, r_e = th["r_dloop"], th["r_elong"]
    br = th["rdh54_per_kb"] / 1000.0
    m = np.arange(K, n_nt + 1)
    a = koff1(th, m)
    f = np.where(m >= l_min, r_d, 0.0)
    go = np.exp(-(a + f) / r_e)
    bb = np.where(m > K, b_mean, 0.0)
    w = k_obs / (k_obs + a + f)
    step = go * ((1 - bb - br) + bb * w)
    stop = (1 - go) * f / (a + f) + go * (bb * f / (k_obs + a + f) + br * f / (f + a))
    pm = np.cumprod(np.r_[1.0, step[:-1]]) * stop
    return m, pm / pm.sum()
