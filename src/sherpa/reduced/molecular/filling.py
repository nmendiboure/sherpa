"""
A visit in time. The filament starts empty and fills along the family of rods of gas.py; a seed is
worth what the filament is worth when it reaches l_min, then forms its D-loop after a first-order
delay. Donor D-loops also compete for room: the rate has a ceiling.
"""

import numpy as np

from sherpa.reduced.molecular.gas import rods
from sherpa.reduced.molecular.rates import FOOT, K
from sherpa.reduced.molecular.seed import koff1, seed_value


def levels(A, pairs, th, u_inf, d_site, d_m, k_obs, n=14):
    # the filament from empty to steady state: per level, rods, kon trials and what a kon is worth
    us = np.r_[0.0, u_inf * np.geomspace(1e-3, 1, n)]
    ok = d_m >= int(th["l_min"])
    out = np.zeros((len(us), 3))
    for i, u in enumerate(us):
        o, b, nr = rods(A, u)
        V = seed_value(th, b, len(o), k_obs)
        out[i] = nr.sum(), o.sum() / FOOT, (o[d_site] * V[d_site] * ok).sum() / len(d_site) / (pairs @ o)
    return out


def follow(th, q, dt, n, tab, k_e):
    # expected first donor D-loops so far, H(step). Pending donor fragments count as rods, in units
    # of background rods, which gives the saturation
    l_min = int(th["l_min"])
    p_on = -np.expm1(-th["r_on"] * dt)
    lam = th["r_dloop"] + float(koff1(th, max(l_min, th["koff1_clip_nt"])))
    lag = int(max(l_min - K, 0) / th["r_elong"] / dt)
    rel = (l_min + 1) / (K + 2.0)
    N, y = 0.0, 0.0
    v, H, tot = np.zeros(n), np.zeros(n), 0.0
    for t in range(n):
        x = N + y * rel
        free = np.interp(x, tab[:, 0], tab[:, 1])
        worth = np.interp(x, tab[:, 0], tab[:, 2])
        kon = free * p_on
        N += kon * (1 - q) - N * (-np.expm1(-k_e * dt))
        v[t] = kon * q
        y += (v[t - lag] if t >= lag else 0.0) * worth
        out = y * -np.expm1(-lam * dt)
        y -= out
        tot += out
        H[t] = tot
    return H


def ceiling(th, q, boost, n_s):
    # donor fragments are long and the 5' neighbour closes the hole a leaver opens in g / (2 r_elong).
    # They hold when a hole catches one new seed on average before closing, which gives their
    # spacing g and the ceiling r_dloop n_s / g. An Rdh54 stops a fragment too, so it bounds g.
    g = np.sqrt(18 * th["r_elong"] / (th["r_on"] * q * boost))
    rho = th["rdh54_per_kb"] / 1000.0
    return th["r_dloop"] * n_s * np.sqrt(1 / g ** 2 + rho ** 2)


def next_rate(th, q, dt, n, tab, k_e, top, H):
    # birth rate once a donor D-loop is there, mean over the time spent in that state: harmonic sum
    # of a q (seeds alone) and of the ceiling, while the filament fills
    p_on = -np.expm1(-th["r_on"] * dt)
    p_off = -np.expm1(-k_e * dt)
    N, p1, num, den = 0.0, 0.0, 0.0, 0.0
    dH = np.diff(np.r_[0.0, H])
    for t in range(n):
        free = np.interp(N, tab[:, 0], tab[:, 1])
        worth = np.interp(N, tab[:, 0], tab[:, 2])
        kon = free * p_on
        N += kon * (1 - q) - N * p_off
        r = 1 / (1 / max(kon * worth / dt * q, 1e-12) + 1 / top)
        num += p1 * r
        den += p1
        p1 -= min(p1 * r * dt, p1)
        p1 += np.exp(-H[t]) * dH[t]
    return num / max(den, 1e-12)
