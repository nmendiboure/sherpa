"""The filament between bins: telegraph between the DSB bin and a random bin, gated from onset."""

import numpy as np


def onset_times(p, n_cells, rng):
    # delay from induction to search, Erlang(onset_k) with mean onset_mean
    k = int(p["onset_k"])
    if k == 1:
        return rng.exponential(p["onset_mean"], n_cells)
    return rng.gamma(k, p["onset_mean"] / k, n_cells)


def jump1_rate(p, x):
    # out of the DSB bin, x min after onset
    return p["r_jump1_max"] * x ** 2 / (p["tau_open"] ** 2 + x ** 2)


def jumps(bin_, enter, free, onset, t, dt, p, C, rng):
    # one step for the unanchored cells `free`
    x = t - onset[free]
    r1 = jump1_rate(p, x)
    r2 = 1 - np.exp(-p["r_jump2"] * dt)
    go = free[rng.random(len(free)) < np.where(bin_[free] == C.dsb, -np.expm1(-r1 * dt), r2)]
    if len(go):
        bin_[go] = np.where(bin_[go] == C.dsb, rng.choice(C.valid, len(go)), C.dsb)
        enter[go] = t
