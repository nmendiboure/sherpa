"""
Background of a filament at steady state. Fragments only bind where they fit and leave at their own
rate, so detailed balance holds: they are a 1D gas of hard rods with one fugacity per site. A rod of
size l spans l + 1 sites (next start >= end + 2). Solved exactly by transfer matrix, theta enters
through r_on / r_off1 only.
"""

import numpy as np

from sherpa.reduced.molecular.rates import FOOT, K, adj

L_MAX = 40          # rods longer than that count as that


def rod_table(site, w3, matched, donor, clip):
    # A[s, size]: sum over the background pairs of their lifetime in 1 / r_off1, one column per size
    size = np.minimum(K + w3, L_MAX)
    n_s = site.max() + 1
    A = np.zeros((n_s, L_MAX - K + 1))
    np.add.at(A, (site[~donor], size[~donor] - K), 1 / adj(matched[~donor], clip))
    pairs = np.bincount(site[~donor], minlength=n_s).astype(float)
    return A / pairs.sum(), pairs / pairs.sum()


def rods(A, u):
    # transfer matrix at fugacity u x A -> P(no rod over [s, s + 8]), P(rod starts at s), rods at s.
    # c: log Z of the starts >= i, d: log Z of the rods ending before i
    n_s, n_l = A.shape
    z = u * A
    sizes = np.arange(K, K + n_l)
    n = n_s + L_MAX + 12
    c, d = np.zeros(n + 2), np.zeros(n + 2)
    r = np.ones(n + 1)
    for i in range(n_s - 1, -1, -1):
        r[i] = 1 + (z[i] * np.exp(c[i + sizes + 1] - c[i + 1])).sum()
        c[i] = c[i + 1] + np.log(r[i])
    for i in range(1, n):
        j = i - sizes - 1
        ok = j >= 0
        js = np.minimum(j[ok], n_s - 1)
        zz = z[js, np.flatnonzero(ok)] * (j[ok] < n_s)
        d[i] = d[i - 1] + np.log(1 + (zz * np.exp(d[js] - d[i - 1])).sum())
    open_ = np.exp(d[:n_s] + c[FOOT:n_s + FOOT] - c[0])
    n_rods = u * (A * np.exp(d[:n_s, None] + c[np.arange(n_s)[:, None] + sizes + 1] - c[0])).sum(1)
    return open_, 1 - 1 / r, n_rods


def steady(A, pairs, x):
    # u such that kon balances: r_on n_free P(pair) = u r_off1 / N, with x = r_on / r_off1
    def gap(lu):
        o, _, _ = rods(A, np.exp(lu))
        return lu - np.log(x * o.sum() / FOOT / (pairs @ o))
    lo, hi = -2.0, 16.0
    for _ in range(26):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return rods(A, np.exp((lo + hi) / 2))
