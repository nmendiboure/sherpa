"""
D-loops of a cell. A D-loop is an interval on the filament, drawn from a pair of the walls table and
placed by the rules of Filament.dloop_formation: refused if its site is blocked, 3' end at the wall,
the fragment length or the next D-loop, 5' end at the nearest of an Rdh54, the 5' wall of the pair,
the previous D-loop. Crowding, stacking, the limit of a junction and the exclusion between copies of
a repeat all come from that geometry.
"""

import numpy as np

from sherpa.reduced.molecular.rates import K

SLOTS = 24          # D-loops a cell can hold
BIG = 10 ** 7


def koff2(size, p, mm=0):
    n = np.maximum(0, (size - mm - K + 2) // 3)
    return p["r_off2"] * 2.0 ** (-3.0 * (n - (p["koff2_ref_nt"] - K + 2) // 3) / p["l_half"]) * p["reject_stringency_S"] ** mm


class Slots:
    # one row per cell, one column per D-loop; size 0 = free slot
    def __init__(self, n_cells):
        shape = (n_cells, SLOTS)
        self.size = np.zeros(shape, dtype=np.int32)
        self.start, self.end = np.zeros(shape, dtype=np.int32), np.zeros(shape, dtype=np.int32)
        self.k2 = np.zeros(shape)
        self.step = np.zeros(shape, dtype=np.int16)
        self.donor = np.full(shape, -1, dtype=np.int16)     # -1 off-target
        self.event = np.full(shape, -1, dtype=np.int64)     # row in the log


class Log:
    # one row per D-loop, for the outputs. Grows by doubling; times in steps of dt
    FIELDS = ("cell", "t_creation", "t_end", "extended", "size", "mm", "donor", "bin")

    def __init__(self, n=4096):
        self.n = 0
        self.a = np.full((n, len(self.FIELDS)), -1, dtype=np.int64)

    def add(self, cell, t, size, mm, donor, bin_):
        k = len(cell)
        while self.n + k > len(self.a):
            self.a = np.vstack([self.a, np.full_like(self.a, -1)])
        i = np.arange(self.n, self.n + k)
        self.a[i, 0], self.a[i, 1] = cell, t
        self.a[i, 3] = 0
        self.a[i, 4], self.a[i, 5], self.a[i, 6], self.a[i, 7] = size, mm, donor, bin_
        self.n += k
        return i

    def close(self, rows, t, extended=False):
        rows = rows[rows >= 0]
        self.a[rows, 2] = t
        if extended:
            self.a[rows, 3] = 1

    def frame(self):
        return {f: self.a[:self.n, i] for i, f in enumerate(self.FIELDS)}


def interval(C, p, rows, m, x, nxt, prv):
    # the interval of a D-loop from pair `rows`: fragment of length m, first Rdh54 x nt past its l_min,
    # nxt and prv the D-loops around it. -> size, mismatches, 5' end, 3' end, does it hold
    l_min = int(p["l_min"])
    s = C.site[rows]
    e = np.minimum.reduce([s + m - 1, s + K + C.w3[rows] - 1, nxt - 1, np.full(len(s), C.n_nt - 1)])
    x_min = np.maximum(l_min - (e - s + 1) + K, 0)      # the fragment got to l_min, so no Rdh54 before that
    lo = np.maximum.reduce([s + K - x_min - x, s - C.w5[rows], prv + 1, np.zeros(len(s), dtype=np.int64)])
    size = e - lo + 1
    mm = C.n_mm(rows, lo, e)
    return size, mm, lo, e, size - mm >= l_min


def place(S, C, T, p, cells, rows, rng, t=0, log=None):
    # the D-loops of `cells` from the pairs `rows`
    rho = p["rdh54_per_kb"] / 1000.0
    s = C.site[rows]
    st, en, on = S.start[cells], S.end[cells], S.size[cells] > 0
    blocked = (on & (st - K <= s[:, None]) & (s[:, None] <= en + 1)).any(axis=1)
    keep = ~blocked & ~(on.sum(axis=1) >= SLOTS)
    cells, rows, s, st, en, on = cells[keep], rows[keep], s[keep], st[keep], en[keep], on[keep]
    if not len(cells):
        return
    nxt = np.where(on & (st > s[:, None]), st, BIG).min(axis=1)
    prv = np.where(on & (en < s[:, None]), en, -1).max(axis=1)
    m = rng.choice(T.m, len(cells), p=T.pm)
    x = rng.geometric(rho, len(s)) - 1 if rho > 0 else np.full(len(s), BIG)
    size, mm, lo, e, ok = interval(C, p, rows, m, x, nxt, prv)
    cells, rows, e, lo, size, mm = cells[ok], rows[ok], e[ok], lo[ok], size[ok], mm[ok]
    if not len(cells):
        return
    slot = np.argmin(S.size[cells] > 0, axis=1)
    S.size[cells, slot], S.start[cells, slot], S.end[cells, slot] = size, lo, e
    S.k2[cells, slot] = koff2(size, p, mm)
    S.step[cells, slot] = 0
    S.donor[cells, slot] = C.donor[rows]
    if log is not None:
        S.event[cells, slot] = log.add(cells, t, size, mm, C.donor[rows], C.bin[rows])


def fates(S, cells, p, rng, dt, t=0, log=None):
    # each D-loop of `cells` leaves at koff2 or moves one extension step, at n_dext r_dext.
    # -> cells whose D-loop finished extending, and for each its slot's donor
    ci, si = np.nonzero(S.size[cells] > 0)
    if not len(ci):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int16)
    cell = cells[ci]
    a = p["n_dext"] * p["r_dext"]
    k = S.k2[cell, si]
    tot = -np.expm1(-(k + a) * dt)
    u = rng.random(len(cell))
    off = u < k / (k + a) * tot
    adv = (~off) & (u < tot)
    S.size[cell[off], si[off]] = 0
    if log is not None:
        log.close(S.event[cell[off], si[off]], t)
    S.step[cell[adv], si[adv]] += 1
    over = S.step[cell[adv], si[adv]] >= p["n_dext"]
    who, slot = cell[adv][over], si[adv][over]
    return who, slot, S.donor[who, slot]
