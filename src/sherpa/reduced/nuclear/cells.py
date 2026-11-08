"""
Whole cells, one array per thing a cell holds, every cell one step at a time. Onset, jumps, anchoring
(no jump while a D-loop holds the filament, whatever it is on), births read from the table, fates.
Each step: fates, then jumps, births, record.
An extension restarts the search at the DSB bin and starts the stop clock; it counts on a donor only
if the D-loop was on that donor.
"""

from typing import NamedTuple

import numpy as np

from sherpa.reduced.molecular.table import TAU
from sherpa.reduced.nuclear.dloop import Log, Slots, fates, place
from sherpa.reduced.nuclear.search import jumps, onset_times

CAPTURE = 60        # steps between two records, 2 min at dt = 2 s


class Run(NamedTuple):
    dlc: np.ndarray             # donors x cells x records, bp engaged
    t_ext: np.ndarray           # donors x cells, first extension on that donor (min), inf if none
    n_ext: np.ndarray           # cells, extensions anywhere
    t_stop: np.ndarray          # cells (min), inf if the search never stopped
    onset: np.ndarray           # cells (min)
    dt: float                   # min
    n_steps: int
    log: dict | None            # one array per field of nuclear.dloop.Log
    bins: np.ndarray | None     # cells x records, bin of the filament, -1 before onset and after stop


def draw_pairs(T, C, cells, bins, rng):
    # donor pairs for these births. With several donors, the bin decides which one
    if T.share is None:
        pool = T.donors[0]
        return rng.choice(pool.rows, len(cells), p=pool.p)
    which = (rng.random(len(cells))[:, None] > T.share[bins]).sum(axis=1)
    rows = np.zeros(len(cells), dtype=np.int64)
    for d, pool in enumerate(T.donors):
        mine = which == d
        if mine.any():
            rows[mine] = rng.choice(pool.rows, mine.sum(), p=pool.p)
    return rows


def run(p, C, T, n_cells, seed=0, record=False):
    rng = np.random.default_rng(seed)
    dt = p["dt"] / 60.0
    n_t = int(p["n_hours"] * 60 / dt)
    onset = onset_times(p, n_cells, rng)
    bin_ = np.full(n_cells, C.dsb, dtype=np.int64)
    enter = onset.copy()            # time the current visit started
    S = Slots(n_cells)
    n_d = len(C.donors)
    t_ext = np.full((n_d, n_cells), np.inf)
    t_stop = np.full(n_cells, np.inf)
    n_ext = np.zeros(n_cells, dtype=np.int32)
    n_rec = n_t // CAPTURE + 1
    dlc = np.zeros((n_d, n_cells, n_rec), dtype=np.int32)
    log = Log() if record else None
    bins = np.full((n_cells, n_rec), -1, dtype=np.int16) if record else None

    for it in range(n_t):
        t = it * dt
        idx = np.flatnonzero((t >= onset) & (t < t_stop))
        # fates first, on the D-loops of the start of the step as in the classic: a new one stays one step
        who, slot, donor = fates(S, idx, p, rng, dt, it, log)
        if len(who):
            done = np.unique(who)
            on = donor >= 0
            np.minimum.at(t_ext, (donor[on], who[on]), t)
            n_ext[done] += 1
            new = done[n_ext[done] == 1]        # the first extension, wherever it is
            if p["r_stop"] > 0:
                t_stop[new] = t + rng.exponential(1 / p["r_stop"], len(new))
            if log is not None:
                log.close(S.event[who, slot], it, extended=True)
                log.close(S.event[done].ravel()[S.size[done].ravel() > 0], it)
            S.size[done] = 0
            bin_[done] = C.dsb
            enter[done] = t

        held = S.size[idx] > 0
        n_all = held.sum(axis=1)
        n_don = (held & (S.donor[idx] >= 0)).sum(axis=1)

        jumps(bin_, enter, idx[n_all == 0], onset, t, dt, p, C, rng)

        tau = t - enter[idx]
        j = np.minimum(np.searchsorted(TAU, tau, side="right") - 1, T.hazard.shape[1] - 1)
        rate = np.where(n_don == 0, T.hazard[bin_[idx], j], T.birth[bin_[idx]])
        born = idx[rng.random(len(idx)) < -np.expm1(-rate * dt)]
        if len(born):
            place(S, C, T, p, born, draw_pairs(T, C, born, bin_[born], rng), rng, it, log)
        if T.off is not None:
            bo = idx[rng.random(len(idx)) < -np.expm1(-T.off_rate[bin_[idx]] * dt)]
            if len(bo):
                place(S, C, T, p, bo, rng.choice(T.off.rows, len(bo), p=T.off.p), rng, it, log)

        if it % CAPTURE == 0:
            k = it // CAPTURE
            live = t < t_stop
            for d in range(n_d):
                dlc[d, :, k] = np.where(live, (S.size * (S.donor == d)).sum(axis=1), 0)
            if record:
                bins[idx, k] = bin_[idx]
    return Run(dlc, t_ext, n_ext, t_stop, onset, dt, n_t, log.frame() if record else None, bins)
