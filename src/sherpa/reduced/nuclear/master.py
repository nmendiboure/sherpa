"""
The nuclear layer as a master equation: what the cells of nuclear.cells do on average, no draw, so
the same theta always gives the same numbers. One step, as a cell: fates, jumps, births, record.

What a cell can be, in a group of bins of close q (rates only depend on q):
    F  free, at a phase of its visit
    H  holding a D-loop, its oldest, of a kind (a donor or off-target), a class of koff2, a step of
       extension
    S  the D-loops beside the oldest, as expected numbers per cohort of oldest (kind, step). Few cells
       hold more than two, and those beside it are independent: a Poisson cloud
Each of these exists once per layer: cells not extended yet, extended and on their stop clock, and
extended but not on donor d, which is how the first extension per donor is followed.

Everything is solved from the onset of a cell, then convolved by the law of the onset, so the gate
of the jumps only depends on the time. D-loops come from `interval` on fixed nodes: alone for a
first one, beside a D-loop that stays for those after it, which is all the geometry there is.
Cells hold D-loops too short to matter for one step only: flash ones never enter H, they only count
for their bp, their extensions and the time they hold.
"""

from typing import NamedTuple

import numpy as np
from scipy.stats import gamma, qmc

from sherpa.reduced.molecular.table import TAU
from sherpa.reduced.nuclear.cells import CAPTURE
from sherpa.reduced.nuclear.dloop import BIG, K, interval, koff2
from sherpa.reduced.nuclear.search import jump1_rate

DT_S = 6.0              # s, three steps of the cells
N_CLASS = 5             # classes of koff2 per kind
N_GROUP = 16            # groups of bins
N_PHASE = 4             # Erlang phases per interval of TAU
XC = (250, 500, 1000, 2000)     # crosslinks, as in the outputs
NODES = qmc.Sobol(4, scramble=True, seed=20261106).random_base2(14)         # same for every theta: no noise
NODES2 = qmc.Sobol(4, scramble=True, seed=20261107).random_base2(14)
EPS = 1e-300


class Curves(NamedTuple):
    dle: np.ndarray             # donors x records, cells extended on that donor
    dlc: np.ndarray             # donors x records, bp engaged, mean over the cells
    capture: np.ndarray         # donors x XC x records, DLC signal per crosslink density
    n_ext: np.ndarray           # records, extensions per cell
    occupancy: np.ndarray       # groups x records, live cells by group of bins
    group: np.ndarray           # group of each bin, -1 none
    dt: float                   # min, between two records


class Mix(NamedTuple):
    # D-loops of one kind in one situation
    acc: float                  # share of the draws that hold
    w: np.ndarray               # share of those per class
    k: np.ndarray               # koff2 of the class
    bp: np.ndarray
    g: np.ndarray               # XC x classes, mean of exp(-size / xc)
    flash: float                # share gone within a step
    p_ext: float                # chance of a flash one to extend
    bp_t: float                 # flash ones: mean of bp x time held
    cap_t: np.ndarray           # flash ones: mean of (1 - exp(-size / xc)) x time held


def nodes(pool, T, U):
    # pairs and fragment lengths at the nodes
    cdf = np.cumsum(pool.p)
    rows = pool.rows[np.minimum(np.searchsorted(cdf, U[:, 0] * cdf[-1]), len(cdf) - 1)]
    cm = np.cumsum(T.pm)
    return rows, T.m[np.minimum(np.searchsorted(cm, U[:, 1] * cm[-1]), len(cm) - 1)]


def dloops(C, p, rows, m, u, st=None, en=None):
    # nuclear.dloop.place on empty filaments, or beside a D-loop on [st, en]
    rho = p["rdh54_per_kb"] / 1000.0
    x = np.floor(np.log1p(-u) / np.log1p(-rho)).astype(np.int64) if rho > 0 else np.full(len(rows), BIG)
    s = C.site[rows]
    nxt = np.full(len(s), BIG) if st is None else np.where(st > s, st, BIG)
    prv = np.full(len(s), -1) if st is None else np.where(en < s, en, -1)
    size, mm, lo, e, ok = interval(C, p, rows, m, x, nxt, prv)
    if st is not None:
        ok &= ~((st - K <= s) & (s <= en + 1))
    return size, np.maximum(koff2(size, p, mm), 1e-12), lo, e, ok       # r_off2 = 0 is fine, log(k) is taken


def mix(size, k, ok, edges, a, n_d, k_flash, dt_cell):
    n_c = len(edges) + 1
    w, kc, bp, g = np.zeros(n_c), np.zeros(n_c), np.zeros(n_c), np.zeros((len(XC), n_c))
    size, k = size[ok], k[ok].astype(float)
    if not len(k):
        return Mix(ok.mean(), w, kc, bp, g, 0.0, 0.0, 0.0, np.zeros(len(XC)))
    pe = (a / (a + k)) ** n_d
    fl = k >= k_flash
    c = np.searchsorted(edges, np.log(k))
    for i in range(n_c):
        on = (c == i) & ~fl
        if on.any():
            w[i] = on.mean()
            kc[i] = a * (pe[on].mean() ** (-1 / n_d) - 1)       # same chance to extend
            bp[i] = size[on].mean()
            g[:, i] = [np.exp(-size[on] / x).mean() for x in XC]
    held = dt_cell / -np.expm1(-(k + a) * dt_cell)              # a new D-loop stays one step of the cells
    any_ = fl.any()
    return Mix(ok.mean(), w, kc, bp, g, fl.mean(), pe[fl].mean() if any_ else 0.0, (size * held)[fl].mean() if any_ else 0.0,
               np.array([(-np.expm1(-size[fl] / x) * held[fl]).mean() if any_ else 0.0 for x in XC]))


def kinds(p, C, T, dt):
    # alone[y]: first D-loops of kind y, beside[y][z]: kind z next to a D-loop of kind y that stays
    a = max(p["n_dext"] * p["r_dext"], 1e-12)
    n_d = int(p["n_dext"])
    k_flash = 1 / dt
    dt_cell = p["dt"] / 60.0
    pools = [*T.donors, *([T.off] if T.off is not None else [])]
    alone, seen, cuts = [], [], []
    for pool in pools:
        if not len(pool.rows):
            cuts.append(np.zeros(N_CLASS - 1))
            alone.append(mix(np.zeros(1), np.ones(1), np.zeros(1, bool), cuts[-1], a, n_d, k_flash, dt_cell))
            seen.append(None)
            continue
        rows, m = nodes(pool, T, NODES)
        size, k, lo, e, ok = dloops(C, p, rows, m, NODES[:, 2])
        lk = np.log(k[ok & (k < k_flash)])
        cuts.append(np.quantile(lk, np.linspace(0, 1, N_CLASS + 1)[1:-1]) if len(lk) else np.zeros(N_CLASS - 1))
        alone.append(mix(size, k, ok, cuts[-1], a, n_d, k_flash, dt_cell))
        kk = k[ok].astype(float)
        seen.append((lo[ok], e[ok], np.cumsum(-np.expm1(-n_d * np.log1p(kk / a)) / kk)))    # weighted by the time it stays
    beside = []
    for y in range(len(pools)):
        row = []
        for z, pool in enumerate(pools):
            if seen[y] is None or seen[z] is None:
                row.append(mix(np.zeros(1), np.ones(1), np.zeros(1, bool), cuts[z], a, n_d, k_flash, dt_cell))
                continue
            lo, e, cum = seen[y]
            i = np.minimum(np.searchsorted(cum, NODES2[:, 3] * cum[-1]), len(cum) - 1)
            rows, m = nodes(pool, T, NODES2)
            size, k, _, _, ok = dloops(C, p, rows, m, NODES2[:, 2], lo[i], e[i])
            row.append(mix(size, k, ok, cuts[z], a, n_d, k_flash, dt_cell))
        beside.append(row)
    return alone, beside


def group_bins(C):
    # group of each bin: 0 the DSB, then by q, finer where q is high. -> group, landing share per group
    q = np.maximum(C.q.sum(axis=1), 1e-12)
    v = C.valid[C.valid != C.dsb]
    lq = np.log(q[v])
    n = N_GROUP // 2
    low = np.quantile(lq, np.linspace(0, 1, n + 1)[1:-1])
    high = np.log(np.geomspace(max(np.exp(low[-1]), 1e-6) * 1.2, q[v].max(), n - 1, endpoint=False))
    g = np.full(len(q), -1)
    g[C.dsb] = 0
    g[v] = 1 + np.searchsorted(np.sort(np.r_[low, high]), lq)
    used, inv = np.unique(g[g >= 0], return_inverse=True)
    out = np.full(len(q), -1)
    out[g >= 0] = inv
    landing = np.array([np.isin(C.valid, np.flatnonzero(out == i)).sum() for i in range(len(used))], dtype=float)
    return out, landing / landing.sum()


def rates(C, T, group, n_groups, alone):
    # per group: h first donor D-loops [groups x TAU x donors] once drawn, b next ones and o off-target before it
    share = np.ones((T.hazard.shape[0], 1)) if T.share is None else np.diff(np.c_[np.zeros(len(T.share)), T.share], axis=1)
    D = share.shape[1]
    h, b, o = np.zeros((n_groups, T.hazard.shape[1], D)), np.zeros((n_groups, D)), np.zeros(n_groups)
    for i in range(n_groups):
        bins = np.flatnonzero(group == i)
        for d in range(D):
            h[i, :, d] = (T.hazard[bins] * share[bins, d, None]).mean(0) * alone[d].acc
            b[i, d] = (T.birth[bins] * share[bins, d]).mean()
        if T.off is not None:
            o[i] = T.off_rate[bins].mean()
    return h, b, o


def phases(dt):
    # each interval of TAU in Erlang phases, as long as the step allows -> interval of a phase, chance to leave it
    width = np.diff(TAU)
    n = np.minimum(N_PHASE, np.maximum(np.rint(width / dt).astype(int), 1))
    n[-1] = 1
    leave = np.minimum(np.repeat(n * dt / width, n), 1.0)
    leave[-1] = 0.0
    return np.repeat(np.arange(len(width)), n), leave


def onset_law(p, n, dt):
    k = int(p["onset_k"])
    return np.diff(gamma.cdf(np.arange(n + 1) * dt, k, scale=p["onset_mean"] / k))


def solve(p, C, T, dt_s=DT_S):
    dt = dt_s / 60.0
    n_t = int(p["n_hours"] * 60 / dt)
    every = int(round(CAPTURE * p["dt"] / dt_s))
    a = max(p["n_dext"] * p["r_dext"], 1e-12)
    n_d = int(p["n_dext"])
    D = len(C.donors)
    alone, beside = kinds(p, C, T, dt)
    Y = len(alone)
    group, landing = group_bins(C)
    G = len(landing)
    h, b, o = rates(C, T, group, G, alone)
    of, age = phases(dt)
    n_a = len(of)

    p_first = np.zeros((G, n_a, Y))                 # per step: group, phase, kind, once drawn
    p_first[:, :, :D] = -np.expm1(-h[:, of] * dt)
    if T.off is not None:
        p_first[:, :, -1] = -np.expm1(-o[:, None] * alone[-1].acc * dt)
    raw = -np.expm1(-np.c_[b, o][:, :Y] * dt)       # next ones, before the draw: group, kind
    acc = np.array([m.acc for m in alone])

    k = np.array([m.k for m in alone]).ravel()
    tot = -np.expm1(-(k + a) * dt)
    off, adv = k / (k + a) * tot, a / (k + a) * tot
    stay = 1 - off - adv
    NK = Y * N_CLASS
    span = [slice(y * N_CLASS, (y + 1) * N_CLASS) for y in range(Y)]
    w1 = [m.w for m in alone]
    fl1 = np.array([m.flash for m in alone])
    ext1 = fl1 * np.array([m.p_ext for m in alone])
    B1 = np.array([m.bp for m in alone]).ravel()
    B2 = np.array([[m.bp for m in row] for row in beside])          # kind held, kind, class
    G1 = np.array([m.g for m in alone]).transpose(1, 0, 2).reshape(len(XC), NK)
    G2 = np.array([[m.g for m in row] for row in beside]).transpose(2, 0, 1, 3).reshape(len(XC), Y, NK)
    donor_of = np.repeat(np.arange(Y), N_CLASS)

    L = 2 + D                                       # 0 not extended, 1 extended, 2 + d extended but not on d
    F, Q = np.zeros((L, G, n_a)), np.zeros((L, G, n_a))         # Q: phases of the cells that hold, per group
    H = np.zeros((L, G, NK, n_d))
    S = np.zeros((L, G, Y, n_d, NK, n_d))
    F[0, 0, 0] = 1.0

    survive = np.exp(-p["r_stop"] * dt) if p["r_stop"] > 0 else 1.0
    r_back = -np.expm1(-p["r_jump2"] * dt)
    r_out = -np.expm1(-jump1_rate(p, np.arange(n_t) * dt) * dt)
    first, ext_all, dlc = np.zeros((D, n_t)), np.zeros(n_t), np.zeros((D, n_t))
    n_rec = n_t // every + 1
    cap, occ = np.zeros((D, len(XC), n_rec)), np.zeros((G, n_rec))

    def cohorts(x):
        return np.stack([x[:, :, s].sum(2) for s in span], 2)   # L G Y steps

    h_stay, h_adv = stay[None, None, :, None], adv[None, None, :, None]
    h_off = off[None, None, :, None]
    s_stay, s_adv = stay[None, None, None, None, :, None], adv[None, None, None, None, :, None]

    for it in range(n_t):
        # fates. The oldest stays, moves on or leaves; the cloud does the same on its own, and goes with its oldest
        M = cohorts(H)
        lost = cohorts(H * h_off)
        moved = cohorts(H * h_adv)
        f_lost, f_moved = lost / np.maximum(M, EPS), moved / np.maximum(M, EPS)
        done = S[..., -1] * adv
        cloud = S.sum((4, 5))
        f_done = done.sum(4) / np.maximum(M, EPS)
        has_next = -np.expm1(-cloud / np.maximum(M, EPS))       # the oldest left: is there a next one
        next_ = S * (lost * has_next / np.maximum(cloud, EPS))[..., None, None]
        S2 = S * s_stay
        S2[..., 1:] += S[..., :-1] * s_adv
        S2 -= next_
        H2 = H * h_stay
        H2[:, :, :, 1:] += H[:, :, :, :-1] * h_adv
        H2 += next_.sum((2, 3))
        # an extension in the cloud empties the cell: count the cells it takes, each once
        taken = cohorts(H2) * np.clip(f_done, 0, 1)
        by_kind = done * (taken / np.maximum(done.sum(4), EPS))[..., None]
        ext = np.zeros((L, Y))
        for y, s in enumerate(span):
            ext[:, y] = moved[:, :, y, -1].sum(1) + by_kind[:, :, :, :, s].sum((1, 2, 3, 4))
            H2[:, :, s] *= np.clip(1 - f_done[:, :, y], 0, 1)[:, :, None, :]
        freed = (lost * (1 - has_next)).sum((2, 3))
        follow = S2 * f_moved[..., None, None]
        S2 *= np.clip(1 - f_lost - f_moved - f_done, 0, 1)[..., None, None]
        S2[:, :, :, 1:] += follow[:, :, :, :-1]
        H, S = H2, S2
        held = Q.sum(2)
        F += freed[:, :, None] * Q / np.maximum(held, EPS)[:, :, None]
        Q *= (H.sum((2, 3)) / np.maximum(held, EPS))[:, :, None]

        # jumps, the visits go on
        out = F[:, 0] * r_out[it]
        F[:, 0] -= out
        back = F[:, 1:].sum(2) * r_back
        F[:, 1:] *= 1 - r_back
        for x in (F, Q):
            older = x * age
            x -= older
            x[:, :, 1:] += older[:, :, :-1]
        F[:, :, 0] += out.sum(1, keepdims=True) * landing
        F[:, 0, 0] += back.sum(1)

        # first D-loops. A flash one leaves the cell as it was
        born = F[:, :, :, None] * p_first
        rate1 = born.sum(2)
        taken = (born * (1 - fl1)).sum(3)
        F -= taken
        Q += taken
        for y, s in enumerate(span):
            H[:, :, s, 0] += rate1[:, :, y, None] * w1[y]
        ext_fl = (rate1 * ext1).sum(1)

        # next D-loops, in the cloud of the cohort. Next to a donor at the next rate, else the first rate at the age of the visit
        M = cohorts(H)
        n_held = S.sum((4, 5)) / np.maximum(M, EPS)
        late = (Q[:, :, :, None] * p_first).sum(2) / np.maximum(Q.sum(2, keepdims=True), EPS) / np.maximum(acc, EPS)
        rate2 = np.zeros((L, Y, Y))
        for y in range(Y):
            for z in range(Y):
                m = beside[y][z]
                if m.acc == 0:
                    continue
                r = raw[None, :, z] if y < D else late[:, :, z]
                bh = M[:, :, y] * r[:, :, None] * m.acc ** (1 + n_held[:, :, y])
                S[:, :, y, :, span[z], 0] += bh[:, :, :, None] * m.w
                rate2[:, y, z] = bh.sum((1, 2))
                ext_fl[:, z] += rate2[:, y, z] * m.flash * m.p_ext

        # flash extensions take the cell from wherever it is
        ext += ext_fl
        keep = 1 - np.minimum(ext_fl.sum(1) / np.maximum(F.sum((1, 2)) + H.sum((1, 2, 3)), EPS), 1.0)
        F *= keep[:, None, None]
        Q *= keep[:, None, None]
        H *= keep[:, None, None, None]
        S *= keep[:, None, None, None, None, None]

        # record: live cells only, layers 0 and 1
        flash_1 = rate1[:2].sum((0, 1))
        flash_2 = rate2[:2].sum(0)
        for d in range(D):
            on = donor_of == d
            flash_bp = flash_1[d] * fl1[d] * alone[d].bp_t + sum(flash_2[y, d] * beside[y][d].flash * beside[y][d].bp_t for y in range(Y))
            dlc[d, it] = (H[:2].sum((0, 1, 3)) @ (B1 * on)).sum() + (S[:2].sum((0, 1, 3, 5))[:, on] * B2[:, d]).sum() + flash_bp / dt
        if it % every == 0:
            k_rec = it // every
            live, n_c, m_c = H[:2].sum(0), S[:2].sum(0), np.maximum(M[:2].sum(0), EPS)
            for x in range(len(XC)):
                for d in range(D):
                    # no crosslink on d: neither in the oldest if it is on d, nor in its cloud, a Poisson number of D-loops
                    c = 0.0
                    for y in range(Y):
                        lam = (n_c[:, y, :, span[d], :].sum(3) * (1 - G2[x, y, span[d]])).sum(2) / m_c[:, y]
                        spared = np.exp(-lam)[:, None, :] * (G1[x, span[y]][None, :, None] if y == d else 1.0)
                        c += (live[:, span[y]] * (1 - spared)).sum()
                    fl = flash_1[d] * fl1[d] * alone[d].cap_t[x] + sum(flash_2[y, d] * beside[y][d].flash * beside[y][d].cap_t[x] for y in range(Y))
                    cap[d, x, k_rec] = c + fl / dt
            occ[:, k_rec] = F[:2].sum((0, 2)) + live.sum((1, 2))

        # extensions: empty filament back at the DSB. The stop clock runs from the first one
        all_ = ext.sum(1)
        ext_all[it] = all_[0] + all_[1]
        F[1, 0, 0] += all_[0] + all_[1]
        for d in range(D):
            layer = 2 + d
            first[d, it] = ext[0, d] + ext[layer, d]
            F[layer, 0, 0] += all_[0] - ext[0, d] + all_[layer] - ext[layer, d]
        for x in (F, Q, H, S):
            x[1:] *= survive

    onset = onset_law(p, n_t, dt)
    fold = lambda x: np.convolve(onset, x)[:n_t]
    idx = np.arange(n_rec - 1) * every
    onset_rec = onset_law(p, n_rec, every * dt)
    fold_rec = lambda x: np.convolve(onset_rec, x)[:n_rec]
    last = lambda x: np.r_[x, x[-1]]
    return Curves(np.array([last(fold(np.cumsum(x))[idx]) for x in first]), np.array([last(fold(x)[idx]) for x in dlc]),
                  np.apply_along_axis(fold_rec, 2, cap), last(fold(np.cumsum(ext_all))[idx]),
                  np.apply_along_axis(fold_rec, 1, occ), group, every * dt)
