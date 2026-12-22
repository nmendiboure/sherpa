"""What happens to a cell during one step, in the order of the loop (loop.py).

Each function changes the cell and writes what it did in `records` (curves) and `count`.
"""

import numpy as np

from sherpa.model.engine import dloop as dl
from sherpa.model.engine import fragment as fr
from sherpa.model.engine import pool as pl
from sherpa.model.engine import sites as st
from sherpa.model.engine.compiler import inline
from sherpa.model.engine.contacts import look_from, pick_bin
from sherpa.model.engine.records import track_dloop, track_fragment

# kon draws a site again when it is taken, ~3.5 times on average. A safety net, never reached.
KON_MAX_TRIES = 128


@inline
def lose_fragment(cell, params, records, s, t):
    """Fragment s leaves the filament, whatever the reason."""
    f = cell.fragments.rows[s]
    records.n_fragments[t] -= 1
    track_fragment(records, t, f.donor, -fr.length(s, f))
    fr.unbind(cell.fragments, cell.sites, params, s)


@inline
def lose_dloop(cell, params, records, i, t):
    """D-loop i leaves the filament, whatever the reason."""
    d = cell.dloops.rows[i]
    track_dloop(records, t, d.donor, -dl.length(d))
    dl.dissolve(cell.dloops, cell.sites, params, i)


# --- Resection ------------------------------------------------------------------------------

@inline
def front_at(cell, params, t):
    """Resection exposes the filament from its 3' end, at constant speed since the cut."""
    return len(cell.sites.starts) - int(params.resected * (t - cell.t_cut))


@inline
def resect(cell, params, t):
    if cell.sites.front[0] > 0:
        st.advance_front(cell.sites, front_at(cell, params, t))


# --- Mobility -------------------------------------------------------------------------------

@inline
def p_jump1(cell, params, t):
    """Leaving the DSB bin gets easier as resection goes on: a Hill function of the time since
    the cut, of exponent 2 (with 1, the filament would never be confined)."""
    x = (t - cell.t_cut) ** 2
    rate = params.k_jump1_max * x / (params.tau_open ** 2 + x)
    return -np.expm1(-rate * params.dt)


@inline
def jump(cell, inputs, params, records, count, t):
    """The filament leaves the DSB bin for any bin of the genome, or comes back to it."""
    if params.anchor and cell.dloops.live.n[0] > 0:
        return
    at_dsb = cell.bin[0] == params.dsb_bin
    if np.random.random() >= (p_jump1(cell, params, t) if at_dsb else params.p_jump2):
        return

    landing = inputs.contacts.landing
    cell.bin[0] = landing[np.random.randint(0, len(landing))] if at_dsb else params.dsb_bin
    look_from(inputs.contacts, cell.bin[0], cell.weights)

    if params.drop_frags:
        live = cell.fragments.live
        for i in range(live.n[0] - 1, -1, -1):          # backwards: see pool.discard
            lose_fragment(cell, params, records, live.keys[i], t)
    if params.drop_dloops:                              # counted as reversals
        live = cell.dloops.live
        for i in range(live.n[0] - 1, -1, -1):
            cell.dloops.rows[live.keys[i]].t_off = t
            count.n_koff2 += 1
            lose_dloop(cell, params, records, live.keys[i], t)


# --- Growth ---------------------------------------------------------------------------------

@inline
def grow_fragments(cell, inputs, params, records, count, t):
    """Rad51 is fast: every fragment born at the last step jumps to its wall."""
    growing = cell.fragments.growing
    for i in range(growing.n[0] - 1, -1, -1):
        s = growing.keys[i]
        gained = fr.grow(cell.fragments, cell.sites, inputs.seqs, params, cell.rdh54, s)
        if gained > 0:
            track_fragment(records, t, cell.fragments.rows[s].donor, gained)
            count.n_kext += 1


# --- Draws: what will happen at this step, one fate at most per joint -------------------------

@inline
def draw_n_kon(cell, params):
    """How many fragments will be born: one try per free slot."""
    n_slots = cell.sites.n_free[0] // (params.ksize + params.spacing)
    return np.random.binomial(n_slots, params.p_on) if n_slots > 0 else 0


@inline
def draw_fragment_fates(cell, params):
    """koff1 or kdloop, each fragment with its own p_off and p_any.

    One draw per fragment would be ~100 draws for ~1 event. Same law, faster: draw how many are
    candidates with the largest probability, p_frag_max, then which ones, then compare each to
    its own probabilities."""
    live, rows, draws = cell.fragments.live, cell.fragments.rows, cell.draws
    draws.n_koff1[0] = draws.n_kdloop[0] = 0
    if live.n[0] == 0:
        return
    n = np.random.binomial(live.n[0], params.p_frag_max)
    for i in range(pl.sample(live, n, draws.candidates)):
        s = draws.candidates[i]
        u = np.random.random() * params.p_frag_max
        if u < rows[s].p_off:
            draws.koff1[draws.n_koff1[0]] = s
            draws.n_koff1[0] += 1
        elif u < rows[s].p_any:
            draws.kdloop[draws.n_kdloop[0]] = s
            draws.n_kdloop[0] += 1


@inline
def draw_dloop_fates(cell):
    """koff2, or the next step (kclip or kdext)."""
    live = cell.dloops.live
    for i in range(live.n[0]):
        d = cell.dloops.rows[live.keys[i]]
        u = np.random.random()
        d.fate = dl.REVERSE if u < d.p_off else dl.ADVANCE if u < d.p_any else dl.STAY


# --- The events drawn -----------------------------------------------------------------------

@inline
def kon(cell, inputs, params, records, count, n_kon, t):
    """n_kon fragments are born, each from a pair drawn in proportion to the contact of its bin:

      1. a bin, by contact x number of pairs;
      2. a pair of this bin, all equal;
      3. again if its site is taken.
    """
    if cell.weights[-1] <= 0.0:
        return
    pairs = inputs.pairs
    for _ in range(n_kon):
        for _ in range(KON_MAX_TRIES):
            b = pick_bin(cell.weights)
            first = pairs.bin_ptr[b]
            pair = first + int(np.random.random() * (pairs.bin_ptr[b + 1] - first))
            if cell.sites.covers[pairs.site[pair]] == 0:
                s = fr.bind(cell.fragments, cell.sites, pairs, params, pair, b, t)
                records.n_fragments[t] += 1
                track_fragment(records, t, cell.fragments.rows[s].donor, params.ksize)
                count.n_kon += 1
                break


@inline
def kdloop(cell, inputs, params, records, count, t):
    """The fragments drawn become D-loops: Rad54 opens the donor in 5' as far as it can, and
    removes the other fragments on its way. Returns False if the table of D-loops is full."""
    fragments, dloops, live = cell.fragments, cell.dloops, cell.fragments.live
    for k in range(cell.draws.n_kdloop[0]):
        s = cell.draws.kdloop[k]
        if not pl.contains(live, s):                    # removed by the previous D-loop
            continue
        f = fragments.rows[s]
        start, n_mm = dl.span(dloops, cell.sites, inputs.seqs, params, cell.rdh54, s, f)
        size = f.end - start + 1
        if size - n_mm < params.l_commit:
            continue
        if dloops.n[0] == len(dloops.rows):
            return False

        for i in range(live.n[0] - 1, -1, -1):          # s is one of them
            other = live.keys[i]
            if other <= f.end and fragments.rows[other].end >= start:
                lose_fragment(cell, params, records, other, t)
        dl.invade(dloops, cell.sites, inputs.seqs, params, s, f, start, n_mm, t)
        track_dloop(records, t, f.donor, size)
        count.n_kdloop += 1
    return True


@inline
def koff1(cell, params, records, count, t):
    """The fragments drawn fall off, unless a D-loop has just removed them."""
    for k in range(cell.draws.n_koff1[0]):
        s = cell.draws.koff1[k]
        if pl.contains(cell.fragments.live, s):
            lose_fragment(cell, params, records, s, t)
            count.n_koff1 += 1


@inline
def dloop_events(cell, params, records, count, t):
    """koff2, kclip or kdext, as drawn. The D-loops formed at this step wait for the next one."""
    live = cell.dloops.live
    for k in range(live.n[0] - 1, -1, -1):
        i = live.keys[k]
        d = cell.dloops.rows[i]
        if d.fate == dl.REVERSE:
            d.t_off = t
            count.n_koff2 += 1
            lose_dloop(cell, params, records, i, t)
        elif d.fate == dl.ADVANCE and d.needs_clip:
            dl.clip(d, params, t)
            count.n_kclip += 1
        elif d.fate == dl.ADVANCE:
            d.t_dext = t
            count.n_kdext += 1
            lose_dloop(cell, params, records, i, t)
            # Srs2 strips Rad51 some time after the first extension: the search will stop.
            if count.n_kdext == 1 and params.p_stop > 0.0:
                count.t_stop = t + np.random.geometric(params.p_stop)
