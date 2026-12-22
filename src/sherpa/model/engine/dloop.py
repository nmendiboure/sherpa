"""A D-loop: a fragment that Rad54 turned into an invaded joint.

    birth (kdloop)  ->  reversal (koff2)
                    ->  [3' flap clipped (kclip)]  ->  extension (kdext)

D-loop i is the i-th formed in the cell. Its row stays after its death: at the end of the cell,
the table is the record of every D-loop.
"""

from typing import NamedTuple

import numpy as np

from sherpa.model.engine import pool as pl
from sherpa.model.engine import sites as st
from sherpa.model.engine.compiler import allocates, inline, struct
from sherpa.model.engine.genome import facing
from sherpa.model.engine.homology import first_homologous, tail_3p

STAY, REVERSE, ADVANCE = 0, 1, 2      # the fates of a D-loop during one step

DLOOP = struct(
    # its history, in steps; -1 = did not happen
    ("t_fragment", np.int32),    # birth of the fragment it comes from
    ("t0", np.int32),            # formation
    ("t_off", np.int32),         # reversal (koff2)
    ("t_clip", np.int32),        # 3' flap clipped (kclip)
    ("t_dext", np.int32),        # extension (kdext)
    # its place on the filament
    ("start", np.int32),
    ("end", np.int32),
    ("n_mm", np.int32),          # tolerated mismatches
    ("tail_3p", np.int32),       # nt 3' of it that cannot pair with this donor
    ("needs_clip", np.int32),    # 1 while this tail must be clipped
    # its donor
    ("seq", np.int32),
    ("bin", np.int32),
    ("donor", np.int32),         # donor id, -1 = off-target
    ("fate", np.int32),          # drawn at each step: STAY, REVERSE or ADVANCE
    # how it is drawn, for a draw u:
    ("p_off", np.float64),       # u < p_off            it reverses (koff2)
    ("p_any", np.float64),       # p_off <= u < p_any   next step: kclip if needs_clip, else kdext
)


class Dloops(NamedTuple):
    rows: np.ndarray             # DLOOP, in order of formation
    live: pl.Pool
    n: np.ndarray                # [0]: how many were formed, dead ones included


@allocates
def new_dloops(rows):
    """No D-loop yet. `rows` is made by the caller, who reads it once the cell is over."""
    return Dloops(rows, pl.new_pool(len(rows)), np.zeros(1, np.int64))


@inline
def length(d):
    return d.end - d.start + 1


@inline
def set_fates(d, params):
    """koff2 competes with the next step. Longer joints reverse less, mismatches help reversal."""
    koff2 = params.koff2[length(d) - d.n_mm] * params.s_mm ** d.n_mm
    k_next = params.k_clip if d.needs_clip else params.k_dext
    total = koff2 + k_next
    d.p_any = -np.expm1(-total * params.dt)
    d.p_off = d.p_any * koff2 / total if total > 0.0 else 0.0


@inline
def room_5p(dloops, sites, rdh54, s, f):
    """How far 5' Rad54 can open the donor from fragment s. It is stopped by an Rdh54, another
    D-loop, the start of the donor or the resection front, not by the other fragments."""
    first = max(sites.front[0], s - f.donor_start, 0)
    i = np.searchsorted(rdh54, f.end, side="right") - 1
    if i >= 0:
        first = max(first, rdh54[i] + 1)
    for i in range(dloops.live.n[0]):
        end = dloops.rows[dloops.live.keys[i]].end
        if end < s:
            first = max(first, end + 1)
    return first


@inline
def span(dloops, sites, seqs, params, rdh54, s, f):
    """The D-loop that fragment s would form: its start and its mismatches. It ends where the
    fragment ends."""
    return first_homologous(seqs, params, f.end, room_5p(dloops, sites, rdh54, s, f),
                            facing(seqs, f.seq, f.donor_start, s))


@inline
def invade(dloops, sites, seqs, params, s, f, start, n_mm, t):
    """kdloop: fragment s becomes the D-loop [start, f.end]. Returns its number.

    The caller has unbound the fragments on its way, and checked that `rows` has room left."""
    i = dloops.n[0]
    d = dloops.rows[i]
    d.t_fragment, d.t0, d.t_off, d.t_clip, d.t_dext = f.t0, t, -1, -1, -1
    d.start, d.end, d.n_mm = start, f.end, n_mm
    d.seq, d.bin, d.donor, d.fate = f.seq, f.bin, f.donor, STAY
    d.tail_3p = tail_3p(seqs, params, s, f.end, f.seq, f.donor_start)
    d.needs_clip = d.tail_3p >= params.l_flap
    set_fates(d, params)

    dloops.n[0] += 1
    pl.add(dloops.live, i)
    st.cover_joint(sites, start, f.end, params)
    return i


@inline
def clip(d, params, t):
    """kclip: the 3' flap is cut, the D-loop can now be extended."""
    d.needs_clip, d.t_clip = 0, t
    set_fates(d, params)


@inline
def dissolve(dloops, sites, params, i):
    """D-loop i leaves the filament, reversed (koff2) or extended (kdext)."""
    d = dloops.rows[i]
    pl.discard(dloops.live, i)
    st.uncover_joint(sites, d.start, d.end, params)
