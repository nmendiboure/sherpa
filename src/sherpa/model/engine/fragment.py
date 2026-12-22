"""A fragment: a k-mer paired with a locus of the genome, then lengthened in 3' by Rad51.

    birth (kon)  ->  growth up to its wall  ->  death (koff1), or a D-loop (kdloop)

Fragment s is the one that starts at nt s: its row in the table is its position. Two fragments
never overlap, so each start has at most one fragment.
"""

from typing import NamedTuple

import numpy as np

from sherpa.model.engine import pool as pl
from sherpa.model.engine import sites as st
from sherpa.model.engine.compiler import allocates, inline, struct
from sherpa.model.engine.genome import facing
from sherpa.model.engine.homology import find_wall

FRAGMENT = struct(
    ("t0", np.int32),            # step of birth
    ("end", np.int32),           # last nt covered
    ("n_mm", np.int32),          # tolerated mismatches
    ("wall", np.int32),          # last nt it can reach, -1 until computed
    ("blocker", np.int32),       # start of the neighbour in its way, -1 if none
    # its donor
    ("seq", np.int32),           # chromosome and strand (Genome.seq_row)
    ("donor_start", np.int32),   # the nt that faces s
    ("bin", np.int32),           # Hi-C bin
    ("donor", np.int32),         # donor id, -1 = off-target
    # its fate at each step, for a draw u:
    ("p_off", np.float64),       # u < p_off            it falls off (koff1)
    ("p_any", np.float64),       # p_off <= u < p_any   it becomes a D-loop (kdloop)
)


class Fragments(NamedTuple):
    rows: np.ndarray             # FRAGMENT, one row per nt; only those of `live` mean anything
    live: pl.Pool
    growing: pl.Pool             # not at their wall yet


@allocates
def new_fragments(size):
    """The empty table of a filament of `size` nt."""
    return Fragments(np.zeros(size, FRAGMENT), pl.new_pool(size), pl.new_pool(size))


@inline
def length(s, f):
    return f.end - s + 1


@inline
def set_fates(s, f, params):
    """A tolerated mismatch does not stabilise the fragment: only the matched length counts."""
    matched = length(s, f) - f.n_mm
    f.p_off = params.frag_fates[matched, 0]
    f.p_any = params.frag_fates[matched, 1]


@inline
def bind(fragments, sites, pairs, params, pair, bin_, t):
    """kon: a fragment is born from `pair`, a pair of the Hi-C bin `bin_`. Returns its start.

    The row still holds the previous fragment born here: every field must be set."""
    s = int(pairs.site[pair])
    f = fragments.rows[s]
    f.t0, f.end, f.n_mm, f.wall, f.blocker = t, s + params.ksize - 1, 0, -1, -1
    f.seq, f.donor_start = pairs.seq[pair], pairs.pos[pair]
    f.bin, f.donor = bin_, pairs.donor[pair]
    set_fates(s, f, params)

    pl.add(fragments.live, s)
    pl.add(fragments.growing, s)
    st.cover_joint(sites, s, f.end, params)
    return s


@inline
def grow(fragments, sites, seqs, params, rdh54, s):
    """Lengthen fragment s at once up to its wall, or to the first neighbour in its way.
    Returns the nt gained.

    At its wall it stops growing for good. Behind a neighbour it waits, and starts again
    when the neighbour leaves."""
    f = fragments.rows[s]
    if f.wall < 0:
        f.wall = find_wall(seqs, params, rdh54, s, f.end, f.seq, f.donor_start)
    elif sites.starts[f.blocker]:
        return 0                                # still behind the same neighbour

    old_end, new_end = f.end, f.wall
    f.blocker = -1
    for q in range(old_end + 1, f.wall + 1):
        if sites.starts[q]:
            f.blocker, new_end = q, q - 1
            break
    if f.blocker < 0:
        pl.discard(fragments.growing, s)

    if new_end > old_end:
        shift = facing(seqs, f.seq, f.donor_start, s)
        for q in range(old_end + 1, new_end + 1):
            f.n_mm += seqs.filament[q] != seqs.bases[q + shift]
        f.end = new_end
        set_fates(s, f, params)
        st.lengthen_joint(sites, old_end, new_end, params)
    return new_end - old_end


@inline
def unbind(fragments, sites, params, s):
    """Fragment s leaves the filament: koff1, a D-loop that takes its place, or a jump."""
    pl.discard(fragments.live, s)
    pl.discard(fragments.growing, s)
    st.uncover_joint(sites, s, fragments.rows[s].end, params)
