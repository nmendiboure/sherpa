"""How far a joint can pair with its donor.

One rule everywhere, Rad51's: an isolated mismatch is tolerated, a second one within `mm_gap` nt
of the previous ends the homology. Same results as sherpa/model/homology.py.
"""

import numpy as np

from sherpa.model.engine.compiler import inline
from sherpa.model.engine.genome import donor_left, facing


@inline
def last_homologous(seqs, params, first, stop, shift):
    """Read the filament from `first` to `stop`, 5' -> 3'. Returns the last nt before the
    homology ends (`stop` if it never does). `shift`: see genome.facing."""
    previous = -1
    for q in range(first, stop + 1):
        if seqs.filament[q] != seqs.bases[q + shift]:
            if previous >= 0 and q - previous <= params.mm_gap:
                return q - 1
            previous = q
    return stop


@inline
def first_homologous(seqs, params, last, stop, shift):
    """The same from `last` down to `stop`, 3' -> 5'. Returns the last nt reached and the
    mismatches tolerated on the way."""
    n_mm, previous = 0, -1
    for q in range(last, stop - 1, -1):
        if seqs.filament[q] != seqs.bases[q + shift]:
            if previous >= 0 and previous - q <= params.mm_gap:
                return q + 1, n_mm
            previous = q
            n_mm += 1
    return stop, n_mm


@inline
def find_wall(seqs, params, rdh54, s, end, seq, donor_start):
    """The last nt that the fragment [s, end] can ever reach in 3'. Its four possible walls never
    move: the end of the filament, the end of the donor, the next Rdh54, the homology."""
    wall = min(len(seqs.filament) - 1,
               end + donor_left(seqs, seq, donor_start + end - s))
    if params.rdh54_blocks:
        i = np.searchsorted(rdh54, end + 1)
        if i < len(rdh54):
            wall = min(wall, rdh54[i] - 1)
    return last_homologous(seqs, params, end + 1, wall, facing(seqs, seq, donor_start, s))


@inline
def tail_3p(seqs, params, s, end, seq, donor_start):
    """How many nt of the filament, 3' of `end`, cannot pair with this donor: the flap to clip
    before the extension. 0 if the homology runs to the 3' end.

    Rdh54 and the neighbours do not count: they stop Rad51, not the homology."""
    size = len(seqs.filament)
    stop = min(size - 1, end + donor_left(seqs, seq, donor_start + end - s))
    return size - 1 - last_homologous(seqs, params, end + 1, stop,
                                      facing(seqs, seq, donor_start, s))
