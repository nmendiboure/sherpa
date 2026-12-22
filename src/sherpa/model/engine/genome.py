"""The filament and the genome, base by base."""

from typing import NamedTuple

import numpy as np

from sherpa.model.engine.compiler import inline


class Sequences(NamedTuple):
    """Bases are bytes (ord("a"), ...). Shared by every cell, never modified."""
    filament: np.ndarray     # 5' -> 3', the DSB is at the end
    bases: np.ndarray        # every chromosome and strand, end to end
    offset: np.ndarray       # [seq] -> start in `bases`, length


@inline
def facing(seqs, seq, donor_start, s):
    """A joint pairs its nt `s` with nt `donor_start` of sequence `seq`. Its nt q then faces
    bases[q + facing]."""
    return seqs.offset[seq, 0] + donor_start - s


@inline
def donor_left(seqs, seq, donor_pos):
    """How many nt the sequence `seq` still has 3' of `donor_pos`."""
    return seqs.offset[seq, 1] - 1 - donor_pos
