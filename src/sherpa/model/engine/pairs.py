"""The (filament site, genomic locus) pairs whose k-mer matches: what a fragment is born from."""

from typing import NamedTuple

import numpy as np


class Pairs(NamedTuple):
    """One entry per pair, grouped by Hi-C bin of the locus. Shared by every cell.

    kon reads this table (1.3 million pairs for LY) at random, far beyond the L2 cache: the
    types are the smallest that fit, 9 bytes per pair.
    """
    site: np.ndarray         # uint16   where the k-mer starts on the filament (uint32 past 65 kb)
    pos: np.ndarray          # int32    where it starts on the genome
    seq: np.ndarray          # int16    on which sequence (Genome.seq_row)
    donor: np.ndarray        # int8     in which donor, -1 if none
    bin_ptr: np.ndarray      # the pairs of bin b are bin_ptr[b] ... bin_ptr[b + 1] - 1
