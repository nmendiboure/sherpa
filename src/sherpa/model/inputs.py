"""What every cell of a run shares, as the engine reads it: the sequences, the Hi-C map, and the
(filament site, genomic locus) pairs that kon draws from. Built once per run by make_inputs.
"""

import numpy as np

from sherpa.kmerization import Kmerus
from sherpa.model.donor import Donor
from sherpa.model.engine.cell import Inputs
from sherpa.model.engine.contacts import Contacts
from sherpa.model.engine.genome import Sequences
from sherpa.model.engine.pairs import Pairs
from sherpa.model.filament import Filament
from sherpa.model.genome import Genome


def fill_zeros(hic: np.ndarray, epsilon: float) -> np.ndarray:
    """A copy of the Hi-C map where a contact of 0 becomes `epsilon` times the one expected from
    the coverage of its two bins. A bin is then never out of reach for lack of reads, and a bin
    without any read stays at 0."""
    hic = np.array(hic, np.float64)
    coverage = hic.sum(axis=1)
    if epsilon > 0.0 and coverage.sum() > 0.0:
        expected = np.outer(coverage, coverage) / coverage.sum()
        zero = hic == 0
        hic[zero] = epsilon * expected[zero]
    return hic


def make_pairs(kmerus: Kmerus, sequence: str, genome: Genome, donors: list[Donor]) -> Pairs:
    """Every (site, locus) whose k-mers match, grouped by the Hi-C bin of the locus."""
    site, row = kmerus.pairs(sequence)
    if row.size == 0:
        raise ValueError("no k-mer of the filament is in the genome")
    bin_ = np.asarray(kmerus.occ_bin[row], np.int64)
    order = np.argsort(bin_, kind="stable")
    order = order[bin_[order] >= 0]             # -1: outside of the Hi-C map, so without contact
    site, row, bin_ = site[order], row[order], bin_[order]

    chr_ = np.asarray(kmerus.bin_chr)[bin_]
    strand = np.asarray(kmerus.occ_strand[row])
    pos = np.array(kmerus.occ_pos[row], np.int32)
    seq = np.full(len(pos), -1, np.int16)
    for (c, s), seq_row in genome.seq_row.items():
        seq[(chr_ == c) & (strand == s)] = seq_row
    donor = np.full(len(pos), -1, np.int8)
    for d in reversed(donors):                  # where two donors overlap, the first one wins
        donor[(chr_ == d.chr) & (strand == d.strand) & (pos >= d.start) & (pos <= d.end)] = d.id

    n_per_bin = np.bincount(bin_, minlength=len(kmerus.bin_chr))
    return Pairs(site=site.astype(np.uint16 if len(sequence) <= 0xFFFF else np.uint32), pos=pos,
                 seq=seq, donor=donor,
                 bin_ptr=np.concatenate(([0], np.cumsum(n_per_bin, dtype=np.int64))))


def make_inputs(filament: Filament, kmerus: Kmerus, genome: Genome, donors: list[Donor],
                hic_epsilon: float) -> Inputs:
    pairs = make_pairs(kmerus, filament.sequence, genome, donors)
    return Inputs(
        # np.array: a copy that may be written. A read-only array is another type for numba, and
        # loses this status on its way to a worker that is not forked: it would compile again.
        seqs=Sequences(filament=np.array(bytearray(filament.sequence.encode()), np.uint8),
                       bases=genome.bases, offset=genome.offset),
        pairs=pairs,
        contacts=Contacts(hic=fill_zeros(kmerus.hic, hic_epsilon),
                          n_pairs=np.diff(pairs.bin_ptr).astype(np.float64),
                          landing=np.flatnonzero(np.any(kmerus.hic != 0, axis=0))))
