"""The association table: every (filament site, genomic locus) pair whose k-mer matches.

Built once per run from the kmerus, shared by every cell (~9 MB), read by kon
(engine/events.py). The pairs are laid out contiguously BY HI-C BIN of their locus, so
that the pairs of one bin are one slice: drawing a pair inside a bin is a single uniform index.
"""

from __future__ import annotations

import numpy as np

import sherpa.kmerization as km
import sherpa.model.donor as dn


class PairTable:
    """Parallel arrays, one entry per pair, grouped by bin:

        site[p], pos[p], strand[p]   filament site, locus start and strand of pair p
        donor[p]                     id of the donor the locus lies in, -1 if none
        bin_ptr[b]:bin_ptr[b + 1]    the slice of the pairs of bin b
        bin_pairs[b]                 how many they are (float, for the bin weighting)
    """

    __slots__ = ("site", "pos", "strand", "donor", "bin_ptr", "bin_pairs")

    def __init__(self) -> None:
        """An empty table, before `build`."""
        self.site: np.ndarray = np.zeros(0, np.uint16)
        self.pos: np.ndarray = np.zeros(0, np.int32)
        self.strand: np.ndarray = np.zeros(0, np.uint8)
        self.donor: np.ndarray = np.zeros(0, np.int8)
        self.bin_ptr: np.ndarray = np.zeros(1, np.int64)
        self.bin_pairs: np.ndarray = np.zeros(0)

    @classmethod
    def build(cls, kmerus: "km.Kmerus", sequence: str, ksize: int, n_bins: int,
              name: str) -> "PairTable":
        """Gather the genomic occurrences of every k-mer site of the filament `sequence`.

        `occ_bin` of the kmerus is already the column shared by the Hi-C map and
        genome.bins_names, the index the runtime speaks in.
        """
        if len(kmerus.bin_chr) != n_bins:
            raise ValueError(
                f"kmerus has {len(kmerus.bin_chr)} bins but the Hi-C map has "
                f"{n_bins}: the two must share one bin indexing."
            )
        if kmerus.ksize != ksize:
            raise ValueError(f"kmerus is k={kmerus.ksize}, filament {name!r} k={ksize}")

        # (site, occurrence row), by site then genome order. Only the rows of
        # the filament's k-mers are read from the memory-mapped columns.
        site_of, row = kmerus.pairs(sequence)
        if row.size == 0:
            raise ValueError(
                f"No genomic occurrence for any {ksize}-mer of filament "
                f"{name!r}: the kmerus does not match this sequence."
            )
        pair_bin = np.asarray(kmerus.occ_bin[row], dtype=np.int64)

        # A locus whose bin is absent from the cooler (-1) is DROPPED: with no
        # Hi-C row it has no contact weight, so the sampler could never score it.
        keep = pair_bin >= 0
        pair_bin, site_of, row = pair_bin[keep], site_of[keep], row[keep]

        # Group by bin so a bin's pairs form one contiguous slice. Stable sort,
        # purely so the layout is reproducible run to run.
        order = np.argsort(pair_bin, kind="stable")
        pair_bin = pair_bin[order]
        site_of = site_of[order]
        row = row[order]

        table = cls()
        table.site = site_of.astype(np.uint16 if len(sequence) <= 0xFFFF else np.uint32)
        table.pos = np.array(kmerus.occ_pos[row], np.int32)
        table.strand = np.array(kmerus.occ_strand[row], np.uint8)

        counts = np.bincount(pair_bin, minlength=n_bins)
        table.bin_ptr = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
        table.bin_pairs = counts.astype(np.float64)
        return table

    def bind_donors(self, donors: list[dn.Donor], bins_names: list[str]) -> None:
        """Which donor each pair lands in, once.

        Whether a locus belongs to a donor depends only on the pair (chromosome and bin of
        its locus, strand, start), so it is read here for all pairs rather than at every
        association. The first matching donor in list order wins.
        """
        counts = np.diff(self.bin_ptr)
        pair_bin = np.repeat(np.arange(len(counts)), counts)
        bin_chr = np.array([int(b[:b.index(":")]) for b in bins_names], dtype=np.int64)
        bin_start = np.array([int(b[b.index(":") + 1:]) for b in bins_names], dtype=np.int64)
        chrom = bin_chr[pair_bin]
        start = bin_start[pair_bin]

        if len(donors) > 127:
            raise ValueError(f"{len(donors)} donors: the pair table stores donor ids on int8.")
        donor_of = np.full(len(self.pos), -1, dtype=np.int8)
        for donor in donors:
            hit = ((donor_of < 0) & (chrom == donor.chr) & (self.strand == donor.strand)
                   & np.isin(start, donor.bins) & (self.pos >= donor.start)
                   & (self.pos <= donor.end))
            donor_of[hit] = donor.id
        self.donor = donor_of
