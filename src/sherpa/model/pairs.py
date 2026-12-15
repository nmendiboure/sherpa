"""The association table: every (filament site, genomic locus) pair whose k-mer matches.

Built once per run from the kmerus, shared by every cell (~9 MB), read by kon
(Filament.kmer_sampling). The pairs are laid out contiguously BY HI-C BIN of their locus, so
that the pairs of one bin are one slice: drawing a pair inside a bin is a single uniform index.
"""

from __future__ import annotations

from array import array

import numpy as np

import sherpa.kmerization as km
import sherpa.model.genome as gn


class PairTable:
    """Parallel arrays, one entry per pair, grouped by bin:

        site[p], pos[p], strand[p]   filament site, locus start and strand of pair p
        donor[p]                     id of the donor the locus lies in, -1 if none
        bin_ptr[b]:bin_ptr[b + 1]    the slice of the pairs of bin b
        bin_pairs[b]                 how many they are (float, for the bin weighting)
        bin_n[b]                     the same count as an int (kon reads it per draw)

    The per-pair columns are `array`s and bin_ptr a list, not ndarrays: kon reads single
    elements and wants plain ints back, which ndarray indexing would box.
    """

    __slots__ = ("site", "pos", "strand", "donor", "bin_ptr", "bin_pairs", "bin_n")

    def __init__(self) -> None:
        """An empty table, before `build`."""
        self.site: array = array("I")
        self.pos: array = array("I")
        self.strand: array = array("B")
        self.donor: array = array("b")
        self.bin_ptr: list[int] = [0]
        self.bin_pairs: np.ndarray = np.zeros(0, dtype=np.float64)
        self.bin_n: list[int] = []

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

        pos = np.asarray(kmerus.occ_pos[row])
        strand = np.asarray(kmerus.occ_strand[row])

        table = cls()
        n_sites = len(sequence) - ksize + 1
        table.site = array("H" if n_sites <= 0xFFFF else "I", site_of.tolist())
        table.pos = array("I", pos.tolist())
        table.strand = array("B", strand.tolist())

        counts = np.bincount(pair_bin, minlength=n_bins)
        ptr = np.zeros(n_bins + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        table.bin_ptr = ptr.tolist()
        table.bin_pairs = counts.astype(np.float64)
        table.bin_n = counts.tolist()
        return table

    def bind_donors(self, donors: list[gn.Donor], bins_names: list[str]) -> None:
        """Which donor each pair lands in, once.

        Whether a locus belongs to a donor depends only on the pair (chromosome and bin of
        its locus, strand, start), so it is read here for all pairs rather than at every
        association. The rule is Donor.is_matched's, and the first matching donor in list
        order wins. Call after every donor's set_positions.
        """
        counts = np.diff(np.asarray(self.bin_ptr, dtype=np.int64))
        pair_bin = np.repeat(np.arange(len(counts)), counts)
        bin_chr = np.array([int(b[:b.index(":")]) for b in bins_names], dtype=np.int64)
        bin_start = np.array([int(b[b.index(":") + 1:]) for b in bins_names], dtype=np.int64)
        chrom = bin_chr[pair_bin]
        start = bin_start[pair_bin]
        strand = np.frombuffer(self.strand, dtype=np.uint8)
        pos = np.frombuffer(self.pos, dtype=np.uint32).astype(np.int64)

        if len(donors) > 127:
            raise ValueError(f"{len(donors)} donors: the pair table stores donor ids on int8.")
        donor_of = np.full(len(pos), -1, dtype=np.int8)
        for donor in donors:
            hit = ((donor_of < 0) & (chrom == donor.chr) & (strand == donor.strand)
                   & np.isin(start, donor.bins) & (pos >= donor.start) & (pos <= donor.end))
            donor_of[hit] = donor.id
        self.donor = array("b", donor_of.tobytes())
