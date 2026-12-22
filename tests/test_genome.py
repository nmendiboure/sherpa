"""Genome and donors: where the sequences lie, which bins hold a donor."""

import numpy as np
import pytest

import sherpa.kmerization as km
import sherpa.model.genome as gn
from conftest import BIN_SIZE, CHR_SIZE, DONOR_CHR, DONOR_START
from sherpa.model.donor import make_donor
from sherpa.model.pairs import PairTable

COMPLEMENT = bytes.maketrans(b"acgt", b"tgca")


@pytest.fixture(scope="module")
def genome(tiny_genome):
    bins = [f"{c}:{b}" for c in (1, 2, 3) for b in range(0, CHR_SIZE, BIN_SIZE)]
    return gn.Genome(tiny_genome["fasta"], BIN_SIZE, chr_bins=bins)


def test_bases_holds_every_chromosome_on_both_strands(genome, tiny_genome):
    for chr_, seq in tiny_genome["chroms"].items():
        forward = seq.lower().encode()
        for strand, expected in ((0, forward), (1, forward.translate(COMPLEMENT)[::-1])):
            start, length = genome.offset[genome.seq_row[chr_, strand]]
            assert genome.bases[start:start + length].tobytes() == expected
            assert genome.chr_sequences_bytes[chr_][strand] == expected


def test_intra_bins_are_those_of_the_broken_chromosome(genome):
    genome.set_intra_bins(genome.bins_to_idx["2:10000"])
    assert [genome.bins_names[i] for i in genome.intra_bins_idx] == [
        f"2:{b}" for b in range(0, CHR_SIZE, BIN_SIZE)]


@pytest.mark.parametrize("strand, start, end, bins", [
    (0, 9_000, 9_300, [5_000]),
    (0, 9_900, 10_200, [5_000, 10_000]),
    (1, 9_900, 10_200, [15_000, 20_000]),      # mirrored: 30000 - 10200 - 8, 30000 - 9900 - 8
    (0, 4_000, 16_000, [0, 5_000, 10_000, 15_000]),
])
def test_bins_of_a_donor(genome, strand, start, end, bins):
    conf = {"name": "D", "chr": 2, "strand": strand, "start": start, "end": end}
    donor = make_donor(3, conf, genome, ksize=8)
    assert (donor.id, donor.bins, donor.bins_str) == (3, bins, [f"2:{b}" for b in bins])


@pytest.mark.parametrize("strand", [0, 1])
def test_a_long_donor_keeps_its_middle(genome, tiny_genome, strand):
    """Every pair between its two ends is on the donor, however many bins it covers."""
    kmerus = km.Kmerus(tiny_genome["kmerus"])
    pairs = PairTable.build(kmerus, tiny_genome["filament"], 8, len(genome.bins_names), "TINY")
    conf = {"name": "D", "chr": 2, "strand": strand, "start": 4_000, "end": 16_000}
    pairs.bind_donors([make_donor(0, conf, genome, ksize=8)], genome.bins_names)

    chrom = np.repeat(kmerus.bin_chr, np.diff(pairs.bin_ptr))
    inside = (chrom == 2) & (pairs.strand == strand) & (pairs.pos >= 4_000) & (pairs.pos <= 16_000)
    assert inside.any()
    np.testing.assert_array_equal(pairs.donor, np.where(inside, 0, -1))


def test_the_donor_of_the_tiny_genome_is_the_filament(genome, tiny_genome):
    start = genome.offset[genome.seq_row[DONOR_CHR, 0], 0] + DONOR_START
    filament = tiny_genome["filament"].lower().encode()
    assert np.array_equal(genome.bases[start:start + len(filament)], np.frombuffer(filament, np.uint8))
