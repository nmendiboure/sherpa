"""k-mer encoding and the kmerus index."""

import numpy as np
import pytest

import sherpa.kmerization as km
from conftest import DONOR_CHR, DONOR_START, FILAMENT_SIZE, KSIZE


def test_encode_is_base4_alphabetical():
    assert km.encode("aaa", 3).tolist() == [0]
    assert km.encode("ACGT", 4).tolist() == [0 * 64 + 1 * 16 + 2 * 4 + 3]
    assert km.encode("acgta", 2).tolist() == [1, 6, 11, 12]


def test_encode_marks_non_acgt_kmers():
    assert km.encode("acnga", 2).tolist() == [1, -1, -1, 8]


def test_encode_shorter_than_k_is_empty():
    assert km.encode("ac", 3).size == 0


@pytest.mark.parametrize("name, expected", [("chr5", 5), ("chrV", 5), ("chrXIV", 14),
                                            ("chrIX", 9), ("chr16", 16),
                                            ("chrUn", None)])
def test_chr_id(name, expected):
    assert km.chr_id(name) == expected


@pytest.mark.parametrize("text, bp", [("5000", 5000), ("5000bp", 5000), ("5kb", 5000),
                                      ("1mb", 1_000_000), (20000, 20000)])
def test_parse_binning(text, bp):
    assert km.parse_binning_to_bp(text) == bp


def test_parse_binning_refuses_garbage():
    with pytest.raises(ValueError):
        km.parse_binning_to_bp("5 kilobases")


@pytest.mark.parametrize("bp, label", [(5000, "5kb"), (1_000_000, "1mb"), (1500, "1500bp")])
def test_format_bp_label(bp, label):
    assert km.format_bp_label(bp) == label


def test_kmerus_finds_the_donor_copy(tiny_genome):
    kmerus = km.Kmerus(tiny_genome["kmerus"])
    assert kmerus.ksize == KSIZE
    site, row = kmerus.pairs(tiny_genome["filament"])
    # every site of the filament has at least its own copy in the donor
    assert np.array_equal(np.unique(site), np.arange(FILAMENT_SIZE - KSIZE + 1))
    hit = (kmerus.occ_chr[row] == DONOR_CHR) & (kmerus.occ_strand[row] == 0) \
        & (kmerus.occ_pos[row] == DONOR_START + site)
    assert hit.sum() == FILAMENT_SIZE - KSIZE + 1


def test_kmerus_occurrences_match_the_sequence(tiny_genome):
    kmerus = km.Kmerus(tiny_genome["kmerus"])
    chroms = tiny_genome["chroms"]
    kmer = chroms[1][1234:1234 + KSIZE].lower()
    rows = kmerus.rows(kmer)
    for r in range(rows.start, rows.stop):
        c, st, p = int(kmerus.occ_chr[r]), int(kmerus.occ_strand[r]), int(kmerus.occ_pos[r])
        seq = chroms[c].lower()
        if st == 1:
            seq = seq[::-1].translate(str.maketrans("acgt", "tgca"))
        assert seq[p:p + KSIZE] == kmer
