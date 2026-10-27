"""
The kmerus cache must hold, k-mer by k-mer, the same occurrences as the SHERPA kmerus
(same rows, same order), and pairs() must give the pair table of Filament._build_pair_table
before the Hi-C bins drop anything.
"""

from os.path import exists

import numpy as np
import pytest

import sherpa.classic.classes.filament as fl
import sherpa.classic.classes.genome as gn
import sherpa.classic.kmerization as km
from sherpa.reduced import cache
from sherpa.reduced.kmerus import build as kb
from sherpa.reduced.kmerus.store import Kmerus, encode

K = 6


def _kmerus(fasta, k, root):
    meta = kb.describe(fasta, k)
    out = str(root / "kmerus" / meta["key"])
    cols, stats = kb.build(fasta, k)
    cache.save(out, cols, dict(meta, stats=stats))
    return Kmerus(out)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("kmerus")
    rng = np.random.default_rng(3)
    chroms = {i: "".join(rng.choice(list("acgt"), n)) for i, n in ((1, 3000), (2, 5000))}
    chroms[2] = chroms[2][:100] + "nnnn" + chroms[2][104:]      # k-mers over n are skipped
    fasta = d / "gen.fa"
    fasta.write_text("".join(f">chr{i}\n{s}\n" for i, s in chroms.items()))
    return {"fasta": str(fasta), "kmerus": _kmerus(str(fasta), K, d), "dir": d}


def _rows(kmerus, kmer):
    row, pos = kmerus.locate(np.asarray(kmerus.occurrences(kmer), dtype=np.int64))
    return np.column_stack([kmerus.seq_chrom[row], kmerus.seq_strand[row], pos]).astype(np.int64)


def test_encode_is_alphabetical():
    kmers = km.generate_kmers(3)
    codes = np.array([encode(k, 3)[0] for k in kmers])
    assert np.array_equal(codes, np.arange(64))
    assert encode("acnga", 2).tolist() == [1, -1, -1, 8]


def test_same_occurrences_as_sherpa(data):
    kmerus = data["kmerus"]
    genome = gn.Genome(fasta_path=data["fasta"], binsize=500, split_chr_in_bin=True)
    kmers = km.generate_kmers(K)
    occ, _ = km.index_and_count_all_kmers(km.index_genome_kmers(genome, K), kmers, K, 500,
                                          genome, genome.bins_names, show_progress=False)
    for kmer in kmers:
        assert np.array_equal(_rows(kmerus, kmer), occ[kmer][:, :3].astype(np.int64)), kmer


def test_pairs_match_a_plain_loop(data):
    kmerus = data["kmerus"]
    seq = kmerus.sequence(1, 0)[200:600].tobytes().decode() + "acgtn" + "ttagcacgt"
    site, g = kmerus.pairs(seq)
    ref_site, ref_g = [], []
    for s in range(len(seq) - K + 1):
        if "n" in seq[s:s + K]:
            continue
        hits = kmerus.occurrences(seq[s:s + K])
        ref_site += [s] * len(hits)
        ref_g += list(hits)
    assert np.array_equal(site, ref_site)
    assert np.array_equal(g, ref_g)


def test_cache_is_reused_and_checked(data):
    kmerus = data["kmerus"]
    meta = kb.describe(data["fasta"], K)
    assert meta["id"] == kmerus.id
    assert cache.is_built(kmerus.path, meta)
    assert not cache.is_built(kmerus.path, kb.describe(data["fasta"], K + 1))

    class Other(Kmerus):
        VERSION = Kmerus.VERSION + 1
    with pytest.raises(ValueError):
        Other(kmerus.path)


# --- real data, skipped when the files are not on this machine ---

INPUTS = "/home/adminico/Documents/projects-data/sherpa/inputs"
FASTA = f"{INPUTS}/genomes/S288c-Lys2.fa"
NPZ = f"{INPUTS}/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw.npz"
SEQS = f"{INPUTS}/filaments-sequences.yaml"


@pytest.mark.skipif(not (exists(FASTA) and exists(NPZ)), reason="real inputs not here")
def test_real_ly_pair_table(tmp_path):
    import yaml
    with open(SEQS) as fh:
        seq = yaml.safe_load(fh)["LY"].lower()
    kmerus = _kmerus(FASTA, 8, tmp_path)
    npz = np.load(NPZ, allow_pickle=True)

    site, g = kmerus.pairs(seq)
    row, pos = kmerus.locate(g)
    chrom, strand = kmerus.seq_chrom[row].astype(np.int64), kmerus.seq_strand[row].astype(np.int64)

    f = fl.Filament("LY", seq, 8, kmer_spacing=1, n_timepoints=1, capture_every=1)
    f._n_bins = len(npz["chr_bins"])
    f._build_pair_table(npz)
    sherpa = {(int(a), int(b), int(c)) for a, b, c in zip(f._pair_site, f._pair_strand, f._pair_pos)}
    mine = set(zip(site.tolist(), strand.tolist(), pos.tolist()))

    # SHERPA only drops loci whose Hi-C bin is missing from the cooler
    assert sherpa <= mine
    dropped = mine - sherpa
    extra = np.array([t in dropped for t in zip(site.tolist(), strand.tolist(), pos.tolist())])
    size = kmerus.seq_size[row]
    watson = np.where(strand == 0, pos, size - pos - 8)
    bins = {str(b) for b in npz["chr_bins"]}
    for c, w in zip(chrom[extra], watson[extra]):
        assert f"{c}:{w // 5000 * 5000}" not in bins
