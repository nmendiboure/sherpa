"""
The walls cache must give, pair by pair, what SHERPA itself does:
  - 3': Filament._extension_rad51, run until it stops, without Rdh54 nor obstacles
  - 5': Filament.dloop_formation, without Rdh54, other D-loops nor resection
Small random genome with an insert copied in it, mismatches planted by hand.
"""

from os.path import exists

import numpy as np
import pytest

import sherpa.classic.classes.filament as fl
import sherpa.classic.classes.fragment as fg
import sherpa.classic.classes.genome as gn
import sherpa.classic.classes.kinetics as kn
import sherpa.classic.classes.tracker as tr
from sherpa.reduced import cache
from sherpa.reduced.kmerus import build as kb
from sherpa.reduced.kmerus.store import Kmerus
from sherpa.reduced.walls import build as wb
from sherpa.reduced.walls.store import Walls

K = 8
GAP = 4
COMP = {"a": "t", "c": "g", "g": "c", "t": "a"}


def _mutate(seq, positions):
    s = list(seq)
    for p in positions:
        s[p] = {"a": "c", "c": "g", "g": "t", "t": "a"}[s[p]]
    return "".join(s)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("walls")
    rng = np.random.default_rng(1)
    chroms = {i: "".join(rng.choice(list("acgt"), 4000)) for i in (1, 2)}
    fasta = d / "gen.fa"
    fasta.write_text("".join(f">chr{i}\n{s}\n" for i, s in chroms.items()))

    # filament = chr1 copy (watson) + chr2 copy (crick), with:
    #   isolated mismatches (tolerated), a close pair at 150/152 (wall), and a
    #   close pair at 470/473 inside the crick part
    part1 = chroms[1][1000:1400]
    part2 = "".join(COMP[c] for c in reversed(chroms[2][2000:2250]))
    sequence = _mutate(part1 + part2, [60, 150, 152, 300, 330, 470, 473, 560])

    genome = gn.Genome(fasta_path=str(fasta), binsize=1)
    kmerus = _kmerus(str(fasta), K, d)
    cols, stats = wb.build(kmerus, sequence, GAP, l_min_detail=K)
    return {"cols": cols, "stats": stats, "kmerus": kmerus, "genome": genome,
            "sequence": sequence, "dir": d}


def _kmerus(fasta, k, root):
    meta = kb.describe(fasta, k)
    out = str(root / "kmerus" / meta["key"])
    cols, stats = kb.build(fasta, k)
    cache.save(out, cols, dict(meta, stats=stats))
    return Kmerus(out)


def _fragment(cols, i):
    s, p = int(cols["site"][i]), int(cols["pos"][i])
    f = fg.Fragment(uid=s)
    f.start, f.end, f.size = s, s + K - 1, K
    f.donor_chr, f.donor_strand = int(cols["chrom"][i]), int(cols["strand"][i])
    f.donor_start, f.donor_end = p, p + K - 1
    return f


def _tracker():
    return tr.Tracker(0, "", 0, 1, 1, [], [], [], -1)


def _filament(sequence):
    f = fl.Filament("test", sequence, K, kmer_spacing=1, n_timepoints=1, capture_every=1)
    f.bind_dataset_params(koff1_adj=0.7, l_min=K, rdh54_per_kb=0.0, r_off2=0.002, r_dext=0.2,
                          l_half=25, koff2_ref_nt=250,
                          time_grid=kn.build_time_grid({"n_hours": 1, "dt": 2}))
    return f.spawn_replicate()


def test_planted_walls_are_seen(data):
    # the copies must give long pairs, stopped by the planted close pairs
    cols = data["cols"]
    assert cols["w3"].max() > 100
    assert (cols["stop3"] == fg.EdgeReason.MISMATCH).any()
    assert (cols["stop5"] == wb.STOP5_MISMATCH).any()


def test_3p_wall_matches_extension(data):
    cols, genome, seq = data["cols"], data["genome"], data["sequence"]
    flt = _filament(seq)
    for i in range(len(cols["site"])):
        # one big step, then the same pair in small steps (what the simulation does)
        for step in (10**9, 7):
            f = _fragment(cols, i)
            while True:
                flt._extension_rad51(f, genome, _tracker(), 0, GAP, set(), max_nt=step)
                if f.edge_reason != fg.EdgeReason.NONE:
                    break
            assert f.size - K == cols["w3"][i], i
            assert f.edge_reason == cols["stop3"][i], i
            assert f.n_mismatches == cols["n_mm3"][i], i


def _check_dloop(cols, genome, seq, r, reach):
    # extend the fragment of detail row r by `reach` nt, form the D-loop, compare
    i = cols["detail_idx"][r]
    flt = _filament(seq)
    flt.resection_front = 0
    f = _fragment(cols, i)
    flt._extension_rad51(f, genome, _tracker(), 0, GAP, set(), max_nt=reach)
    flt._add_fragment(f)
    flt._dloop_ready.add(f.uid)
    flt.dloop_formation(f.uid, 0, _tracker(), genome, GAP)

    start = int(cols["site"][i]) - int(cols["w5"][r])
    mm = cols["mm_pos"][cols["mm_ptr"][r]:cols["mm_ptr"][r + 1]]
    n_mm = int(((mm >= start) & (mm <= f.end)).sum())
    if f.end - start + 1 - n_mm < K:
        assert not flt.dloops, i     # too short, dloop_formation gives up
        return
    (dl,) = flt.dloops.values()
    assert dl.start == start, (i, reach)
    assert dl.n_mismatches == n_mm, (i, reach)


def test_5p_wall_matches_dloop_formation(data):
    cols, genome, seq = data["cols"], data["genome"], data["sequence"]
    rng = np.random.default_rng(2)
    for r, i in enumerate(cols["detail_idx"]):
        w3 = int(cols["w3"][i])
        # D-loop formed before the fragment reached its wall: the 5' start must not care
        for reach in {0, w3 // 2, int(rng.integers(0, w3 + 1)), w3}:
            _check_dloop(cols, genome, seq, r, reach)


def test_mismatch_list_agrees_with_3p_count(data):
    cols = data["cols"]
    for r, i in enumerate(cols["detail_idx"]):
        mm = cols["mm_pos"][cols["mm_ptr"][r]:cols["mm_ptr"][r + 1]]
        assert ((mm >= cols["site"][i] + K)).sum() == cols["n_mm3"][i]


def test_long_filament_widens_dtypes(data):
    # past 65535 nt every column bounded by the filament length goes uint32
    rng = np.random.default_rng(4)
    seq = "".join(rng.choice(list("acgt"), 70_000))
    cols, _ = wb.build(data["kmerus"], seq, GAP, l_min_detail=12)
    assert cols["site"].max() > 0xFFFF
    for k in ("site", "w3", "n_mm3", "w5", "mm_pos"):
        assert cols[k].dtype == np.uint32, k


def test_cache_roundtrip(data):
    meta = wb.describe(data["kmerus"], "test", data["sequence"], GAP, K)
    out = str(data["dir"] / "walls" / meta["key"])
    cache.save(out, data["cols"], dict(meta, stats=data["stats"]))
    assert cache.is_built(out, meta)
    w = Walls(out)
    assert len(w) == data["stats"]["n_pairs"]
    for k, v in data["cols"].items():
        assert np.array_equal(np.asarray(getattr(w, k)), v), k
    ok = w.eligible(20)
    assert np.all(w.matched3()[ok] >= 20)
    i = int(w.detail_idx[0])
    assert np.array_equal(w.mismatches(i), data["cols"]["mm_pos"][:data["cols"]["mm_ptr"][1]])


# --- real data, skipped when the files are not on this machine ---

INPUTS = "/home/adminico/Documents/projects-data/sherpa/inputs"
FASTA = f"{INPUTS}/genomes/S288c-Lys2.fa"
SEQS = f"{INPUTS}/filaments-sequences.yaml"


@pytest.mark.skipif(not exists(FASTA), reason="real inputs not here")
def test_real_ly_against_extension(tmp_path):
    import yaml
    with open(SEQS) as fh:
        seq = yaml.safe_load(fh)["LY"].lower()
    cols, _ = wb.build(_kmerus(FASTA, K, tmp_path), seq, GAP, l_min_detail=12)
    genome = gn.Genome(fasta_path=FASTA, binsize=1)
    flt = _filament(seq)
    rng = np.random.default_rng(0)
    idx = np.union1d(rng.choice(len(cols["site"]), 5000, replace=False), cols["detail_idx"])
    for i in idx:
        f = _fragment(cols, i)
        flt._extension_rad51(f, genome, _tracker(), 0, GAP, set(), max_nt=10**9)
        assert f.size - K == cols["w3"][i], i
        assert f.edge_reason == cols["stop3"][i], i
        assert f.n_mismatches == cols["n_mm3"][i], i

    # 5' side on the pairs that can actually make a D-loop (l_min 20)
    long_rows = np.flatnonzero(K + cols["w3"][cols["detail_idx"]].astype(int)
                               - cols["n_mm3"][cols["detail_idx"]] >= 20)
    for r in long_rows:
        w3 = int(cols["w3"][cols["detail_idx"][r]])
        for reach in (w3 // 2, w3):
            _check_dloop(cols, genome, seq, r, reach)
