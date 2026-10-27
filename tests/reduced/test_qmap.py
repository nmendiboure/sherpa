"""
qmap must give the law SHERPA draws from in kmer_sampling, before any blocking:
from bin v, P(bin b) = H[v, b] * pairs[b] / Z[v], then a uniform pair inside b.
Checked against a classic Filament set up on the SHERPA kmerus of LY at 5 kb.
"""

from os.path import exists
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import sherpa.classic.classes.donor as dn
import sherpa.classic.classes.filament as fl
import sherpa.classic.classes.genome as gn
from sherpa.reduced import cache
from sherpa.reduced.hicmap import build as hb
from sherpa.reduced.hicmap.store import HicMap
from sherpa.reduced.kmerus import build as kb
from sherpa.reduced.kmerus.store import Kmerus
from sherpa.reduced.qmap import build as qb
from sherpa.reduced.qmap.store import Qmap
from sherpa.reduced.walls import build as wb
from sherpa.reduced.walls.store import Walls

INPUTS = "/home/adminico/Documents/projects-data/sherpa/inputs"
FASTA = f"{INPUTS}/genomes/S288c-Lys2.fa"
NPZ = f"{INPUTS}/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw.npz"
MCOOL = f"{INPUTS}/hic/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool"
YAML = "yaml/Lys2_LY.yaml"
RES = 5000


def _save(meta, cols, stats, root, cls):
    out = str(root / meta["block"] / meta["key"])
    cache.save(out, cols, dict(meta, stats=stats))
    return cls(out)


def test_floor_only_touches_zeros():
    H = np.array([[4.0, 0.0], [0.0, 2.0]])
    F = qb.floored(H, 0.5)
    assert F[0, 0] == 4 and F[1, 1] == 2
    assert F[0, 1] == pytest.approx(0.5 * 4 * 2 / 6)
    assert np.array_equal(qb.floored(H, 0.0), H)


@pytest.mark.skipif(not all(exists(p) for p in (FASTA, NPZ, MCOOL)), reason="real inputs not here")
def test_real_ly_against_kmer_sampling(tmp_path):
    cons = qb.read_construction(YAML)
    kmerus = _save(kb.describe(FASTA, 8), *kb.build(FASTA, 8), tmp_path, Kmerus)
    walls = _save(wb.describe(kmerus, "LY", cons["sequence"], 4, 12),
                  *wb.build(kmerus, cons["sequence"], 4, 12), tmp_path, Walls)
    hicmap = _save(hb.describe(MCOOL, RES, False), *hb.build(MCOOL, RES, False), tmp_path, HicMap)
    eps = cons["hic_epsilon"]
    qmap = _save(qb.describe(walls, hicmap, cons, eps), *qb.build(kmerus, walls, hicmap, cons, eps),
                 tmp_path, Qmap)

    # classic side, as `sherpa run` sets it up
    npz = np.load(NPZ, allow_pickle=True)
    names = [str(b) for b in npz["chr_bins"]]
    assert hicmap.names() == names
    assert np.array_equal(hicmap.contacts, npz["hic"])
    dsb = names.index(f"{cons['dsb'][0]}:{cons['dsb'][1] // RES * RES}")
    assert qmap.dsb_bin == dsb

    f = fl.Filament("LY", cons["sequence"], 8, kmer_spacing=1, n_timepoints=1, capture_every=1)
    f.setup_shared_data(kmerus=npz, hicmap=npz["hic"], dsb_bin_id=dsb, hic_epsilon=eps)
    assert np.array_equal(qb.floored(hicmap.contacts, eps), f.hicmap)
    assert np.array_equal(qmap.bin_pairs, f._bin_pairs)

    # homologous pairs per bin, with Donor.is_matched itself
    genome = gn.Genome(fasta_path=FASTA, binsize=RES, chr_bins=names)
    d = cons["donors"][0]
    donor = dn.Donor.with_chr_and_strand(d["name"], d["chr"], d["strand"])
    donor.start, donor.end = d["start"], d["end"]
    donor.set_positions(RES, genome, 8)
    matched = np.zeros(len(names))
    for b, name in enumerate(names):
        c, s = map(int, name.split(":"))
        if c != d["chr"]:
            continue
        for i in range(f._bin_ptr[b], f._bin_ptr[b + 1]):
            cand = SimpleNamespace(donor_chr=c, donor_bin=s, donor_strand=f._pair_strand[i],
                                   donor_start=f._pair_pos[i])
            matched[b] += donor.is_matched(cand)
    assert np.array_equal(qmap.donor_pairs[:, 0], matched)

    rng = np.random.default_rng(0)
    views = [dsb, int(np.flatnonzero(matched)[0])] + rng.choice(len(names), 50, replace=False).tolist()
    for v in views:
        f.move(v, force=True)
        cdf = np.array(f._bin_cdf)
        p_bin = np.diff(cdf, prepend=0.0) / cdf[-1]
        with np.errstate(invalid="ignore"):
            q_classic = np.nansum(p_bin * matched / f._bin_pairs)
        assert qmap.z[v] == pytest.approx(cdf[-1], rel=1e-12), v
        assert qmap.q[v, 0] == pytest.approx(q_classic, rel=1e-9, abs=1e-15), v

    # jump1 lands uniformly outside the blacklist (bins without any contact)
    blacklist = np.all(npz["hic"] == 0, axis=0)
    assert np.allclose(qmap.landing[~blacklist], 1 / (~blacklist).sum())
    assert np.all(qmap.landing[blacklist] == 0)
