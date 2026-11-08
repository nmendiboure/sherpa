"""
Visit block: the design deals the right tasks, and a visit run by the classic Filament keeps
every D-loop (koff2 = kdext = 0) and gives the same visits for the same seeds.
"""

import os
from os.path import exists, join
from types import SimpleNamespace

import numpy as np
import pytest

from sherpa.reduced import cache
from sherpa.reduced.params.theta import ThetaM
from sherpa.reduced.validation.visit import design as vd
from sherpa.reduced.validation.visit.store import DLOOP, STATE, Design, Visit

INPUTS = os.environ.get("SHERPA_INPUTS", "/home/nicolas/Documents/projects-data/sherpa/inputs")
QMAP = f"{INPUTS}/qmap/Lys2_LY__AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb__5kb_raw__eps0.01"
FASTA = f"{INPUTS}/genomes/S288c-Lys2.fa"
NPZ = f"{INPUTS}/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw.npz"


def _fake_qmap():
    # 3 chromosomes of 10 bins, one donor in bin 5 of chr 1, q decaying away from it
    chrom = np.repeat([1, 2, 3], 10)
    q = 0.3 * np.exp(-np.abs(np.arange(30) - 5) / 2.0) + np.where(chrom == 1, 0, 1e-3 * (1 + np.arange(30) % 10))
    return SimpleNamespace(q=q[:, None], homologous=lambda: q, donors=["D"], id="fake", meta={"key": "fake"}), chrom


def _design(tmp_path, n=8, n_check=2, n_seeds=3):
    qmap, chrom = _fake_qmap()
    meta = vd.describe(qmap, n, n_check, n_seeds, 0, (1e-3, 1e-2, 0.1), 10, 5)
    cols, stats = vd.build(qmap, chrom, n, n_check, n_seeds, 0, (1e-3, 1e-2, 0.1))
    out = str(tmp_path / "design")
    cache.save(out, cols, dict(meta, stats=stats))
    return Design(out), qmap, chrom


def test_design_rows(tmp_path):
    d, _, _ = _design(tmp_path)
    m = ThetaM()
    assert len(d) == 9 + 2 * 2                      # reference + 8 Sobol, 2 more seeds for 2 check thetas
    assert np.array_equal(d.x[0], m.ref)
    assert np.array_equal(d.x[d.theta_id == 1][0], d.x[d.theta_id == 1][-1])
    assert ((d.u >= 0) & (d.u <= 1)).all()
    j = m.names.index("l_min")
    assert np.array_equal(d.x[:, j], np.rint(d.x[:, j]))


def test_design_bins_and_tasks(tmp_path):
    d, qmap, chrom = _design(tmp_path)
    q = qmap.homologous()
    main, twin = d.bin[~d.bin_twin], d.bin[d.bin_twin]
    assert d.bin_label[3] == "donor_D" and d.bin[3] == 5
    for label, b in zip(d.bin_label[d.bin_twin], twin):
        m = d.bin[list(d.bin_label).index(label.removesuffix("_twin"))]
        assert b != m and abs(np.log(q[b] / q[m])) < np.log(1.2)
        assert chrom[b] != chrom[m] or abs(b - m) > 2
    tasks = d.tasks()
    assert len(set(tasks)) == len(tasks)
    n_main, n_twin = len(main), len(twin)
    assert len(tasks) == len(d) * n_main + 2 * n_twin  # twins on the first seed of the check thetas only


needs_data = pytest.mark.skipif(not all(exists(p) for p in (QMAP, FASTA, NPZ)), reason="real inputs not found")


@pytest.fixture(scope="module")
def visits():
    from sherpa.reduced.qmap.store import Qmap
    from sherpa.reduced.validation.visit import harness
    harness.setup("yaml/Lys2_LY.yaml", FASTA, NPZ, Qmap(QMAP), n_minutes=10)
    m = ThetaM()
    harness.bind(m.full(m.ref))
    return harness


@needs_data
def test_dloops_never_leave(visits):
    cols, stats = visits.run(126, range(40), workers=4)
    end = cols["state_mean"][-1] * 40
    assert end[STATE.index("n_dloop")] == pytest.approx(len(cols["dloop_visit"]))
    assert end[STATE.index("n_dloop_hom")] == pytest.approx(stats["n_dloops_hom"])
    assert set(cols) == {*(f"dloop_{c}" for c in DLOOP), "visit_kon", "visit_kon_hom", "state_mean", "state_sq"}


@needs_data
def test_same_seeds_same_visits(visits):
    a, _ = visits.run(126, [7, 8, 9], workers=1)
    b, _ = visits.run(126, [7, 8, 9], workers=3)
    for k in a:
        assert np.array_equal(a[k], b[k]), k


@needs_data
def test_visit_cache_first(visits, tmp_path):
    cols, _ = visits.run(140, range(20), workers=4)
    meta = cache.stamp({"block": Visit.BLOCK, "version": Visit.VERSION, "inputs": {},
                        "params": {"n_visits": 20, "n_minutes": 10}})
    cache.save(join(tmp_path, "v"), cols, meta)
    v = Visit(join(tmp_path, "v"))
    assert v.dt_minutes == pytest.approx(visits.S.grid.dt_minutes)
    t = v.first()
    hom = cols["dloop_donor"] >= 0
    assert t.min() == cols["dloop_t_creation"][hom].min() and (t < len(v.state_mean)).all()
