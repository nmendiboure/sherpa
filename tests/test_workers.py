"""The cells shared among the workers: the results never depend on it."""

import json

import numpy as np
import pytest
from conftest import DONOR
from helpers import cell_files, completed, fingerprint, simulations

import sherpa.records.aggregate as ag
import sherpa.run.executor as ex
from sherpa.records.totals import Totals
from sherpa.run.orchestrator import cut_batches

# --- How many workers, which cells -----------------------------------------------------------------

@pytest.mark.parametrize("cpus, workers", [
    (range(16), 8),                         # the whole machine
    ([0, 1, 2, 3, 8, 9, 10, 11], 4),        # a job of 4 cores, given with both their threads
    ([0, 1, 2, 3], 4),                      # a job of 4 cores, one thread each
    ([0, 8], 1),                            # two threads of the same core
])
def test_one_worker_per_physical_core_by_default(monkeypatch, tmp_path, cpus, workers):
    """On a machine of 8 cores and 16 threads: the CPUs i and i + 8 share a core."""
    for i in range(16):
        (tmp_path / str(i)).write_text(f"{i % 8},{i % 8 + 8}\n")
    monkeypatch.setattr(ex, "SIBLINGS", str(tmp_path / "{}"))
    monkeypatch.setattr(ex, "usable_cpus", lambda: list(cpus))
    assert ex.default_workers() == workers


def test_one_worker_is_this_process(monkeypatch, run, make_config):
    """-w 1 starts no other process: what profile and a debugger need."""
    monkeypatch.setattr(ex, "make_pool", lambda *a, **k: pytest.fail("a pool was started"))
    sim, = simulations(run(make_config(), "-K", "-w", 1))
    assert len(cell_files(sim)) == 4


def test_batches_cover_every_cell_once():
    for n_cells, size, alone in ((1, 1, []), (10, 3, []), (10, 3, [0, 4, 5, 9]), (7, 50, [3])):
        batches = cut_batches(n_cells, size, alone)
        assert [c for cells in batches for c in cells] == list(range(n_cells))
        assert max(map(len, batches)) <= size
        assert all(range(c, c + 1) in batches for c in alone)


# --- The same results ------------------------------------------------------------------------------

def test_one_worker_or_three(run, make_config):
    """The seed of a cell depends on seed_zero, the uid and its number, not on who runs it."""
    config = make_config(k_on=[0.6, 1.2], n_cells=5)
    one, three = (run(config, "-K", "-A", "-w", w, command="grid", out=f"w{w}") for w in (1, 3))
    assert completed(one) == completed(three) == [sim.name for sim in simulations(one)]
    for a, b in zip(simulations(one), simulations(three), strict=True):
        assert fingerprint(a) == fingerprint(b)


def test_the_batches_hold_the_files_of_the_cells(run, make_config):
    """Merging the batches gives what adding the files of the cells one by one does. Two donors:
    the two halves of the usual one."""
    middle = (DONOR["start"] + DONOR["end"]) // 2
    donors = [DONOR | {"name": "LEFT", "end": middle}, DONOR | {"name": "RIGHT", "start": middle}]
    sim, = simulations(run(make_config(n_cells=30, donors=donors), "-K", "-w", 3))
    meta = ag._load_metadata(str(sim))
    assert len(meta["batch_files"]) > 1
    merged = ag._pool_cells(meta)

    added = Totals(meta["donor_names"], 30, meta["n_dumps"], meta["n_bins"], meta["intra_bins_ids"])
    for cell in range(30):
        curves, dloops, stats = (next(sim.glob(f"records/*/*_{name}_cell_{cell}.*"))
                                 for name in ("track_traj", "dloops", "stats"))
        with np.load(curves) as traj, np.load(dloops) as table:
            added.add(cell, traj, json.loads(stats.read_text())["summary"], table)

    def content(totals):
        return {**vars(totals), "dloops": {k: np.concatenate(v) for k, v in totals.dloops.items()}}
    np.testing.assert_equal(content(merged), content(added))


def test_contacts_on_the_broken_chromosome(run, make_config):
    """Only a figure shows them. Counted again here from the matrix of each cell."""
    sim, = simulations(run(make_config(), "-K", "-w", 1))
    meta = ag._load_metadata(str(sim))
    read, intra = ag._pool_cells(meta), meta["intra_bins_ids"]
    for row, cell in enumerate(read.cells):
        matrix = np.zeros(read.contacts.shape, int)
        with np.load(next(sim.glob(f"records/trajectories/*_cell_{cell}.npz"))) as curves:
            matrix.ravel()[curves["bins_contacts_at"]] = curves["bins_contacts_nt"]
        np.testing.assert_array_equal(read.nt[row], matrix.sum(axis=1))
        np.testing.assert_array_equal(read.nt_intra[row], matrix[:, intra].sum(axis=1))
    assert read.nt_intra.any() and (read.nt_intra < read.nt).any()
