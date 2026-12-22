"""The cells shared among the workers: the results never depend on it."""

import numpy as np
import pytest

import sherpa.records.aggregate as ag
import sherpa.run.executor as ex
from conftest import DONOR
from helpers import cell_files, completed, fingerprint, simulations
from sherpa.records.totals import batch_path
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


@pytest.mark.parametrize("workers", [1, 3])
def test_adding_up_the_cells_or_reading_them_back(run, make_config, workers):
    """With -A alone the workers add up their cells. With -K each cell has its files, and the
    aggregation reads them one by one. Two donors: the two halves of the usual one."""
    middle = (DONOR["start"] + DONOR["end"]) // 2
    donors = [DONOR | {"name": "LEFT", "end": middle}, DONOR | {"name": "RIGHT", "start": middle}]
    config = make_config(k_on=[0.6, 1.2], n_cells=30, donors=donors)
    read = run(config, "-A", "-K", "-w", 3, command="grid", out="read")
    added = run(config, "-A", "-w", workers, command="grid", out="added")
    for a, b in zip(simulations(read), simulations(added), strict=True):
        expected = fingerprint(a, "aggregated")
        assert any("RIGHT_dlc_raw" in name for name in expected)
        assert fingerprint(b, "aggregated") == expected


def test_totals_of_two_batches(run, make_config):
    """Merging the files of two batches gives what adding the cells one by one does."""
    sim, = simulations(run(make_config(n_cells=7), "-K"))
    meta = ag._load_metadata(str(sim))
    whole = ag._pool_cells(meta)
    for cells in ([0, 1, 2], [3, 4, 5, 6]):
        part = ag._pool_cells(meta | {"cells_list": cells, "n_cells": len(cells)})
        part.save(batch_path(meta["trajs_dir"], meta["filament_name"], cells[0]))
    merged = ag._pool_cells(ag._load_metadata(str(sim)))

    def content(totals):
        return {**vars(totals), "dloops": {k: np.concatenate(v) for k, v in totals.dloops.items()}}
    assert whole.n == 7
    np.testing.assert_equal(content(merged), content(whole))


def test_contacts_on_the_broken_chromosome(monkeypatch, run, make_config):
    """Only a figure shows them. Counted again here from the matrix of each cell, and the same when
    the workers add up their cells: their totals exist before the first cell does."""
    pooled, pool_cells = [], ag._pool_cells
    monkeypatch.setattr(ag, "_pool_cells", lambda meta: pooled.append(pool_cells(meta)) or pooled[-1])
    run(make_config(), "-A", "-w", 1, out="added")
    sim, = simulations(run(make_config(), "-A", "-K", "-w", 1, out="read"))
    added, read = pooled
    np.testing.assert_array_equal(added.nt_intra, read.nt_intra)

    intra = ag._load_metadata(str(sim))["intra_bins_ids"]
    for row, cell in enumerate(read.cells):
        matrix = np.zeros(read.contacts.shape, int)
        with np.load(next(sim.glob(f"records/trajectories/*_cell_{cell}.npz"))) as curves:
            matrix.ravel()[curves["bins_contacts_at"]] = curves["bins_contacts_nt"]
        np.testing.assert_array_equal(read.nt[row], matrix.sum(axis=1))
        np.testing.assert_array_equal(read.nt_intra[row], matrix[:, intra].sum(axis=1))
    assert read.nt_intra.any() and (read.nt_intra < read.nt).any()
