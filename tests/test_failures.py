"""A cell that fails, a worker that is killed, a batch started again."""

import os
import signal

import pytest
from helpers import (
    cell_files,
    completed,
    fingerprint,
    is_aggregated,
    read_table,
    simulations,
    uid_of,
)

import sherpa.model.simulation as sm
import sherpa.run.executor as ex
from sherpa.records.totals import cells_of


def crash(monkeypatch, when, how="raise"):
    """Make the cells for which when(cell, parameters) holds fail: raise an error, or kill their
    worker as the system does when the memory is full. The workers start later: they inherit it."""
    init = sm.CellSimulation.__init__

    def crashing_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if when(self.cell_id, self.params):
            if how == "kill":
                assert ex.worker_id() > 0, "would kill the test process"
                os.kill(os.getpid(), signal.SIGKILL)
            raise KeyError(f"test crash on cell {self.cell_id}")

    monkeypatch.setattr(sm.CellSimulation, "__init__", crashing_init)


@pytest.fixture
def run_fails(run, tmp_path):
    """run_fails(config, ...): the same as run, but the command must end with status 1."""
    def _run(*args, **kwargs):
        with pytest.raises(SystemExit) as exit_:
            run(*args, **kwargs)
        assert exit_.value.code == 1
        return tmp_path / "out" / "batch"
    return _run


# --- A cell fails ------------------------------------------------------------------------------

@pytest.mark.parametrize("workers", [1, 3])
def test_a_failed_cell_fails_its_simulation_only(monkeypatch, capsys, run_fails, make_config, workers):
    """Its simulation is neither aggregated nor completed, its other cells are kept. The other
    simulation is not touched."""
    crash(monkeypatch, lambda cell, p: cell == 1 and p["k_on"] == 0.6)
    batch = run_fails(make_config(k_on=[0.6, 1.2]), "-A", "-w", workers, command="grid")
    good, bad = uid_of(batch, 1.2), uid_of(batch, 0.6)
    assert completed(batch) == [good]
    assert is_aggregated(batch / good) and not is_aggregated(batch / bad)
    kept = [cell for path in cell_files(batch / bad) for cell in cells_of(path)]
    assert sorted(kept) == [0, 2, 3]
    printed = capsys.readouterr().out
    assert "KeyError: 'test crash on cell 1'" in printed and bad in printed


# --- A worker is killed ------------------------------------------------------------------------
# Far more cells than the 8 that wait in the queue: some are left when the death is seen.

def test_a_killed_worker_does_not_stop_the_run(monkeypatch, capsys, run_fails, make_config):
    """The simulations it held fail, the others are done by new workers."""
    crash(monkeypatch, lambda cell, p: cell == 0 and p["k_on"] == 0.6, how="kill")
    config = make_config(k_on=[round(0.6 + 0.1 * i, 1) for i in range(16)], n_cells=2)
    batch = run_fails(config, "-A", "-w", 2, command="grid")
    done = completed(batch)
    assert done and uid_of(batch, 0.6) not in done
    assert all(is_aggregated(batch / uid) for uid in done)
    assert "the worker pool broke (1/3)" in capsys.readouterr().out


def test_workers_that_keep_dying_stop_the_run(monkeypatch, capsys, run_fails, make_config):
    crash(monkeypatch, lambda cell, p: True, how="kill")
    config = make_config(k_on=[round(0.6 + 0.1 * i, 1) for i in range(20)], n_cells=2)
    batch = run_fails(config, "-A", "-w", 2, command="grid")
    assert completed(batch) == []
    assert "the worker pool broke 3 times: stopping" in capsys.readouterr().out


# --- The same command again ----------------------------------------------------------------------

def test_the_same_command_does_what_is_left(capsys, run, make_config):
    config = make_config(k_on=[0.6, 1.2], n_cells=1)
    batch = run(config, command="grid")
    both = completed(batch)
    run(config, command="grid")
    assert "nothing left to run" in capsys.readouterr().out

    table = batch / "completed_datasets.tsv"                        # a job killed before the second
    read_table(table).head(1).to_csv(table, sep="\t", index=False)
    run(config, command="grid")
    assert "1 parameter sets already completed, 1 to run" in capsys.readouterr().out
    assert completed(batch) == both


def test_a_simulation_started_again_counts_each_cell_once(monkeypatch, run, run_fails, make_config):
    """With other workers, so other batches of cells."""
    config = make_config(n_cells=30)
    with monkeypatch.context() as m:
        crash(m, lambda cell, p: cell == 8)
        run_fails(config, "-A", "-w", 3)
    again, = simulations(run(config, "-A", "-w", 1))
    direct, = simulations(run(config, "-A", "-w", 3, out="direct"))
    assert fingerprint(again) == fingerprint(direct)
