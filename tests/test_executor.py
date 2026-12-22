"""The default number of workers: one per physical core this process may use."""

import pytest

import sherpa.run.executor as ex


@pytest.fixture
def machine(monkeypatch, tmp_path):
    """machine(siblings, cpus): CPU i is a thread of the core siblings[i], as in "0,8", and this
    process may use `cpus`, as a Slurm job would."""
    def _make(siblings, cpus):
        for i, threads in enumerate(siblings):
            (tmp_path / str(i)).write_text(threads + "\n")
        monkeypatch.setattr(ex, "SIBLINGS", str(tmp_path / "{}"))
        monkeypatch.setattr(ex, "usable_cpus", lambda: list(cpus))
    return _make


EIGHT_CORES = [f"{i % 8},{i % 8 + 8}" for i in range(16)]         # 8 cores, 16 threads


@pytest.mark.parametrize("cpus, workers", [
    (range(16), 8),                         # the whole machine
    ([0, 1, 2, 3, 8, 9, 10, 11], 4),        # a job of 4 cores, given with both their threads
    ([0, 1, 2, 3], 4),                      # a job of 4 cores, one thread each
    ([0, 8], 1),                            # two threads of the same core
])
def test_one_worker_per_physical_core_by_default(machine, cpus, workers):
    machine(EIGHT_CORES, cpus)
    assert ex.default_workers() == workers
