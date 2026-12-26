"""Run every simulation of a plan: its cells, then its aggregation and its archive.

One queue feeds a pool of workers (executor.py) with two kinds of tasks:

    cells     a batch of cells of one simulation, at most MAX_BATCH. The worker adds them up and
              writes one file (records/totals.py), the only one that the aggregation reads
    finish    once the last cell of a simulation is back: aggregate, prune, archive

The seed of a cell depends only on (seed_zero, uid, cell): the results are the same whatever the
number of workers. With one worker, everything runs in this process, in order.

A failure stays local. A cell that raises fails its simulation, a worker killed (out of memory) fails
the simulations it was holding, the others go on. A failed simulation is not written in
completed_datasets.tsv: the same command again runs it, and only it.
"""

import fcntl
import os
import shutil
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, wait
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
from typing import Any

import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

import sherpa.model.engine.bridge as bridge
import sherpa.model.engine.compiler as compiler
import sherpa.model.simulation as sm
import sherpa.records.aggregate as ag
import sherpa.records.archive as arc
import sherpa.run.executor as ex
from sherpa.progress import bar, in_terminal, say
from sherpa.records.layout import simulation_folders
from sherpa.records.totals import Totals, batch_files, batch_path
from sherpa.run.plan import Plan
from sherpa.run.prepare import RunSetup

KILLED = "a worker process was killed (out of memory?) while this task was queued or running"
TASKS_PER_WORKER = 4      # tasks queued ahead per worker
MAX_BATCH = 50            # cells per task: it lasts < 1 s, and the cost of its file is negligible
BATCHES_PER_WORKER = 4    # at least, in each simulation: small ones are shared evenly too
MAX_BROKEN_POOLS = 3      # a pool that keeps dying (memory) is not restarted forever


def _names(cells: range) -> str:
    return f"cell {cells[0]}" if len(cells) == 1 else f"cells {cells[0]} to {cells[-1]}"


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(tag: str, message: str) -> None:
    say(f"[ORC] :: [{tag:<5}] : {message}")


def cut_batches(n_cells: int, size: int, alone) -> list[range]:
    """Cells 0 to n_cells - 1 in batches of consecutive cells. The cells of `alone`, whose
    figures are slow to draw, get a batch each so that several workers share them."""
    alone = set(int(c) for c in alone)
    batches, first = [], 0
    while first < n_cells:
        last = first + 1
        while first not in alone and last < min(first + size, n_cells) and last not in alone:
            last += 1
        batches.append(range(first, last))
        first = last
    return batches


# ----------------------------------------------------------------------
# What a worker process runs
# ----------------------------------------------------------------------
_ORC: "SimulationsOrchestrator | None" = None     # the orchestrator, in each worker


def _init_worker(orchestrator: "SimulationsOrchestrator") -> None:
    global _ORC
    _ORC = orchestrator
    if ex.worker_id() > 0:
        threadpool_limits(1)      # the workers already fill the cores: no BLAS threads on top


def _cells_task(i: int, cells: range) -> str | None:
    """A batch of cells of simulation i. Returns None, or the traceback of each error."""
    try:
        return _ORC.run_cells(i, cells)
    except Exception:
        return traceback.format_exc()


def _finish_task(i: int, complete: bool) -> str | None:
    """Aggregate (if complete), prune and archive simulation i. None, or a traceback."""
    try:
        _ORC.finish_simulation(i, complete)
        return None
    except Exception:
        return traceback.format_exc()


class SimulationsOrchestrator:
    """Runs the plan of one batch. run() is called by the command; the workers call run_cells
    and finish_simulation, through the two tasks above."""

    def __init__(self, setup: RunSetup, plan: Plan, *, cells_to_draw=(), n_workers: int = 1,
                 aggregate: bool = False, compress: bool = False, keep_traj: bool = False,
                 tmp_dir: str | None = None, show_bar: bool = False):
        self.setup = setup
        self.plan = plan
        self.n_cells: int = setup.yaml_data["parameters"]["n_cells"]
        self.cells_to_draw = {int(c) for c in cells_to_draw}
        self.tmp_dir = tmp_dir
        self.n_workers = max(1, min(int(n_workers), len(plan.uids) * self.n_cells))
        self._aggregate = aggregate
        self._compress = compress or bool(tmp_dir)
        self._keep_traj = keep_traj

        size = max(1, min(MAX_BATCH, self.n_cells // (BATCHES_PER_WORKER * self.n_workers)))
        self._batches = cut_batches(self.n_cells, size, self.cells_to_draw)

        # in each worker: the simulation whose cells it runs
        self._simulation: sm.Simulation | None = None

        # in the main process: progress of the run
        self._failed_uids: list[str] = []
        self._completed: set[str] = set()
        self._show_bar = show_bar and self.n_workers > 1 and in_terminal()
        self._bar = None

    # ----------------------------------------------------------------------
    # Public entry point
    # ----------------------------------------------------------------------
    def run(self) -> list[str]:
        """Run every simulation. Returns the uids of those that failed."""
        start = time.time()
        n_sims = len(self.plan.uids)
        _log("START", f"[{_now()}] {n_sims} simulation(s) x {self.n_cells} cells on "
                      f"{self.n_workers} worker(s)")
        self._prepare_engine()
        self._schedule()

        if self._failed_uids:
            _log("ERROR", f"{len(self._failed_uids)}/{n_sims} simulation(s) failed (tracebacks "
                          f"above), neither aggregated nor written to completed_datasets.tsv: "
                          f"{' '.join(self._failed_uids)}. Run the same "
                          f"command again to redo only them.")
        _log("DONE", f"[{_now()}] All simulations completed in {time.time() - start:.2f} s")
        return self._failed_uids

    def _prepare_engine(self) -> None:
        """Compile the engine here, once: the workers, forked later, inherit it. The signature
        in the log tells which code made these cells."""
        start = time.time()
        bridge.warm_up(self.setup.inputs)
        _log("INFO", f"Engine: code {compiler.signature()}, "
                     f"ready in {time.time() - start:.1f} s")

    # ----------------------------------------------------------------------
    # The queue (main process)
    # ----------------------------------------------------------------------
    def _schedule(self) -> None:
        """Feed the (simulation, batch) tasks to the executor, a few per worker ahead. Each
        simulation gets its finishing task once its last cell is back."""
        n_sims = len(self.plan.uids)
        self._left = [self.n_cells] * n_sims       # cells of each simulation not back yet
        self._cell_failed = [False] * n_sims
        self._started = [False] * n_sims
        self._pending: dict[Future, tuple[str, int, Any]] = {}
        self._broken_pools = 0
        self._cells_done, self._next_report = 0, 0.1
        self._executor = self._new_executor()
        batches = ((i, cells) for i in range(n_sims) for cells in self._batches)

        try:
            self._submit_batches(batches)
            if self._show_bar:      # after the workers are forked: they must not inherit it
                self._bar = bar("run", n_sims * self.n_cells, "cell",
                                label=os.path.basename(self.setup.batch_dir))
            while True:
                self._submit_batches(batches)
                if not self._pending:
                    return
                for (kind, i, arg), error in self._wait_results():
                    if kind == "cells":
                        self._cells_back(i, arg, error)
                    else:
                        self._finish_back(i, arg, error)
                self._report_progress()
                if self._stopping():
                    self._give_up()
                    return
        finally:
            if self._bar:
                self._bar.close()
            self._executor.shutdown(wait=True)

    def _new_executor(self):
        if self.n_workers == 1:
            return ex.InlineExecutor(_init_worker, (self,))
        return ex.make_pool(self.n_workers, _init_worker, (self,))

    def _stopping(self) -> bool:
        return self._broken_pools >= MAX_BROKEN_POOLS

    def _submit_batches(self, batches) -> None:
        """Take the next batches until every worker has TASKS_PER_WORKER tasks ahead."""
        while len(self._pending) < self.n_workers * TASKS_PER_WORKER:
            task = next(batches, None)
            if task is None:
                return
            i, cells = task
            if not self._started[i]:
                self._start_simulation(i)
            self._submit(("cells", i, cells))

    def _submit(self, task: tuple[str, int, Any]) -> None:
        """task: ("cells", i, batch of cells) or ("finish", i, whether every cell succeeded)."""
        if self._stopping():
            return
        kind, i, arg = task
        fn = _cells_task if kind == "cells" else _finish_task
        self._pending[self._executor.submit(fn, i, arg)] = task

    def _start_simulation(self, i: int) -> None:
        self._started[i] = True
        folders = simulation_folders(self._simulation_dir(i))
        for name, path in folders.items():
            if self._keep_traj or name not in ("trajs", "stats"):
                os.makedirs(path, exist_ok=True)
        # left by a run that stopped before its aggregation, maybe cut in other batches
        for path in batch_files(folders["batches"]):
            os.remove(path)
        _log("START", f"[{_now()}] Simulation {self.plan.uids[i]}")

    def _wait_results(self) -> list[tuple[tuple, str | None]]:
        """Wait for tasks to end: [(task, its error or None)]. If a worker was killed, every
        task still queued died with the pool: they all fail, and a new pool replaces it."""
        done, _ = wait(self._pending, return_when=FIRST_COMPLETED)
        results, pool_broke = [], False
        for future in done:
            task = self._pending.pop(future)
            try:
                results.append((task, future.result()))
            except BrokenProcessPool:
                results.append((task, KILLED))
                pool_broke = True
        if not pool_broke:
            return results

        wait(list(self._pending))
        results += [(task, KILLED) for task in self._pending.values()]
        self._pending.clear()
        self._executor.shutdown(wait=True)
        self._broken_pools += 1
        _log("ERROR", f"the worker pool broke ({self._broken_pools}/{MAX_BROKEN_POOLS}): "
                      f"{sum(e is KILLED for _, e in results)} task(s) lost, their "
                      f"simulations failed")
        if not self._stopping():
            self._executor = self._new_executor()
        return results

    def _cells_back(self, i: int, cells: range, error: str | None) -> None:
        uid = self.plan.uids[i]
        if error:
            _log("ERROR", f"Simulation {uid}, {_names(cells)} failed:\n{error}")
            self._cell_failed[i] = True
            if uid not in self._failed_uids:
                self._failed_uids.append(uid)
        self._cells_done += len(cells)
        self._left[i] -= len(cells)
        if self._left[i] == 0:
            if self._cell_failed[i]:
                # short of a cell: its curves would be computed on fewer cells than n_cells.
                # Still archived and moved, so its records are not lost with a node's scratch.
                _log("ERROR", f"Simulation {uid} incomplete: not aggregated, not marked completed.")
            self._submit(("finish", i, not self._cell_failed[i]))

    def _finish_back(self, i: int, complete: bool, error: str | None) -> None:
        uid = self.plan.uids[i]
        if error:
            _log("ERROR", f"Simulation {uid}: aggregation or archiving failed:\n{error}")
            if uid not in self._failed_uids:
                self._failed_uids.append(uid)
            return
        if complete:
            self._append_row_locked(self.plan.completed_path,
                                    self.plan.table[self.plan.table["uid"] == uid])
            self._completed.add(uid)
            _log("DONE", f"[{_now()}] Simulation {uid} ({len(self._completed)}/{len(self.plan.uids)})")

    def _report_progress(self) -> None:
        """The bar, or one line every 10 % of the cells."""
        total = len(self.plan.uids) * self.n_cells
        if self._bar:
            self._bar.update(self._cells_done - self._bar.n)
            if self._cells_done == total:
                self._bar.close()
            return
        if self.n_workers == 1 or self._cells_done < self._next_report * total:
            return
        _log("PROG", f"[{_now()}] {self._cells_done}/{total} cells "
                     f"({100 * self._cells_done / total:.0f} %)")
        while self._cells_done >= self._next_report * total:
            self._next_report += 0.1

    def _give_up(self) -> None:
        """The pool keeps dying: run nothing more, fail every simulation not completed."""
        for uid in self.plan.uids:
            if uid not in self._completed and uid not in self._failed_uids:
                self._failed_uids.append(uid)
        _log("ERROR", f"the worker pool broke {MAX_BROKEN_POOLS} times: stopping. Lower "
                      f"--workers or ask for more memory. Records of unfinished simulations are "
                      f"left where they are ({self.tmp_dir or self.setup.batch_dir}).")

    # ----------------------------------------------------------------------
    # The tasks (worker processes, or the main one with a single worker)
    # ----------------------------------------------------------------------
    def run_cells(self, i: int, cells: range) -> str | None:
        """Run a batch. A cell that raises does not stop the others: returns their tracebacks."""
        simulation = self._simulation_of(i)
        genome = self.setup.genome
        totals = Totals(simulation.donors, len(cells), simulation.grid.n_dumps,
                        len(genome.bins_names), genome.intra_bins_idx)
        errors = []
        for cell in cells:
            try:
                done = simulation.run_cell(cell, draw=cell in self.cells_to_draw)
                totals.add(cell, done.trajectories(), done.summary, done.dloops)
            except Exception:
                errors.append(traceback.format_exc())
        if totals.n:
            totals.save(batch_path(simulation.folders["batches"], self.setup.filament.name, cells[0]))
        return "\n".join(errors) or None

    def _simulation_of(self, i: int) -> sm.Simulation:
        """Made when the worker moves on to another parameter set."""
        uid, setup = self.plan.uids[i], self.setup
        if self._simulation is None or self._simulation.uid != uid:
            self._simulation = sm.Simulation(
                uid, self.plan.datasets[i], setup.genome, setup.filament, setup.donors, setup.inputs,
                simulation_folders(self._simulation_dir(i)), keep_files=self._keep_traj,
                worker=ex.worker_id(), verbose=self.n_workers == 1)
        return self._simulation

    def finish_simulation(self, i: int, complete: bool) -> None:
        simulation_dir = self._simulation_dir(i)
        self._describe(i, simulation_dir)
        aggregated = complete and self._aggregate
        if aggregated:
            ag.main(
                simu_dir=simulation_dir,
                plot_format=self.plan.datasets[i]["plots"]["format"],
                kmerus_path=self.setup.kmerus_path,
                # nothing left to run but this: the figures may use every core
                n_workers=self.n_workers if len(self.plan.uids) == 1 else 1,
            )
        self._prune(simulation_dir, aggregated)
        if self._compress:
            _log("TAR", f"Compressing simulation folder: {simulation_dir}")
            arc.compress(simulation_dir, remove=True)
        if self.tmp_dir:
            self._bring_back(f"{simulation_dir}.tar")

    # ----------------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------------
    def _simulation_dir(self, i: int) -> str:
        return os.path.join(self.tmp_dir or self.setup.batch_dir, self.plan.uids[i])

    def _describe(self, i: int, simulation_dir: str) -> None:
        """The parameters and the bins of a simulation, next to its records. The aggregation and
        the analyses read them there."""
        genome = self.setup.genome
        bins = {
            "bin_size": genome.binsize,
            "bins_names": genome.bins_names,
            "dsb_bin_id": self.setup.filament.dsb_bin_id,
            "intra_bins_id": genome.intra_bins_idx,
            **{f"donor_{d.name}_bins": d.bins for d in self.setup.donors},
        }
        for name, content in ((self.plan.uids[i], self.plan.datasets[i]), ("bins_meta", bins)):
            with open(os.path.join(simulation_dir, f"{name}.yaml"), "w", encoding="utf-8") as fh:
                yaml.dump(content, fh, default_flow_style=False)

    @staticmethod
    def _append_row_locked(tsv_path: str, row_df: pd.DataFrame) -> None:
        """Append a single-row DataFrame to a TSV under a POSIX lock (two runs may share it)."""
        os.makedirs(os.path.dirname(tsv_path), exist_ok=True)
        with open(tsv_path, "a+", buffering=1) as fh:
            fcntl.lockf(fh, fcntl.LOCK_EX)
            row_df.to_csv(fh, header=False, sep="\t", index=False)
            fcntl.lockf(fh, fcntl.LOCK_UN)

    def _prune(self, simulation_dir: str, aggregated: bool) -> None:
        """Without -K, remove the records of the cells once they are aggregated. Until then they
        are all there is."""
        if self._keep_traj:
            return
        records = os.path.join(simulation_dir, "records")
        if not aggregated:
            _log("INFO", f"Batches of cells kept: they are removed only once aggregated. "
                         f"Run `sherpa aggregate` on {simulation_dir} later.")
            return
        _log("PRUNE", f"Removing the records of the cells, now aggregated ({records})")
        folders = simulation_folders(simulation_dir)
        for name in ("batches", "trajs", "stats", "occup"):
            if os.path.isdir(folders[name]):
                arc.remove_folder(folders[name])

    def _bring_back(self, archive: str) -> None:
        """Move an archive from the scratch to the batch."""
        start = time.time()
        dest = os.path.join(self.setup.batch_dir, os.path.basename(archive))
        shutil.move(archive, dest)
        _log("MOVE", f"Moved archive TMP -> BATCH: {dest} in {time.time() - start:.2f} s")
