"""Run every simulation of a design: n_cells cells each, then aggregate, prune and archive it.

One queue of (simulation, batch of cells) tasks feeds a pool of worker processes
(run/executor.py). A batch is at most MAX_BATCH cells, that its worker runs one after the other.
With -A and without -K the worker adds up their records and writes one file for the batch
(records/totals.py); otherwise it writes the files of each cell.

Whatever the design, one simulation of 10 000 cells or 4000 simulations of 300, every worker
stays busy to the end. A worker binds the filament to a simulation's parameters only when it
moves on to another simulation. When the last cell of a simulation is back, its aggregation,
pruning and archiving go on the same pool as one more task.

A cell's seed depends on (seed_zero, uid, cell) only, never on the worker nor on the order:
the records are the same whatever the number of workers and the size of the batches.

With one worker everything runs in this process, in order, without a pool: what `profile`,
a debugger and the tests need.

A failure stays local: a cell that raises fails its simulation only (the other cells and
simulations go on), a worker killed (out of memory) fails the simulations it was holding.
A failed simulation is neither aggregated nor written to completed_datasets.tsv: the
same command again redoes it, and only it.
"""

import fcntl
import os
import shutil
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, wait
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
from typing import Any, Dict

import pandas as pd
from threadpoolctl import threadpool_limits

import sherpa.model.donor as dn
import sherpa.model.engine.bridge as bridge
import sherpa.model.engine.compiler as compiler
import sherpa.model.filament as fl
import sherpa.model.genome as gn
import sherpa.model.kinetics as kn
import sherpa.model.simulation as sm
import sherpa.records.aggregate as ag
import sherpa.records.archive as arc
import sherpa.run.executor as ex
from sherpa.records.totals import Totals, batch_files, batch_path

KILLED = "a worker process was killed (out of memory?) while this task was queued or running"
TASKS_PER_WORKER = 4      # tasks queued ahead per worker: enough to never starve, few futures
MAX_BATCH = 50            # cells per task: 98 % of the cost of the files is gone, a task lasts < 1 s
BATCHES_PER_WORKER = 4    # at least, in each simulation: small ones are shared evenly too
MAX_BROKEN_POOLS = 3      # a pool that keeps dying (memory) is not restarted forever

_ORC: "SimulationsOrchestrator | None" = None     # the orchestrator, in each worker


def _init_worker(orchestrator: "SimulationsOrchestrator") -> None:
    global _ORC
    _ORC = orchestrator
    if ex.worker_id() > 0:
        # one BLAS/OpenMP thread per worker: the workers already fill the cores, and the
        # pool OpenBLAS starts at import (one thread per CPU) would oversubscribe them
        threadpool_limits(1)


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


def _names(cells: range) -> str:
    return f"cell {cells[0]}" if len(cells) == 1 else f"cells {cells[0]} to {cells[-1]}"


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _log(tag: str, message: str) -> None:
    print(f"[ORC] :: [{tag:<5}] : {message}", flush=True)


class SimulationsOrchestrator:
    def __init__(
            self,
            args,
            list_datasets,
            list_hash,
            n_cells,
            cells_to_plots,
            genome,
            filament,
            donors,
            path_to_batch,
            path_to_tmp,
            df_datasets,
            df_complete_path,
            n_workers: int = 1,
    ):
        self.args: Any                  = args   # argparse.Namespace of `run` or `profile`
        self.list_datasets: list[dict]  = list_datasets
        self.list_hash: list[str]       = list_hash
        self.n_cells: int               = n_cells
        self.cells_to_plots: list[int]  = cells_to_plots
        self.genome: gn.Genome          = genome
        self.filament: fl.Filament      = filament
        self.donors: list[dn.Donor]     = donors
        self.path_to_batch: str         = path_to_batch
        self.path_to_tmp: str           = path_to_tmp
        self.df_datasets: pd.DataFrame  = df_datasets
        self.df_complete_path: str      = df_complete_path
        self.n_workers: int             = max(1, min(int(n_workers), len(list_hash) * n_cells))

        # `profile` declares neither -C nor -K: it keeps everything
        self._aggregate: bool           = getattr(args, "aggregate", False)
        self._compress: bool            = getattr(args, "compress", False) or bool(path_to_tmp)
        self._keep_traj: bool           = getattr(args, "keep_traj", True)
        self._kmerus: str | None        = getattr(args, "kmerus", None)

        # the files of each cell are needed only if they are kept: otherwise the batches add them up
        self._add_up: bool              = self._aggregate and not self._keep_traj
        size = max(1, min(MAX_BATCH, n_cells // (BATCHES_PER_WORKER * self.n_workers)))
        self._batches: list[range]      = cut_batches(n_cells, size, cells_to_plots)

        # one line per cell only when cells run one at a time
        self._verbose: bool             = self.n_workers == 1
        self._bound_uid: str | None     = None   # simulation the filament is bound to, per process

        # main process: progress of the run
        self._failed_uids: list[str]    = []
        self._completed: set[str]       = set()

    # ----------------------------------------------------------------------
    # Public entry point
    # ----------------------------------------------------------------------
    def run(self) -> list[str]:
        """Run every simulation. Returns the uids of those that failed."""
        start = time.time()
        n_sims = len(self.list_hash)
        _log("START", f"[{_now()}] {n_sims} simulation(s) x {self.n_cells} cells on "
                      f"{self.n_workers} worker(s)")
        if self._compress:
            extract_path = os.path.join(self.path_to_batch, "extract.sh")
            if not os.path.exists(extract_path):
                arc.write_extract_script(extract_path)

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
        bridge.warm_up(self.filament.engine_inputs)
        _log("INFO", f"Engine: code {compiler.signature()}, "
                     f"ready in {time.time() - start:.1f} s")

    # ----------------------------------------------------------------------
    # The queue (main process)
    # ----------------------------------------------------------------------
    def _new_executor(self):
        if self.n_workers == 1:
            return ex.InlineExecutor(_init_worker, (self,))
        return ex.make_pool(self.n_workers, _init_worker, (self,))

    def _schedule(self) -> None:
        """Feed the (simulation, batch) tasks to the executor, a few per worker ahead, and queue
        the finishing task of each simulation once its last cell is back."""
        n_sims = len(self.list_hash)
        batches = ((i, cells) for i in range(n_sims) for cells in self._batches)
        self._left = [self.n_cells] * n_sims       # cells of each simulation not back yet
        self._cell_failed = [False] * n_sims
        self._started = [False] * n_sims
        self._pending: dict[Future, tuple[str, int, Any]] = {}
        self._stopping = False
        self._executor = self._new_executor()
        window = self.n_workers * TASKS_PER_WORKER
        n_cells_total, cells_back, next_report = n_sims * self.n_cells, 0, 0.1
        broken = 0

        try:
            while True:
                while len(self._pending) < window:
                    task = next(batches, None)
                    if task is None:
                        break
                    i, cells = task
                    if not self._started[i]:
                        self._start_simulation(i)
                    self._submit(("cells", i, cells))
                if not self._pending:
                    break

                done, _ = wait(self._pending, return_when=FIRST_COMPLETED)
                results, pool_broke = [], False
                for future in done:
                    task = self._pending.pop(future)
                    try:
                        results.append((task, future.result()))
                    except BrokenProcessPool:
                        results.append((task, KILLED))
                        pool_broke = True

                if pool_broke:
                    # every task still queued died with the pool: settle them all, then restart it
                    wait(list(self._pending))
                    results += [(task, KILLED) for task in self._pending.values()]
                    self._pending.clear()
                    self._executor.shutdown(wait=True)
                    broken += 1
                    _log("ERROR", f"the worker pool broke ({broken}/{MAX_BROKEN_POOLS}): "
                                  f"{sum(e is KILLED for _, e in results)} task(s) lost, their "
                                  f"simulations failed")
                    if broken < MAX_BROKEN_POOLS:
                        self._executor = self._new_executor()
                    else:
                        self._stopping = True         # settle what came back, submit nothing more

                for (kind, i, arg), error in results:
                    if kind == "cells":
                        cells_back += len(arg)
                        self._cells_back(i, arg, error)
                    else:
                        self._finish_back(i, bool(arg), error)
                if self.n_workers > 1 and cells_back >= next_report * n_cells_total:
                    _log("PROG", f"[{_now()}] {cells_back}/{n_cells_total} cells "
                                 f"({100 * cells_back / n_cells_total:.0f} %)")
                    while cells_back >= next_report * n_cells_total:
                        next_report += 0.1
                if self._stopping:
                    self._give_up()
                    return
        finally:
            self._executor.shutdown(wait=True)

    def _submit(self, task: tuple[str, int, Any]) -> None:
        """task: ("cells", i, batch) or ("finish", i, 1 if the simulation is complete else 0)."""
        if self._stopping:
            return
        kind, i, arg = task
        fn = _cells_task if kind == "cells" else _finish_task
        self._pending[self._executor.submit(fn, i, arg)] = task

    def _start_simulation(self, i: int) -> None:
        self._started[i] = True
        dirs = self._make_data_dirs(self._simulation_dir(i))
        # left by a run that stopped before its aggregation, maybe cut in other batches
        for path in batch_files(dirs["trajs"]):
            os.remove(path)
        _log("START", f"[{_now()}] Simulation {self.list_hash[i]}")

    def _cells_back(self, i: int, cells: range, error: str | None) -> None:
        uid = self.list_hash[i]
        if error:
            _log("ERROR", f"Simulation {uid}, {_names(cells)} failed:\n{error}")
            self._cell_failed[i] = True
            if uid not in self._failed_uids:
                self._failed_uids.append(uid)
        self._left[i] -= len(cells)
        if self._left[i] == 0:
            if self._cell_failed[i]:
                # short of a cell: its curves would be computed on fewer cells than n_cells.
                # Still archived and moved, so its records are not lost with a node's scratch.
                _log("ERROR", f"Simulation {uid} incomplete: not aggregated, not marked completed.")
            self._submit(("finish", i, 0 if self._cell_failed[i] else 1))

    def _finish_back(self, i: int, complete: bool, error: str | None) -> None:
        uid = self.list_hash[i]
        if error:
            _log("ERROR", f"Simulation {uid}: aggregation or archiving failed:\n{error}")
            if uid not in self._failed_uids:
                self._failed_uids.append(uid)
            return
        if complete:
            self._append_row_locked(self.df_complete_path,
                                    self.df_datasets[self.df_datasets["uid"] == uid])
            self._completed.add(uid)
            _log("DONE", f"[{_now()}] Simulation {uid} ({len(self._completed)}/{len(self.list_hash)})")

    def _give_up(self) -> None:
        """The pool keeps dying: run nothing more, fail every simulation not completed."""
        for uid in self.list_hash:
            if uid not in self._completed and uid not in self._failed_uids:
                self._failed_uids.append(uid)
        _log("ERROR", f"the worker pool broke {MAX_BROKEN_POOLS} times: stopping. Lower "
                      f"--workers or ask for more memory. Records of unfinished simulations are "
                      f"left where they are ({self.path_to_tmp or self.path_to_batch}).")

    # ----------------------------------------------------------------------
    # The tasks (worker processes, or the main one with a single worker)
    # ----------------------------------------------------------------------
    def run_cells(self, i: int, cells: range) -> str | None:
        """Run a batch. A cell that raises does not stop the others: returns their tracebacks."""
        dataset, uid = self.list_datasets[i], self.list_hash[i]
        if self._bound_uid != uid:
            self._bind_filament(dataset["parameters"])
            self._bound_uid = uid
        directories = self._data_dirs(self._simulation_dir(i))
        totals = self._new_totals(dataset["parameters"], len(cells)) if self._add_up else None
        errors = []
        for cell in cells:
            try:
                sm.Simu(
                    cell_id=cell,
                    worker=ex.worker_id(),
                    uid=uid,
                    dataset=dataset,
                    genome=self.genome,
                    filament=self.filament,
                    donors=self.donors,
                    directories=directories,
                    make_plot=cell in self.cells_to_plots,
                    verbose=self._verbose,
                    totals=totals,
                ).run()
            except Exception:
                errors.append(traceback.format_exc())
        if totals is not None and totals.n:
            totals.save(batch_path(directories["trajs"], self.filament.name, cells[0]))
        return "\n".join(errors) or None

    def finish_simulation(self, i: int, complete: bool) -> None:
        simulation_dir = self._simulation_dir(i)
        aggregated = complete and self._aggregate
        if aggregated:
            ag.main(
                simu_dir=simulation_dir,
                plot_format=self.list_datasets[i]["plots"]["format"],
                verbose=self._verbose,
                kmerus_path=self._kmerus,
                # nothing left to run but this: the figures may use every core
                n_workers=self.n_workers if len(self.list_hash) == 1 else 1,
            )
        self._prune_and_compress(simulation_dir, self._data_dirs(simulation_dir), aggregated)

    # ----------------------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------------------
    def _new_totals(self, dparams: dict, n_cells: int) -> Totals:
        timepoints = kn.build_time_grid(dparams).n_timepoints
        return Totals([d.name for d in self.donors], n_cells, timepoints,
                      timepoints // int(dparams["capture_every"]), len(self.genome.bins_names),
                      self.genome.intra_bins_idx)

    def _simulation_dir(self, i: int) -> str:
        return os.path.join(self.path_to_tmp or self.path_to_batch, self.list_hash[i])

    @staticmethod
    def _data_dirs(base: str) -> dict[str, str]:
        """The directory tree of one simulation."""
        return {
            "simu": base,
            "records": os.path.join(base, "records"),
            "trajs": os.path.join(base, "records", "trajectories"),
            "stats": os.path.join(base, "records", "statistics"),
            "occup": os.path.join(base, "records", "occupancy"),
            "plots": os.path.join(base, "plots"),
        }

    @classmethod
    def _make_data_dirs(cls, base: str) -> dict[str, str]:
        """Create the directory tree of one simulation and return it."""
        data_dirs = cls._data_dirs(base)
        for path in data_dirs.values():
            os.makedirs(path, exist_ok=True)
        return data_dirs

    @staticmethod
    def _append_row_locked(tsv_path: str, row_df: pd.DataFrame) -> None:
        """Append a single-row DataFrame to a TSV under a POSIX lock (jobs may share it)."""
        os.makedirs(os.path.dirname(tsv_path), exist_ok=True)
        with open(tsv_path, "a+", buffering=1) as fh:
            fcntl.lockf(fh, fcntl.LOCK_EX)
            row_df.to_csv(fh, header=False, sep="\t", index=False)
            fcntl.lockf(fh, fcntl.LOCK_UN)

    def _prune_and_compress(self, simulation_dir: str, data_dirs: Dict[str, str],
                            aggregated: bool) -> None:
        """Apply the keep/remove policy and the optional archiving. The records of each cell
        are removed only if this simulation was `aggregated`: otherwise they are all there is."""
        if self._keep_traj and not self._compress:
            return

        if not self._keep_traj and not aggregated:
            _log("INFO", f"Individual records kept: they are removed only once aggregated. "
                         f"Run `sherpa aggregate` on {simulation_dir} later.")
        elif not self._keep_traj:
            for key, what in (("trajs", "trajectories (npz matrices)"),
                              ("stats", "statistics (json files)"),
                              ("occup", "occupancy (npz matrices)")):
                _log("PRUNE", f"Removing individual {what} ({data_dirs[key]})")
                arc.rmtree(data_dirs[key])

        if self._compress:
            _log("TAR", f"Compressing simulation folder: {simulation_dir}")
            arc.compress(folder=simulation_dir, rm=True)

        if self.path_to_tmp:
            archive_name = os.path.basename(simulation_dir) + ".tar"
            dest_path = os.path.join(self.path_to_batch, archive_name)
            start = time.time()
            shutil.move(os.path.join(self.path_to_tmp, archive_name), dest_path)
            _log("MOVE", f"Moved archive TMP -> BATCH: {dest_path} in {time.time() - start:.2f} s")

    def _bind_filament(self, dparams: dict) -> None:
        self.filament.bind_dataset_params(
            k_off1=dparams["k_off1"],
            k_dloop=dparams["k_dloop"],
            koff1_adj=dparams["koff1_adj"],
            l_commit=dparams["l_commit"],
            rdh54_per_kb=dparams["rdh54_per_kb"],
            rdh54_blocks_elongation=sm._as_bool(
                dparams.get("rdh54_blocks_elongation", True), "rdh54_blocks_elongation"),
            k_off2=dparams["k_off2"],
            k_dext=dparams["k_dext"],
            k_clip=dparams["k_clip"],
            l_flap=dparams["l_flap"],
            l_ref=dparams["l_ref"],
            l_half=dparams["l_half"],
            s_mm=dparams["s_mm"],
            time_grid=kn.build_time_grid(dparams),
        )
