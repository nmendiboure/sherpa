
import fcntl
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from typing import Any, Dict

import numpy as np
import pandas as pd
from mpi4py import MPI

import genomatch.aggregate as ag
import genomatch.classes.donor as dn
import genomatch.classes.filament as fl
import genomatch.classes.genome as ge
import genomatch.classes.simulation as sm
import genomatch.utils as ut

# ============================================================================
# MPI globals
# ============================================================================
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

WORK_REQUEST = 1
WORK = 2
TERMINATE = 3
ERROR = 4

# ============================================================================
# Orchestrator
# ============================================================================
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
            superun,
            n_managers,
            df_datasets,
            df_complete_path,
    ):
        # Inputs (keep original names)
        self.args: dict[str, Any]       = args
        self.list_datasets: list[dict]  = list_datasets
        self.list_hash: list[int]       = list_hash
        self.n_cells: int               = n_cells
        self.cells_to_plots: list[int]  = cells_to_plots
        self.genome: ge.Genome          = genome
        self.filament: fl.Filament      = filament
        self.donors: list[dn.Donor]     = donors
        self.path_to_batch: str         = path_to_batch
        self.path_to_tmp: str           = path_to_tmp
        self.superun: bool              = superun
        self.n_managers: int            = n_managers
        self.df_datasets: pd.DataFrame  = df_datasets
        self.df_complete_path: str      = df_complete_path

        # Flags (keep original arg keys)
        self._parallize_on: bool | str | None   = args.get("--parallelize-on", False)
        self._aggregate: bool                   = args.get("--aggregate", False)
        self._compress: bool                    = args.get("--compress", False)
        self._keep_all: bool                    = args.get("--keep-all", True)
        self._keep_all_traj: bool               = args.get("--keep-all-traj", False)
        self._keep_all_stats: bool              = args.get("--keep-all-stats", False)
        self._keep_all_occupancy: bool          = args.get("--keep-all-occupancy", False)

        # Verbosity (tuned per-mode)
        self._verbose: bool                     = False

        if self.path_to_tmp:
            if self._parallize_on == "cells" and RANK > 0:
                print(f"[ORC] :: [WARN ] :: [RANK{RANK}] : Be careful, usage of temporary path with "
                      f"cells-parallel MPI on MULTI-NODE won't work AT ALL.", flush=True)
                print(f"[ORC] :: [WARN ] :: [RANK{RANK}] : Make sure you are using only on node, "
                      f"or prioritize datasets-parallel MPI instead for more than 1 node.",
                      flush=True)

            # if a tmp path is provided, always compress to save space and gain transfer speed
            self._compress = True


    # ----------------------------------------------------------------------
    # Public entrypoint
    # ----------------------------------------------------------------------
    def run(self) -> None:
        if RANK == 0:
            start_time = time.time()
        else:
            start_time = None

        if  self._parallize_on == "cells":
            self._parallelize_on_cells()
        elif self._parallize_on == "datasets":
            self._parallelize_on_datasets()
        else:
            self._run_sequential()

        if RANK == 0:
            end_time = time.time()
            elapsed = end_time - start_time
            print(f"[ORC] :: [DONE ] :: [ALL] :: [RANK{RANK}] : All simulations completed in {elapsed:.2f} s", flush=True)


    # ----------------------------------------------------------------------------
    # Small utilities (kept minimal, no refactor)
    # ----------------------------------------------------------------------------
    @staticmethod
    def _make_data_dirs(base: str) -> dict[str, str]:
        """Create standard directory tree for one simulation and return the map."""
        data_dirs: dict[str, str] = {
            "simu": base,
            "records": os.path.join(base, "records"),
            "trajs": os.path.join(base, "records", "trajectories"),
            "stats": os.path.join(base, "records", "statistics"),
            "occup": os.path.join(base, "records", "occupancy"),
            "plots": os.path.join(base, "plots")
        }
        for _, path in data_dirs.items():
            os.makedirs(path, exist_ok=True)
        return data_dirs

    @staticmethod
    def _append_row_locked(tsv_path: str, row_df: pd.DataFrame) -> None:
        """Append a single-row DataFrame to a TSV with a simple POSIX lock."""
        # Create the file if missing so every rank can open it
        os.makedirs(os.path.dirname(tsv_path), exist_ok=True)
        with open(tsv_path, "a+", buffering=1) as fh:
            fcntl.lockf(fh, fcntl.LOCK_EX)
            # We write via pandas using the existing file descriptor path (simplest)
            row_df.to_csv(fh, header=False, sep="\t", index=False)
            fcntl.lockf(fh, fcntl.LOCK_UN)


    def _do_aggregation(self, dataset: dict, simulation_dir: str) -> None:
        if not self._aggregate:
            return

        # Cells-parallel: only rank 0 should prune/compress to avoid races on the same simulation folder.
        # Datasets-parallel: each rank owns a different folder -> do it locally.
        only_rank0 = (self._parallize_on == "cells" and SIZE > 1)
        if only_rank0 and RANK != 0:
            return

        plots_list = [
            "bins_contacts_aggregated",
            "bins_contacts_dloops_aggregated",
            "dlc_aggregated",
            "dloops_sizes_hist",
            "dloops_period_hist",
            "dloops_bins_hist",
        ]

        ag.main(
            simu_dir=simulation_dir,
            plots_list=plots_list,
            crosslinkers=dataset["plotting"]["crosslinkers"],
            plot_format=dataset["plotting"]["plot_format"],
            verbose=self._verbose,
        )

    def _prune_and_compress(self, simulation_dir: str, data_dirs: Dict[str, str]) -> None:

        """Apply keep/remove policy and optional compression."""
        trajs_dir = data_dirs["trajs"]
        stats_dir = data_dirs["stats"]
        occup_dir = data_dirs["occup"]

        to_keep = {
            "--keep-all-traj": self._keep_all or self._keep_all_traj,
            "--keep-all-stats": self._keep_all or self._keep_all_stats,
            "--keep-all-occupancy": self._keep_all or self._keep_all_occupancy,
        }

        deletion_tasks = [
            ("--keep-all-traj", trajs_dir, f"[ORC] :: [CLEAN] :: [RANK{RANK}] : Removing individual trajectories"),
            ("--keep-all-stats", stats_dir, f"[ORC] :: [CLEAN] :: [RANK{RANK}] : Removing individual statistics"),
            ("--keep-all-occupancy", occup_dir, f"[ORC] :: [CLEAN] :: [RANK{RANK}] : Removing individual occupancy"),
        ]

        # Cells-parallel: only rank 0 should prune/compress to avoid races on the same simulation folder.
        # Datasets-parallel: each rank owns a different folder -> do it locally.
        only_rank0 = (self._parallize_on == "cells" and SIZE > 1)

        if (not only_rank0) or (only_rank0 and RANK == 0):
            for flag, path, message in deletion_tasks:
                if not to_keep[flag]:
                    print(message, flush=True)
                    ut.rmtree(path)

            if self._compress:
                ut.compress(folder=simulation_dir, rm=True)
                # write extract.sh once per run (avoid concurrent overwrites)
                if RANK == 0:
                    extract_path = os.path.join(self.path_to_batch, "extract.sh")
                    if not os.path.exists(extract_path):
                        ut.write_extract_script(extract_path)

            if self.path_to_tmp:
                start_time = time.time()
                # Move compressed archive from tmp to batch
                archive_name = os.path.basename(simulation_dir) + ".tar.gz"
                src_path = os.path.join(self.path_to_tmp, archive_name)
                dest_path = os.path.join(self.path_to_batch, archive_name)
                shutil.move(src_path, dest_path)
                elapsed = time.time() - start_time
                print(f"[ORC] :: [MOVE ] :: [RANK{RANK}] : Moved archive from TMP to BATCH: {dest_path} in {elapsed:.2f} s", flush=True)

    # ----------------------------------------------------------------------
    # Parallelization on cells
    # ----------------------------------------------------------------------
    def _parallelize_on_cells(self):
        # Basic sanity: super-hierarchy needs at least 3 ranks to be useful

        # Record start time for the simulation run (without aggregation/pruning)
        if RANK == 0:
            start_time = time.time()
        else:
            start_time = None

        if self.superun and SIZE < 8 and RANK == 0:
            print(f"[ORC] :: [WARN] :: [RANK{RANK}] : super MPI requested but SIZE={SIZE}. This won't be efficient; "
                  f"Falling back to MPI classic", flush=True)
            self.superun = False


        for dataset, uid in zip(self.list_datasets, self.list_hash):
            if RANK == 0:
                print(f"[ORC] :: [START] :: [RUN] :: [RANK{RANK}] : [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] : "
                      f"Simulation {uid}", flush=True)

                if self.path_to_tmp:
                    print(f"[ORC] :: [INFO ] :: [RANK{RANK}] : Using TMP path: {self.path_to_tmp}", flush=True)
                    simulation_dir = os.path.join(self.path_to_tmp, f"{uid}")
                else:
                    simulation_dir = os.path.join(self.path_to_batch, f"{uid}")
                data_dirs = self._make_data_dirs(simulation_dir)

            else:
                data_dirs = {}

            data_dirs = COMM.bcast(data_dirs, root=0)
            simulation_dir = data_dirs["simu"]

            ###########################################################################
            # MPI SUPER HIERARCHICAL MASTER/MANAGER/WORKERS
            ###########################################################################
            self._verbose = False
            if self.superun:
                status = MPI.Status()

                if RANK == 0:
                    # ========== SUPER MASTER ==========
                    print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : It's a me Super-Master", flush=True)

                    # Decide how many managers you want (dynamically or fixed).
                    n_managers = min(self.n_managers, SIZE - 1)
                    print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : Got {n_managers} Managers", flush=True)

                    # Build a list of all ranks 1..SIZE-1 (excluding master rank 0).
                    all_ranks = list(range(1, SIZE))
                    # The first n_managers from that list become managers.
                    manager_ranks = all_ranks[:n_managers]
                    # The remaining ranks become potential workers.
                    workers_left = all_ranks[n_managers:]

                    print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : Got {len(workers_left)} Workers", flush=True)

                    # We partition the cells to simulate (0..n_cells-1) into n_managers sublists.
                    tasks_per_manager = np.array_split(list(range(self.n_cells)), n_managers)

                    # Distribute each sublist to each manager.
                    for manager_idx, mgr_rank in enumerate(manager_ranks):
                        manager_tasks = tasks_per_manager[manager_idx].tolist()
                        COMM.send(manager_tasks, dest=mgr_rank, tag=WORK)
                        print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : Sent {len(manager_tasks)} tasks to Manager {manager_idx}",
                              flush=True)

                    # Wait for all managers to finish.
                    for manager_idx, mgr_rank in enumerate(manager_ranks):
                        COMM.recv(source=mgr_rank, tag=TERMINATE)

                else:
                    # ========== ANY RANK != 0: AM I MANAGER OR WORKER? ==========

                    # We replicate the same logic to determine which ranks are managers, which are workers.
                    n_managers = min(self.n_managers, SIZE - 1)
                    all_ranks = list(range(1, SIZE))
                    manager_ranks = all_ranks[:n_managers]
                    workers_left = all_ranks[n_managers:]

                    # Check if I'm a manager.
                    if RANK in manager_ranks:
                        # ========== MANAGER ==========
                        my_manager_id = manager_ranks.index(RANK)

                        # We split the worker pool (workers_left) into n_managers groups.
                        # The final group may get extra leftover ranks if SIZE-1 isn't a multiple of n_managers.
                        workers_sublists = np.array_split(workers_left, n_managers)
                        my_workers = workers_sublists[my_manager_id].tolist()

                        # Receive my tasks from the super-master (rank 0).
                        manager_tasks_list = COMM.recv(source=0, tag=WORK)
                        print(
                            f"[ORC] :: [MPI  ] :: [RANK{RANK}] : MANAGER {my_manager_id} received {len(manager_tasks_list)} tasks for workers {my_workers}",
                            flush=True
                        )

                        tasks = manager_tasks_list.copy()
                        closed_workers = 0
                        num_workers = len(my_workers)

                        # This manager loops until all its workers have terminated (closed_workers == num_workers).
                        while closed_workers < num_workers:
                            data = COMM.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
                            source = status.Get_source()
                            tag = status.Get_tag()

                            if tag == WORK_REQUEST:
                                if tasks:
                                    next_task = tasks.pop(0)
                                    COMM.send(next_task, dest=source, tag=WORK)
                                else:
                                    COMM.send(None, dest=source, tag=TERMINATE)

                            elif tag == TERMINATE:
                                closed_workers += 1

                            elif tag == ERROR:
                                print(
                                    f"[ORC] :: [MPI  ] :: [RANK{RANK}] : MANAGER {my_manager_id}, Worker {source} crashed:\n{data}",
                                    file=sys.stderr,
                                    flush=True
                                )

                        # Inform the super-master that I'm done.
                        COMM.send(None, dest=0, tag=TERMINATE)
                        print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : MANAGER {my_manager_id} DONE.", flush=True)

                    else:
                        # ========== WORKER ==========
                        # Find which manager I'm assigned to. We'll again do the array_split logic.
                        workers_sublists = np.array_split(workers_left, n_managers)
                        my_manager_id = None
                        for i, sublst in enumerate(workers_sublists):
                            if RANK in sublst:
                                my_manager_id = i
                                break

                        if my_manager_id is None:
                            # If for some reason we didn't find a manager,
                            # let's just exit gracefully. (Shouldn't happen in normal usage.)
                            print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : not assigned to any manager, skipping...", flush=True)
                            COMM.Barrier()
                            return

                        my_manager_rank = manager_ranks[my_manager_id]

                        # Worker loop: request tasks, run simulation, etc.
                        try:
                            while True:
                                COMM.send(None, dest=my_manager_rank, tag=WORK_REQUEST)
                                task = COMM.recv(source=my_manager_rank, tag=MPI.ANY_TAG, status=status)
                                tag = status.Get_tag()

                                if tag == WORK:
                                    cell = task
                                    plot_cell = cell in self.cells_to_plots

                                    my_simu = sm.Simu(
                                        cell_id     =cell,
                                        rank        =RANK,
                                        uid         =uid,
                                        dataset     =dataset,
                                        genome      =self.genome,
                                        filament    =self.filament,
                                        donors      =self.donors,
                                        directories =data_dirs,
                                        make_plot   =plot_cell,
                                        verbose     =self._verbose,
                                    )
                                    my_simu.run()

                                elif tag == TERMINATE:
                                    COMM.send(None, dest=my_manager_rank, tag=TERMINATE)
                                    break

                        except (RuntimeError, ValueError, TypeError):
                            full_trace = traceback.format_exc()
                            COMM.send(full_trace, dest=my_manager_rank, tag=ERROR)

                # Make sure everyone reaches this point before exiting.
                COMM.Barrier()

            ###########################################################################
            # MPI CLASSIC MASTER/WORKERS
            ###########################################################################

            elif not self.superun and SIZE > 1:
                status = MPI.Status()
                self._verbose = True
                if RANK == 0:

                    task_list = list(range(self.n_cells))
                    num_workers = SIZE - 1
                    closed_workers = 0

                    print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : I'm the Master", flush=True)
                    print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : Number of workers: {num_workers}", flush=True)

                    while closed_workers < num_workers:
                        data = COMM.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
                        source = status.Get_source()
                        tag = status.Get_tag()

                        if tag == WORK_REQUEST:
                            if task_list:
                                next_task = task_list.pop(0)
                                COMM.send(next_task, dest=source, tag=WORK)
                            else:
                                COMM.send(None, dest=source, tag=TERMINATE)

                        elif tag == TERMINATE:
                            closed_workers += 1

                        elif tag == ERROR:
                            print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : Worker {source} crashed with traceback:\n {data}",
                                  file=sys.stderr,
                                  flush=True)


                else:
                    while True:
                        try:
                            COMM.send(None, dest=0, tag=WORK_REQUEST)
                            task = COMM.recv(source=0, tag=MPI.ANY_TAG, status=status)
                            tag = status.Get_tag()

                            if tag == WORK:
                                cell = task
                                plot_cell = cell in self.cells_to_plots
                                my_simu: sm.Simu = sm.Simu(
                                    cell_id=cell,
                                    rank=RANK,
                                    uid=uid,
                                    dataset=dataset,
                                    genome=self.genome,
                                    filament=self.filament,
                                    donors=self.donors,
                                    directories=data_dirs,
                                    make_plot=plot_cell,
                                    verbose=self._verbose,
                                )
                                my_simu.run()
                            elif tag == TERMINATE:
                                COMM.send(None, dest=0, tag=TERMINATE)
                                break

                        except (RuntimeError, ValueError, TypeError):
                            full_trace = traceback.format_exc()
                            COMM.send(full_trace, dest=0, tag=ERROR)
                            break

                COMM.Barrier()

            # All cells done for this simulation
            # Print completion message and enlapsed time
            if RANK == 0:
                end_time = time.time()
                elapsed = end_time - start_time
                print(f"[ORC] :: [DONE ] :: [RUN] :: [RANK{RANK}] : [{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] : "
                      f"Simulation {uid} {self.n_cells} cells all single run completed in {elapsed:.2f} s", flush=True)


            ###########################################################################
            # POST RUN : AGGREGATION + PRUNING + COMPRESSION + METADATA UPDATE
            ###########################################################################

            self._do_aggregation(dataset=dataset, simulation_dir=simulation_dir)
            self._prune_and_compress(simulation_dir=simulation_dir, data_dirs=data_dirs)

            if RANK == 0:
                end_time2 = time.time()
                elapsed2 = end_time2 - start_time
                row_to_write = self.df_datasets[self.df_datasets["uid"] == uid]
                self._append_row_locked(self.df_complete_path, row_to_write)
                print(f"[ORC] :: [DONE ] :: [ALL] :: [RANK{RANK}] : [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] : "
                      f"Simulation {uid} All Done. Took {elapsed2:.2f} s to complete all steps.", flush=True)


    def _parallelize_on_datasets(self):
        """
        Distribute *datasets* across ranks and run all cells of each assigned dataset locally.
        Mirrors `_parallelize_on_cells` but flips the parallelization axis.
        Supports both hierarchical "super" MPI (super-master / managers / workers) and classic MPI.
        """

        # Record start time for the simulation run (without aggregation/pruning)
        if RANK == 0:
            start_time = time.time()
        else:
            start_time = None

        n_datasets = len(self.list_datasets)
        if n_datasets == 0:
            if RANK == 0:
                print(f"[ORC] :: [WARN] :: [RANK{RANK}] : No datasets to run", flush=True)
            return

        if RANK == 0:
            print(f"[ORC] :: [INFO ] :: [RANK{RANK}] : Parallelizing on datasets: {n_datasets} dataset(s) to run", flush=True)

        ###########################################################################
        # MPI CLASSIC MASTER/WORKERS (NO NEED FOR SUPER-HIERARCHY HERE)
        ###########################################################################
        if SIZE > 1:
            self._verbose = False
            status = MPI.Status()
            if RANK == 0:
                task_list = list(range(n_datasets))
                num_workers = SIZE - 1
                closed_workers = 0

                print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : I'm the Master", flush=True)
                print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : Number of workers: {num_workers}", flush=True)

                while closed_workers < num_workers:
                    data = COMM.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
                    source = status.Get_source()
                    tag = status.Get_tag()

                    if tag == WORK_REQUEST:
                        if task_list:
                            next_task = task_list.pop(0)
                            COMM.send(next_task, dest=source, tag=WORK)
                        else:
                            COMM.send(None, dest=source, tag=TERMINATE)
                    elif tag == TERMINATE:
                        closed_workers += 1
                    elif tag == ERROR:
                        print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : Worker {source} crashed with traceback:\n {data}",
                            file=sys.stderr,
                            flush=True)

            else:
                while True:
                    try:
                        COMM.send(None, dest=0, tag=WORK_REQUEST)
                        task = COMM.recv(source=0, tag=MPI.ANY_TAG, status=status)
                        tag = status.Get_tag()

                        if tag == WORK:
                            i = task
                            dataset = self.list_datasets[i]
                            uid     = self.list_hash[i]

                            if self.path_to_tmp:
                                print(f"[ORC] :: [INFO ] :: [RANK{RANK}] : Using TMP path: {self.path_to_tmp}", flush=True)
                                simulation_dir = os.path.join(self.path_to_tmp, f"{uid}")
                            else:
                                simulation_dir = os.path.join(self.path_to_batch, f"{uid}")

                            data_dirs = self._make_data_dirs(simulation_dir)

                            print(f"[ORC] :: [START] :: [RUN] :: [RANK{RANK}] : [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] : "
                                  f"Simulation {uid}.", flush=True)

                            for cell in range(self.n_cells):
                                plot_cell = cell in self.cells_to_plots
                                my_simu: sm.Simu = sm.Simu(
                                    cell_id=cell,
                                    rank=RANK,
                                    uid=uid,
                                    dataset=dataset,
                                    genome=self.genome,
                                    filament=self.filament,
                                    donors=self.donors,
                                    directories=data_dirs,
                                    make_plot=plot_cell,
                                    verbose=self._verbose,
                                )
                                my_simu.run()

                            if RANK == 0:
                                end_time = time.time()
                                elapsed = end_time - start_time
                                print(f"[ORC] :: [DONE ] :: [RUN] :: [RANK{RANK}] : [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] : "
                                      f"Simulation {uid} {self.n_cells} cells all single run completed in {elapsed:.2f} s", flush=True)

                            self._do_aggregation(dataset=dataset, simulation_dir=simulation_dir)
                            self._prune_and_compress(simulation_dir=simulation_dir,data_dirs=data_dirs,)

                            row_to_write = self.df_datasets[self.df_datasets["uid"] == uid]
                            self._append_row_locked(self.df_complete_path, row_to_write)
                            if RANK == 0:
                                end_time2 = time.time()
                                elapsed2 = end_time2 - start_time
                                print(f"[ORC] :: [DONE ] :: [ALL] :: [RANK{RANK}] : [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] : "
                                      f"Simulation {uid} All Done. Took {elapsed2:.2f} s to complete all steps.", flush=True)

                        elif tag == TERMINATE:
                            COMM.send(None, dest=0, tag=TERMINATE)
                            break

                    except (RuntimeError, ValueError, TypeError):
                        full_trace = traceback.format_exc()
                        COMM.send(full_trace, dest=0, tag=ERROR)
                        break

            COMM.Barrier()
            return  # end classic MPI

    # ----------------------------------------------------------------------
    # Sequential
    # ----------------------------------------------------------------------
    def _run_sequential(self):
        start_time = time.time()
        self._verbose = True
        for dataset, uid in zip(self.list_datasets, self.list_hash):
            print(f"[ORC] :: [START] :: [RUN] :: [RANK{RANK}] : [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] :  Simulation {uid}", flush=True)
            simulation_dir = os.path.join(self.path_to_batch, f"{uid}")
            data_dirs = self._make_data_dirs(simulation_dir)

            # bcast keeps same pattern even when SIZE==1 (harmless)
            data_dirs = COMM.bcast(data_dirs, root=0)

            for cell in range(self.n_cells):
                plot_cell = cell in self.cells_to_plots
                my_simu: sm.Simu = sm.Simu(
                    cell_id=cell,
                    rank=RANK,
                    uid=uid,
                    dataset=dataset,
                    genome=self.genome,
                    filament=self.filament,
                    donors=self.donors,
                    directories=data_dirs,
                    make_plot=plot_cell,
                    verbose=self._verbose
                )
                my_simu.run()

            end_time = time.time()
            elapsed = end_time - start_time
            print(f"[ORC] :: [DONE ] :: [RUN] : [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] : "
                  f"Simulation {uid} {self.n_cells} cells all single run completed in {elapsed:.2f} s", flush=True)

            self._do_aggregation(dataset=dataset, simulation_dir=simulation_dir)

            row_to_write = self.df_datasets[self.df_datasets["uid"] == uid]
            self._append_row_locked(self.df_complete_path, row_to_write)

            print(f"[ORC] :: [DONE ] :: [RUN] : [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] : "
                  f"Simulation {uid}. {self.n_cells} cells all completed", flush=True)