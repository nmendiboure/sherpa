
import numpy as np
import traceback

import os
from datetime import datetime

import genomatch.classes.donor as dn
import genomatch.classes.filament as fl
import genomatch.classes.simulation as sm
import genomatch.classes.genome as ge
import genomatch.aggregate as ag
import genomatch.utils as ut
from mpi4py import MPI
import pandas as pd

# MPI
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

WORK_REQUEST = 1
WORK = 2
TERMINATE = 3
ERROR = 4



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
            path_to_outdir,
            superun,
            n_managers,
            df_datasets,
            df_complete_path,

    ):

        self.args: dict[str, any] = args
        self.list_datasets: list[dict]  = list_datasets
        self.list_hash: list[int]       = list_hash
        self.n_cells: int               = n_cells
        self.cells_to_plots: list[int]  = cells_to_plots
        self.genome: ge.Genome          = genome
        self.filament: fl.Filament      = filament
        self.donors: list[dn.Donor]     = donors
        self.path_to_outdir: str        = path_to_outdir
        self.superun: bool              = superun
        self.n_managers: int            = n_managers
        self.df_datasets: pd.DataFrame  = df_datasets
        self.df_complete_path: str      = df_complete_path


        self._parallize_on              = args["--parallelize-on"]
        self._aggregate                 = args["--aggregate"]
        self._compress                  = args["--compress"]
        self._keep_all                  = args["--keep-all"]
        self._keep_all_traj             = args["--keep-all-traj"]
        self._keep_all_stats            = args["--keep-all-stats"]
        self._keep_all_occupancy        = args["--keep-all-occupancy"]
        self._verbose: bool             = False

    def run(self):
        if  self._parallize_on == "cells":
            self._parallelize_on_cells()

        elif self._parallize_on  == "datasets":
            self._parallelize_on_datasets()

        else:
            self._run_sequential()



    def _parallelize_on_cells(self):
        for dataset, uid in zip(self.list_datasets, self.list_hash):
            if RANK == 0:
                print(f"[ORC] :: [START] :: [RUN] : Simulation {uid}", flush=True)
                simulation_dir = os.path.join(self.path_to_outdir, f"{uid}")
                data_dirs: dict[str, str] = {
                    "simu":     simulation_dir,
                    "records":  os.path.join(simulation_dir, "records"),
                    "trajs":    os.path.join(simulation_dir, "records", "trajectories"),
                    "stats":    os.path.join(simulation_dir, "records", "statistics"),
                    "occup":    os.path.join(simulation_dir, "records", "occupancy"),
                    "plots":    os.path.join(simulation_dir, "plots")
                }

                for _, path in data_dirs.items():
                    os.makedirs(path, exist_ok=True)

            else:
                data_dirs = {}

            data_dirs = COMM.bcast(data_dirs, root=0)
            simulation_dir = data_dirs["simu"]
            trajs_dir = data_dirs["trajs"]
            stats_dir = data_dirs["stats"]
            occup_dir = data_dirs["occup"]

            ###########################################################################
            # MPI SUPER HIERARCHICAL MASTER/MANAGER/WORKERS
            ###########################################################################
            self._verbose = False
            if self.superun:
                pass

                status = MPI.Status()

                if RANK == 0:
                    # ========== SUPER MASTER ==========
                    print("[ORC] :: [MPI  ] : Super-Master is RANK: 0", flush=True)

                    # Decide how many managers you want (dynamically or fixed).
                    n_managers = min(self.n_managers, SIZE - 1)
                    print(f"[ORC] :: [MPI  ] : Got {n_managers} Managers", flush=True)

                    # Build a list of all ranks 1..SIZE-1 (excluding master rank 0).
                    all_ranks = list(range(1, SIZE))
                    # The first n_managers from that list become managers.
                    manager_ranks = all_ranks[:n_managers]
                    # The remaining ranks become potential workers.
                    workers_left = all_ranks[n_managers:]

                    print(f"[ORC] :: [MPI  ] : Got {len(workers_left)} Workers", flush=True)

                    # We partition the cells to simulate (0..n_cells-1) into n_managers sublists.
                    tasks_per_manager = np.array_split(list(range(self.n_cells)), n_managers)

                    # Distribute each sublist to each manager.
                    for manager_idx, mgr_rank in enumerate(manager_ranks):
                        manager_tasks = tasks_per_manager[manager_idx].tolist()
                        COMM.send(manager_tasks, dest=mgr_rank, tag=WORK)
                        print(f"[ORC] :: [MPI  ] : Sent {len(manager_tasks)} tasks to Manager {manager_idx} (RANK: {mgr_rank})",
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
                            f"[ORC] :: [MPI  ] : MANAGER {my_manager_id} RANK {RANK} received {len(manager_tasks_list)} tasks for workers {my_workers}",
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
                                    f"[ORC] :: [MPI  ] : MANAGER {my_manager_id}, Worker {source} crashed:\n{data}", flush=True
                                )

                        # Inform the super-master that I'm done.
                        COMM.send(None, dest=0, tag=TERMINATE)
                        print(f"[ORC] :: [MPI  ] : MANAGER {my_manager_id} RANK: {RANK} DONE.", flush=True)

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
                            print(f"[ORC] :: [MPI  ] : RANK: {RANK} not assigned to any manager, skipping...", flush=True)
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

                    print("[ORC] :: [MPI  ] : Master is RANK 0", flush=True)
                    print(f"[ORC] :: [MPI  ] : Number of workers: {num_workers}", flush=True)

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
                            print(f"[ORC] :: [MPI  ] : Worker {source} crashed with traceback:\n {data}", flush=True)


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

            if RANK == 0:
                print(f"[ORC] :: [DONE ] :: [RUN] : Simulation {uid}. {self.n_cells} cells all completed", flush=True)


            ###########################################################################
            # AGGREGATION
            ###########################################################################

            if self.args["--aggregate"]:
                ag.main(
                    simu_dir=simulation_dir,
                    plots_list=[
                        "bins_contacts_aggregated",
                        "bins_contacts_dloops_aggregated",
                        "dlc_aggregated",
                        "dloops_sizes_hist",
                        "dloops_period_hist",
                        "dloops_bins_hist",
                    ],
                    convolutions=dataset["plotting"]["convolutions"],
                    plot_format=dataset["plotting"]["plot_format"],
                    force=True,
                )

            # Define what to keep
            to_keep = {
                "--keep-all-traj": self.args["--keep-all"] or self.args["--keep-all-traj"],
                "--keep-all-stats": self.args["--keep-all"] or self.args["--keep-all-stats"],
                "--keep-all-occupancy": self.args["--keep-all"] or self.args["--keep-all-occupancy"]
            }

            # Define paths and deletion logic
            deletion_tasks = [
                ("--keep-all-traj", trajs_dir, "Removing individual trajectories", True, 24),
                ("--keep-all-stats", stats_dir, "Removing individual statistics", True, 12),
                ("--keep-all-occupancy", occup_dir, "Removing individual occupancy", False, 0)
            ]

            # Perform deletions
            if RANK == 0:
                for flag, path, message, use_parallel, max_ranks in deletion_tasks:
                    if not to_keep[flag]:
                        print(message, flush=True)
                        ut.rmtree(path)

            # If compressing, do it only on the master node
            COMM.Barrier()
            if RANK == 0 and self.args["--compress"]:
                ut.compress(folder=simulation_dir, rm=True)
                ut.write_extract_script(os.path.join(self.path_to_outdir, "extract.sh"))

            if RANK == 0:
                row_to_write = self.df_datasets[self.df_datasets["uid"] == uid]
                row_to_write.to_csv(
                    self.df_complete_path,
                    mode='a',
                    header=False,
                    sep='\t',
                    index=False
                )
                print(f"[ORC] :: [DONE ] :: [RUN] : Simulation {uid} marked as complete in {self.df_complete_path}", flush=True)

            if RANK == 0:
                print(f"[ORC] :: [DONE ] : {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

    def _parallelize_on_datasets(self):
        """
        Distribute *datasets* across ranks and run all cells of each assigned dataset locally.
        Mirrors `_parallelize_on_cells` but flips the parallelization axis.
        Supports both hierarchical "super" MPI (super-master / managers / workers) and classic MPI.
        """
        n_datasets = len(self.list_datasets)
        if n_datasets == 0:
            if RANK == 0:
                print("[ORC] :: [WARN] : No datasets to run", flush=True)
            return

        if RANK == 0:
            print(f"[ORC] :: [INFO ] : Parallelizing on datasets: {n_datasets} dataset(s) to run", flush=True)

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

                print("[ORC] :: [MPI  ] : Master is RANK 0", flush=True)
                print(f"[ORC] :: [MPI  ] : Number of workers: {num_workers}", flush=True)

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
                        print(f"[ORC] :: [MPI  ] : Worker {source} crashed with traceback:\n {data}", flush=True)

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

                            simulation_dir = os.path.join(self.path_to_outdir, f"{uid}")
                            data_dirs: dict[str, str] = {
                                "simu":     simulation_dir,
                                "records":  os.path.join(simulation_dir, "records"),
                                "trajs":    os.path.join(simulation_dir, "records", "trajectories"),
                                "stats":    os.path.join(simulation_dir, "records", "statistics"),
                                "occup":    os.path.join(simulation_dir, "records", "occupancy"),
                                "plots":    os.path.join(simulation_dir, "plots")
                            }
                            for _, path in data_dirs.items():
                                os.makedirs(path, exist_ok=True)

                            print(f"[ORC] :: [START] :: [RUN] : Simulation {uid}. (RANK {RANK})", flush=True)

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

                            trajs_dir = data_dirs["trajs"]
                            stats_dir = data_dirs["stats"]
                            occup_dir = data_dirs["occup"]

                            if self.args["--aggregate"]:
                                ag.main(
                                    simu_dir=simulation_dir,
                                    plots_list=[
                                        "bins_contacts_aggregated",
                                        "bins_contacts_dloops_aggregated",
                                        "dlc_aggregated",
                                        "dloops_sizes_hist",
                                        "dloops_period_hist",
                                        "dloops_bins_hist",
                                    ],
                                    convolutions=dataset["plotting"]["convolutions"],
                                    plot_format=dataset["plotting"]["plot_format"],
                                    force=True,
                                    use_mpi=False,
                                    verbose=self._verbose,
                                )

                            to_keep = {
                                "--keep-all-traj": self.args["--keep-all"] or self.args["--keep-all-traj"],
                                "--keep-all-stats": self.args["--keep-all"] or self.args["--keep-all-stats"],
                                "--keep-all-occupancy": self.args["--keep-all"] or self.args["--keep-all-occupancy"]
                            }
                            deletion_tasks = [
                                ("--keep-all-traj", trajs_dir),
                                ("--keep-all-stats", stats_dir),
                                ("--keep-all-occupancy", occup_dir),
                            ]
                            for flag, path in deletion_tasks:
                                if not to_keep[flag]:
                                    ut.rmtree(path)

                            if self.args["--compress"]:
                                ut.compress(folder=simulation_dir, rm=True)
                                ut.write_extract_script(os.path.join(self.path_to_outdir, "extract.sh"))

                            row_to_write = self.df_datasets[self.df_datasets["uid"] == uid]
                            row_to_write.to_csv(
                                self.df_complete_path,
                                mode='a',
                                header=False,
                                sep='\t',
                                index=False
                            )
                            print(f"[ORC] :: [DONE ] :: [RUN] : Simulation {uid}. {self.n_cells} cells all completed", flush=True)

                        elif tag == TERMINATE:
                            COMM.send(None, dest=0, tag=TERMINATE)
                            break

                    except (RuntimeError, ValueError, TypeError):
                        full_trace = traceback.format_exc()
                        COMM.send(full_trace, dest=0, tag=ERROR)
                        break

            COMM.Barrier()
            return  # end classic MPI

    def _run_sequential(self):
        self._verbose = True
        for dataset, uid in zip(self.list_datasets, self.list_hash):
            print(f"[ORC] :: [START] :: [RUN] : Simulation {uid}", flush=True)
            simulation_dir = os.path.join(self.path_to_outdir, f"{uid}")
            data_dirs: dict[str, str] = {
                "simu":     simulation_dir,
                "records":  os.path.join(simulation_dir, "records"),
                "trajs":    os.path.join(simulation_dir, "records", "trajectories"),
                "stats":    os.path.join(simulation_dir, "records", "statistics"),
                "occup":    os.path.join(simulation_dir, "records", "occupancy"),
                "plots":    os.path.join(simulation_dir, "plots")
            }

            for _, path in data_dirs.items():
                os.makedirs(path, exist_ok=True)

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

            print(f"[ORC] :: [DONE ] :: [RUN] : Simulation {uid}. {self.n_cells} cells all completed", flush=True)