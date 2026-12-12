
import fcntl
import os
import shutil
import time
import traceback
from datetime import datetime
from typing import Any, Dict

import pandas as pd
from mpi4py import MPI

import sherpa.aggregate as ag
import sherpa.classes.donor as dn
import sherpa.classes.filament as fl
import sherpa.classes.genome as ge
import sherpa.classes.kinetics as kn
import sherpa.classes.simulation as sm
import sherpa.utils as ut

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
            df_datasets,
            df_complete_path,
    ):
        # Inputs (keep original names)
        self.args: Any                  = args   # argparse.Namespace of `run` or `profile`
        self.list_datasets: list[dict]  = list_datasets
        self.list_hash: list[int]       = list_hash
        self.n_cells: int               = n_cells
        self.cells_to_plots: list[int]  = cells_to_plots
        self.genome: ge.Genome          = genome
        self.filament: fl.Filament      = filament
        self.donors: list[dn.Donor]     = donors
        self.path_to_batch: str         = path_to_batch
        self.path_to_tmp: str           = path_to_tmp
        self.df_datasets: pd.DataFrame  = df_datasets
        self.df_complete_path: str      = df_complete_path

        # Flags (keep original arg keys)
        # `profile` declares neither -P, -C nor -K: it runs sequentially and keeps everything
        self._parallize_on: str | None          = getattr(args, "parallelize_on", None)
        self._aggregate: bool                   = getattr(args, "aggregate", False)
        self._compress: bool                    = getattr(args, "compress", False)
        self._keep_traj: bool                   = getattr(args, "keep_traj", True)
        self._kmerus: str | None                = getattr(args, "kmerus", None)


        # Verbosity (tuned per-mode)
        self._verbose: bool                     = False

        # Simulations a worker crashed on (kept on the master): neither aggregated nor
        # marked completed, so `run -E completed_datasets.tsv` runs them again
        self._failed_uids: list[str]            = []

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
    def run(self) -> list[str]:
        """Run every simulation. Returns, on every rank, the uids a worker crashed on."""
        if RANK == 0:
            start_time = time.time()
        else:
            start_time = None

        # The master/workers schemes need at least one worker besides rank 0: on a single
        # process they would simulate nothing, so -P falls back to the sequential loop.
        parallelize_on = self._parallize_on
        if parallelize_on in ("cells", "datasets") and SIZE == 1:
            print(f"[ORC] :: [WARN ] :: [RANK{RANK}] : -P {parallelize_on} needs mpiexec -n >= 2; "
                  f"single process, running sequentially.", flush=True)
            parallelize_on = None

        if parallelize_on == "cells":
            self._parallelize_on_cells()
        elif parallelize_on == "datasets":
            self._parallelize_on_datasets()
        else:
            self._run_sequential()

        failed = COMM.bcast(self._failed_uids, root=0)

        if RANK == 0:
            end_time = time.time()
            elapsed = end_time - start_time
            if failed:
                print(f"[ORC] :: [ERROR] :: [ALL] :: [RANK{RANK}] : {len(failed)}/{len(self.list_hash)} "
                      f"simulation(s) failed (tracebacks above), neither aggregated nor written to "
                      f"completed_datasets.tsv: {' '.join(failed)}. Run again with "
                      f"-E completed_datasets.tsv to redo only them.", flush=True)
            print(f"[ORC] :: [DONE ] :: [ALL] :: [RANK{RANK}] : All simulations completed in {elapsed:.2f} s", flush=True)
        return failed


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

        ag.main(
            simu_dir=simulation_dir,
            plot_format=dataset["plots"]["format"],
            verbose=self._verbose,
            kmerus_path=self._kmerus,
        )

    def _prune_and_compress(self, simulation_dir: str, data_dirs: Dict[str, str],
                            aggregated: bool) -> None:
        """Apply keep/remove policy and optional compression. The records of each cell are
        removed only if this simulation was `aggregated`: otherwise they are all there is."""
        trajs_dir = data_dirs["trajs"]
        stats_dir = data_dirs["stats"]
        occup_dir = data_dirs["occup"]

        # Nothing to prune/compress
        if self._keep_traj and not self._compress and not self.path_to_tmp:
            return

        # In cells-parallel mode, only rank 0 performs filesystem operations
        if self._parallize_on == "cells" and SIZE > 1 and RANK != 0:
            return

        # ---- Prune outputs: only once they are aggregated, or they would be lost ----
        if not self._keep_traj and not aggregated:
            print(f"[ORC] :: [INFO ] :: [RANK{RANK}] : Individual records kept: they are removed "
                  f"only once aggregated. Run `sherpa aggregate` on {simulation_dir} later.",
                  flush=True)
        elif not self._keep_traj:
            targets = (
                (trajs_dir, "Removing individual trajectories (npz matrices)"),
                (stats_dir, "Removing individual statistics (json files)"),
                (occup_dir, "Removing individual occupancy (npz matrices)"),
            )

            for path, message in targets:
                print(f"[ORC] :: [PRUNE] :: [RANK{RANK}] : {message} ({path})", flush=True)
                ut.rmtree(path)

        # ---- Compress simulation folder (once) ----
        if self._compress:
            print(f"[ORC] :: [TAR  ] :: [RANK{RANK}] : Compressing simulation folder: {simulation_dir}", flush=True)
            ut.compress(folder=simulation_dir, rm=True)

            # Write extract.sh once per run (avoid concurrent overwrites)
            if RANK == 0:
                extract_path = os.path.join(self.path_to_batch, "extract.sh")
                if not os.path.exists(extract_path):
                    ut.write_extract_script(extract_path)
                    print(f"[ORC] :: [SCRIPT] :: [RANK{RANK}] : Wrote extract helper: {extract_path}", flush=True)

        # ---- Move archive from TMP to BATCH (once) ----
        if self.path_to_tmp:
            archive_name = os.path.basename(simulation_dir) + ".tar"
            src_path = os.path.join(self.path_to_tmp, archive_name)
            dest_path = os.path.join(self.path_to_batch, archive_name)

            start_time = time.time()
            shutil.move(src_path, dest_path)
            elapsed = time.time() - start_time

            print(
                f"[ORC] :: [MOVE ] :: [RANK{RANK}] : Moved archive TMP -> BATCH: {dest_path} "
                f"in {elapsed:.2f} s",
                flush=True,
            )

    def _bind_filament(self, dparams: dict) -> None:
        self.filament.bind_dataset_params(
            k_off1=dparams["k_off1"],
            k_dloop=dparams["k_dloop"],
            koff1_adj=dparams["koff1_adj"],
            l_commit=dparams["l_commit"],
            rdh54_per_kb=dparams["rdh54_per_kb"],
            rdh54_blocks_elongation=sm._as_bool(
                dparams.get("rdh54_blocks_elongation", True), "rdh54_blocks_elongation"),
            k_dext=dparams["k_dext"],
            k_clip=dparams["k_clip"],
            l_flap=dparams["l_flap"],
            l_mid=dparams["l_mid"],
            l_half=dparams["l_half"],
            reject_stringency_S=dparams.get("reject_stringency_S", 1.0),
            time_grid=kn.build_time_grid(dparams),
        )

    # ----------------------------------------------------------------------
    # Parallelization on cells
    # ----------------------------------------------------------------------
    def _parallelize_on_cells(self):
        # Record start time for the simulation run (without aggregation/pruning)
        if RANK == 0:
            start_time = time.time()
        else:
            start_time = None

        for dataset, uid in zip(self.list_datasets, self.list_hash):
            # Bind per-dataset filament tables on every rank (each rank has its
            # own filament copy after the initial bcast). Cheap; few KB.
            dparams = dataset["parameters"]
            self._bind_filament(dparams)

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
            # MPI CLASSIC MASTER/WORKERS
            ###########################################################################
            self._verbose = False
            if SIZE > 1:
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
                            print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : Worker {source} crashed on "
                                  f"simulation {uid} with traceback:\n {data}", flush=True)
                            # a crashed worker leaves its loop and sends nothing more: count it as closed,
                            # or the master waits for it forever
                            closed_workers += 1
                            if uid not in self._failed_uids:
                                self._failed_uids.append(uid)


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

                        except Exception:  # any error: the master must hear of it, or it waits forever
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

            # A cell missing: the simulation is not aggregated (its curves would be computed on
            # fewer cells than n_cells) nor marked completed. It is still archived and moved,
            # so its records are not lost with the node's scratch.
            failed = COMM.bcast(uid in self._failed_uids, root=0)
            if failed:
                if RANK == 0:
                    print(f"[ORC] :: [ERROR] :: [RUN] :: [RANK{RANK}] : Simulation {uid} incomplete: "
                          f"not aggregated, not marked completed.", flush=True)
                self._prune_and_compress(simulation_dir=simulation_dir, data_dirs=data_dirs,
                                         aggregated=False)
                continue

            self._do_aggregation(dataset=dataset, simulation_dir=simulation_dir)
            self._prune_and_compress(simulation_dir=simulation_dir, data_dirs=data_dirs,
                                     aggregated=self._aggregate)

            if RANK == 0:
                end_time2 = time.time()
                elapsed2 = end_time2 - start_time
                row_to_write = self.df_datasets[self.df_datasets["uid"] == uid]
                self._append_row_locked(self.df_complete_path, row_to_write)
                print(f"[ORC] :: [DONE ] :: [ALL] :: [RANK{RANK}] : [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] : "
                      f"Simulation {uid} All Done. Took {elapsed2:.2f} s to complete all steps.", flush=True)


    # ----------------------------------------------------------------------
    # Parallelization on datasets
    # ----------------------------------------------------------------------
    def _parallelize_on_datasets(self):
        """
        Distribute *datasets* across ranks and run all cells of each assigned dataset locally.
        Mirrors `_parallelize_on_cells` but flips the parallelization axis.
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
        # MPI CLASSIC MASTER/WORKERS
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
                        failed_uid, trace = data
                        print(f"[ORC] :: [MPI  ] :: [RANK{RANK}] : Worker {source} crashed on "
                              f"simulation {failed_uid} with traceback:\n {trace}", flush=True)
                        # a crashed worker leaves its loop and sends nothing more: count it as closed,
                        # or the master waits for it forever
                        closed_workers += 1
                        if failed_uid is not None and failed_uid not in self._failed_uids:
                            self._failed_uids.append(failed_uid)

            else:
                while True:
                    uid = None   # the simulation this worker holds, named if it crashes
                    try:
                        COMM.send(None, dest=0, tag=WORK_REQUEST)
                        task = COMM.recv(source=0, tag=MPI.ANY_TAG, status=status)
                        tag = status.Get_tag()

                        if tag == WORK:
                            i = task
                            dataset = self.list_datasets[i]
                            uid     = self.list_hash[i]

                            dparams = dataset["parameters"]
                            self._bind_filament(dparams)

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
                            self._prune_and_compress(simulation_dir=simulation_dir, data_dirs=data_dirs,
                                                     aggregated=self._aggregate)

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

                    except Exception:  # any error: the master must hear of it, or it waits forever
                        COMM.send((uid, traceback.format_exc()), dest=0, tag=ERROR)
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
            dparams = dataset["parameters"]
            self._bind_filament(dparams)

            print(f"[ORC] :: [START] :: [RUN] :: [RANK{RANK}] : [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] :  Simulation {uid}", flush=True)
            simulation_dir = os.path.join(self.path_to_tmp or self.path_to_batch, f"{uid}")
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
            self._prune_and_compress(simulation_dir=simulation_dir, data_dirs=data_dirs,
                                     aggregated=self._aggregate)

            row_to_write = self.df_datasets[self.df_datasets["uid"] == uid]
            self._append_row_locked(self.df_complete_path, row_to_write)

            print(f"[ORC] :: [DONE ] :: [RUN] : [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] : "
                  f"Simulation {uid}. {self.n_cells} cells all completed", flush=True)