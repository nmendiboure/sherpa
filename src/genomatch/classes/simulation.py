import os
import gc
import sys
import copy
import yaml
import shutil
import random
import tarfile
import cProfile
import traceback
import numpy as np
from mpi4py import MPI
from os.path import join
from datetime import datetime

import genomatch.classes.filament as fl
import genomatch.classes.protocol as pt
import genomatch.classes.genome as gn
import genomatch.classes.donor as dn
import genomatch.classes.track as tr
import genomatch.common.log as log
import genomatch.aggregate as agg
import genomatch.plot as plot

logger = log.logger

# MPI
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

WORK_REQUEST = 1
WORK = 2
TERMINATE = 3
ERROR = 4

DSB_CHR = 5
DSB_SITE = 116167


class Simu(object):

    _next_id = 0

    def __init__(self, protocol: dict, **kwargs):
        self.protocol: pt.SimuProtocol = pt.SimuProtocol()
        self.protocol.build(**protocol)
        self.filaments: list[fl.Filament] = []
        self.genome: gn.Genome = gn.Genome.default()
        self.donors: list[dn.Donor] = []
        self.barcode: str = self.protocol.make_barcode()
        self.location: str = ""
        self.id: int = Simu._next_id
        self.hicmap: np.array = np.array([], dtype=float)
        Simu._next_id += 1

        self._filaments_names = []
        self._filaments_sizes = []
        self._idx_to_filament: dict[int, str] = {}
        self._filament_to_idx: dict[str, int] = {}
        self._donors_names = []
        self._idx_to_donor: dict[int, str] = {}
        self._donor_to_idx: dict[str, int] = {}
        self._bins_names = []
        self._cells_to_plot: list[int] = []


    def set_genome(self, genome: gn.Genome):
        if not isinstance(genome, gn.Genome):
            logger.error("Genome must be a Genome object")
            sys.exit(1)
        self.genome = genome
        self._bins_names = list(self.genome.bins_to_idx.keys())

    def set_donors(self, args):
        for ii_a, arg in enumerate(args):
            if not isinstance(arg, dn.Donor):
                logger.error("Donor must be a Donor object")
                sys.exit(1)
            self.donors.append(arg)
            self._donors_names.append(arg.name)
            self._donor_to_idx[arg.name] = ii_a
            self._idx_to_donor[ii_a] = arg.name

    def set_filaments(self, args):
        for ii_a, arg in enumerate(args):
            if not isinstance(arg, fl.Filament):
                logger.error("Filament must be a Filament object")
                sys.exit(1)
            self.filaments.append(arg)
            self._filaments_names.append(arg.name)
            self._filament_to_idx[arg.name] = ii_a
            self._idx_to_filament[ii_a] = arg.name
            self._filaments_sizes.append(arg.size)

    def _make_logfile(self):
        """
        Create a logfile of the simulation parameters inside the simulation directory
        """

        simu_config_path = join(self.location, "simu-info.yaml")
        summary: dict = self.protocol.__dict__
        summary["filaments_names"] = self._filaments_names
        summary["filaments_sizes"] = self._filaments_sizes
        summary["donors_names"] = self._donors_names
        summary["genome"] = self.genome.name
        summary["bins"] = self._bins_names

        with open(simu_config_path, "w") as f:
            yaml.dump(summary, f, default_flow_style=False)

    def compress(self, rm=True):
        if not self.protocol.compress:
            return

        for f_name in self._filaments_names:
            records_dir = join(self.location, f_name, "records")
            plots_dir = join(self.location, f_name, "plots")
            with tarfile.open(join(self.location, f_name, 'records.tar.gz'), 'w:gz') as ts_tar:
                ts_tar.add(records_dir, arcname='')

            with tarfile.open(join(self.location, f_name, 'plots.tar.gz'), 'w:gz') as ts_tar:
                ts_tar.add(plots_dir, arcname='')

            if rm:
                shutil.rmtree(records_dir)
                shutil.rmtree(plots_dir)


    @staticmethod
    def make_seed(seed: int, sim_idx: int, flt_idx: int, cell_idx: int) -> int:
        """
        Create a unique seed for each simulation
        """
        seed = seed * 1e6
        sim_idx = sim_idx * 1e5
        flt_idx = flt_idx * 100

        unique_seed = seed + sim_idx + flt_idx + cell_idx
        return int(unique_seed)

    """
    #################################################################################################
    ####### #######                                                                   ####### #######
    #######                                   SIMULATION RUN                                  #######
    ####### #######                                                                   ####### #######
    #################################################################################################
    """

    def one_filament(self, filament: fl.Filament) -> None:
        # ALIAS
        if RANK == 0:
            logger.info(f"Scheduling filament {filament.name} for simulation")
            f_dir: str = join(self.location, filament.name)
            records_dir: str = join(f_dir, "records")
            plots_dir: str = join(f_dir, "plots")

            os.makedirs(f_dir, exist_ok=True)
            os.makedirs(records_dir, exist_ok=True)
            os.makedirs(plots_dir, exist_ok=True)
        else:
            f_dir = records_dir = plots_dir = ""

        # Broadcast shared data to all processes
        f_dir, records_dir, plots_dir = COMM.bcast((f_dir, records_dir, plots_dir), root=0)

        filament.occupancy = tr.Occupancy(
            n_tp=self.protocol.n_timepoints,
            capture=self.protocol.capture_every,
            flt_size=filament.size,
            flt_name=filament.name,
        )

        n_cells = self.protocol.n_cells
        status = MPI.Status()

        if SIZE == 1:
            # Single-process mode (no MPI distribution)
            for cell in range(n_cells):
                self.one_cell(filament, cell)

        else:
            if RANK == 0:
                # ----------------------------------------------------
                # MASTER process: responsible for distributing the work
                # ----------------------------------------------------
                task_list = list(range(n_cells))
                num_workers = SIZE - 1
                closed_workers = 0

                while closed_workers < num_workers:
                    # The master receives a message from any worker
                    data = COMM.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
                    source = status.Get_source()
                    tag = status.Get_tag()

                    if tag == WORK_REQUEST:
                        # A worker is requesting work
                        if task_list:
                            # Pop one cell index from the task list
                            next_task = task_list.pop(0)
                            COMM.send(next_task, dest=source, tag=WORK)
                        else:
                            # No more tasks left: instruct the worker to terminate
                            COMM.send(None, dest=source, tag=TERMINATE)

                    elif tag == TERMINATE:
                        # A worker has finished and is shutting down
                        closed_workers += 1

                    elif tag == ERROR:
                        # A worker encountered an exception
                        logger.error(f"[MASTER] Worker {source} crashed with traceback:\n{data}")

            else:
                # --------------------------------------------------
                # WORKER processes: request and process work in a loop
                # --------------------------------------------------
                while True:
                    try:
                        # Send a WORK_REQUEST to the master
                        COMM.send(None, dest=0, tag=WORK_REQUEST)
                        # Receive either a WORK assignment or a TERMINATE command
                        task = COMM.recv(source=0, tag=MPI.ANY_TAG, status=status)
                        tag = status.Get_tag()

                        if tag == WORK:
                            # We received a cell index to process
                            cell = task
                            self.one_cell(filament, cell)

                        elif tag == TERMINATE:
                            # The master signals that there's no more work
                            COMM.send(None, dest=0, tag=TERMINATE)
                            break

                    except Exception:
                        # Catch any other errors (MPI issues, etc.) and inform the master
                        full_trace = (
                            f"Simulation {self.barcode}, "
                            f"worker {RANK} crashed with traceback:"
                            f"\n{traceback.format_exc()}"
                        )

                        full_trace = traceback.format_exc()
                        COMM.send(full_trace, dest=0, tag=ERROR)
                        break

        # Optional: synchronize all ranks here, if desired
        COMM.Barrier()

        # Post-processing: only rank 0 performs this step
        if RANK == 0:
            logger.info(f"Finished running filament {filament.name}")
            logger.info(f"Running aggregated for filament {filament.name}")

        agg.aggregate_and_plot(
            simu_dir=self.location,
            f_name=filament.name,
            plot_format=self.protocol.plot_format,
            convolutions=None,
            log_scale=True,
            plots_list=self.protocol.plot_types
        )

    def one_cell(self, filament_read_only: fl.Filament, cell: int) -> None:
        logger.info(f"Process {RANK} : Started Running cell #{cell}")

        # ALIAS
        filament = copy.deepcopy(filament_read_only)
        n_timepoints: int = self.protocol.n_timepoints
        capture_every: int = self.protocol.capture_every

        dsb_bin_name = str(DSB_CHR) + ':' + str(DSB_SITE // self.genome.binsize * self.genome.binsize)
        dsb_bin_idx = self.genome.bins_to_idx[dsb_bin_name]
        
        records_dir: str = join(self.location, filament.name, "records")
        plots_dir: str = join(self.location, filament.name, "plots")

        # Unique SEED
        seed = self.make_seed(
            seed=self.protocol.seed,
            sim_idx=self.id,
            flt_idx=self._filament_to_idx[filament.name],
            cell_idx=cell
        )
        np.random.seed(seed)
        random.seed(seed)

        track = tr.SingleTrack(
            cell_id=cell,
            fil_name=filament.name,
            fil_size=filament.size,
            tp=n_timepoints,
            capture=capture_every,
            bins=self._bins_names,
            donors=self._donors_names,
            dsb_bin_idx=dsb_bin_idx
        )

        filament.set_proteins(
            self.protocol.n_rad54,
            self.protocol.n_rdh4,
            self.protocol.rad54_footprint,
            self.protocol.mm_rad54
        )

        t_start = filament.resection(
            n_timepoints=n_timepoints,
            exo1_speed_bph=self.protocol.exo1_speed_bph,
            tot_time_h=self.protocol.tot_time_h,
        )

        t_end = n_timepoints

        # Initially the filament is located near to DSB
        filament.move(0, self.hicmap, dsb_bin_idx, "proximal", track)
        filament.update_open_sites_full()
        h_trials, h_free, h_bound, h_ext, h_dloop, h_rpa = filament.get_total_trials(1, 1, 1, 2, 1)
        recombination = False

        r_move_array = np.random.rand(t_end - t_start + 1)
        r_move_idx = 0

        for t in range(t_start, t_end):
            track.actions["attempts"][t] = h_trials
            track.update_traj_matrix(t)

            p_kmer_sampling = h_free / h_trials
            p_fragment_disruption = (h_free + h_bound)/ h_trials
            p_extension = (h_free + h_bound + h_ext) / h_trials
            p_dloop_disruption = (h_free + h_bound + h_ext + h_dloop) / h_trials
            p_recombination = (h_free + h_bound + h_ext + h_dloop * 2) / h_trials

            r_move = r_move_array[r_move_idx]
            r_move_idx += 1
            if r_move < self.protocol.kdist and filament.location_type == "proximal":
                # Move the filament to a random bin
                new_bin_idx = int(random.random() * len(self._bins_names))
                new_location_type = "proximal" if new_bin_idx == dsb_bin_idx else "distal"
                filament.move(t, self.hicmap, new_bin_idx, new_location_type, track)

            elif r_move < self.protocol.kproxi and filament.location_type == "distal":
                # Move the filament back to the DSB site areas
                filament.move(t, self.hicmap, dsb_bin_idx, "proximal", track)

            r_trial_array = np.random.rand(h_trials)
            r_kon1_array = np.random.rand(h_trials)
            r_koff1_array = np.random.rand(h_trials)

            r_trial_idx = 0
            r_kon1_idx = 0
            r_koff1_idx = 0
            for h in range(h_trials):
                r_trial = r_trial_array[r_trial_idx]
                r_trial_idx += 1

                if r_trial < p_kmer_sampling:
                    if h_free > 0:
                        r_kon1 = r_kon1_array[r_kon1_idx]
                        r_kon1_idx += 1
                        if r_kon1 < self.protocol.kon1:
                            filament.kmer_sampling(
                                genome=self.genome,
                                t=t,
                                donors=self.donors,
                                track=track
                            )

                elif r_trial < p_fragment_disruption:
                    if h_bound > 0:
                        r_koff1 = r_koff1_array[r_koff1_idx]
                        r_koff1_idx += 1
                        if r_koff1 < self.protocol.koff1:
                            filament.fragment_disruption(
                                t=t,
                                r_koff1=r_koff1,
                                koff1=self.protocol.koff1,
                                track=track
                            )

                elif r_trial < p_extension:
                    filament.extension(
                        genome=self.genome,
                        track=track,
                        t=t,
                        crosslink_d=self.protocol.crosslink_density,
                        k_ext=self.protocol.kext,
                        mm_rad51_every=self.protocol.mm_rad51_every,
                        mm_rad54=self.protocol.mm_rad54
                    )

                elif r_trial < p_dloop_disruption:
                    filament.dloop_disruption(
                        t=t,
                        koff2=self.protocol.koff2,
                        crosslink_d=self.protocol.crosslink_density,
                        track=track
                    )

                elif r_trial < p_recombination:
                    recombination = filament.recombine(
                        donors=self.donors,
                        t=t,
                        kre=self.protocol.kre,
                        track=track
                    )

                    if recombination:
                        break
                else:
                    filament.bind_rad51_on_filament(kon2=self.protocol.kon2)

            if t % capture_every == 0:
                time_record = t // capture_every
                filament.update_records(
                    t=time_record,
                    genome=self.genome,
                    track=track,
                )

            h_trials, h_free, h_bound, h_ext, h_dloop, h_rpa = filament.get_total_trials(1, 1, 1, 2, 1)

            if recombination:
                break

        track.summarize()
        yaml_stat_path = join(records_dir, f"{filament.name}_track_stats_cell_{cell}.yaml")
        npz_traj_path = join(records_dir, f"{filament.name}_track_traj_cell_{cell}.npz")
        track.save_stat(yaml_stat_path)
        track.save_traj(npz_traj_path)

        if cell in self._cells_to_plot:
            logger.info(f"Process {RANK} : Plotting cell #{cell} trajectories")

            to_plot = self.protocol.plot_types

            # individual trajectory plot
            traj_attr: list[str] = [
                "n_bp_associated", "n_bp_homologous", "n_bp_heterologous",
                "kon1", "koff1", "koff2", "kext", "attempts"
            ]
            npz_traj = np.load(npz_traj_path, allow_pickle=True)
            for attr in traj_attr:
                if attr in to_plot:
                    plot.plot_trajectories(
                        mat=npz_traj[attr],
                        attr=attr,
                        filament_name=filament.name,
                        filament_size=filament.size,
                        cell_id=cell,
                        timepoints=n_timepoints,
                        outdir=plots_dir,
                        plot_format=self.protocol.plot_format
                    )

            # occupancy matrix
            occu_npz_path = join(records_dir, f"{filament.name}_occupancy_matrix_cell_{cell}.npz")
            filament.occupancy.save(
                c_id=cell,
                path=occu_npz_path,
                rad54mat=filament.rad54_matrix,
                rdh54mat=filament.rdh54_matrix
            )

            if "occupancy_states_cell" in to_plot:
                plot.plot_occupancy(occu_npz_path, plots_dir, self.protocol.plot_format)

            if "bins_contacts_cell" in to_plot:
                plot.plot_bins_heatmap(
                    mat=npz_traj["bins_contacts"],
                    attr=f"bins_contacts_cell_{cell}",
                    bins=self.genome.bins_names,
                    filament_name=filament.name,
                    plots_dir=plots_dir,
                    capture_every=capture_every,
                    timepoints=n_timepoints,
                    plot_format=self.protocol.plot_format
                )

        del filament
        del track
        gc.collect()
        logger.info(f"Process {RANK} : Finished running cell #{cell}")

    def run(self):
        # init
        if RANK == 0:
            os.makedirs(self.location, exist_ok=True)

            self._cells_to_plot = random.sample(
                range(self.protocol.n_cells),
                min(self.protocol.n_traj_cell, self.protocol.n_cells)
            )

            self._make_logfile()
            now = datetime.now()
            dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
            logger.info(f"Running simulation #{self.id} with barcode {self.barcode} -- {dt_string}")

            profiler = None
            if self.protocol.profiler:
                profiler = cProfile.Profile()
                profiler.enable()

        else:
            self._cells_to_plot = None
            self.filaments = None

        # Broadcast shared data to all processes
        self._cells_to_plot = COMM.bcast(self._cells_to_plot, root=0)
        self.filaments = COMM.bcast(self.filaments, root=0)

        # Run the simulation, per filament, per cell
        for filament in self.filaments:
            self.one_filament(filament)

        # Finalize
        if RANK == 0:
            if self.protocol.compress:
                logger.info("Compressing output files")
                self.compress(rm=True)

            if self.protocol.profiler:
                profiler.disable()
                profiler.dump_stats(join(self.location, self.barcode + '.prof'))

            now = datetime.now()
            dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
            logger.info(f"Finished simulation #{self.id} with barcode {self.barcode} -- {dt_string}")