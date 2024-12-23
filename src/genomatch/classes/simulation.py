import os
import gc
import sys
import copy
# import time
import numpy
import shutil
import random
import tarfile
import cProfile

from os.path import join
from datetime import datetime
from tqdm.auto import tqdm


import numpy as np
from mpi4py import MPI

import genomatch.classes.genome as gn
import genomatch.classes.donor as dn
import genomatch.classes.filament as fl
import genomatch.classes.protocol as pt
import genomatch.classes.track as tr
import genomatch.common.log as log
import genomatch.core as core
import genomatch.postprocess as pp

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

    def __init__(self, params: dict):
        self.protocol: pt.SimuProtocol = pt.SimuProtocol()
        self.protocol.build(**params)
        self.filaments: list[fl.Filament] = []
        self.genome: gn.Genome = gn.Genome.default()
        self.donors: list[dn.Donor] = []
        self.dirs: dict[str, str] = {}
        self.barcode: str = self.protocol.make_barcode()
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

        self._tdqm: dict[str, tqdm] = {}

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

    def make_logfile(self):
        """
        Create a logfile of the simulation parameters inside the simulation directory
        """

        simu_protocol_path = join(self.dirs['simu'], "simu-params.txt")
        simu_protocol = open(simu_protocol_path, "w")

        simu_protocol.write(f'kon\t{self.protocol.kon}\n')
        simu_protocol.write(f'kon2\t{self.protocol.kon2}\n')
        simu_protocol.write(f'kext\t{self.protocol.kext}\n')
        simu_protocol.write(f'koff1\t{self.protocol.koff1}\n')
        simu_protocol.write(f'koff2\t{self.protocol.koff2}\n')
        simu_protocol.write(f'kre2\t{self.protocol.kre}\n')
        simu_protocol.write(f'kdist\t{self.protocol.kdist}\n')
        simu_protocol.write(f'kproxi\t{self.protocol.kproxi}\n')
        simu_protocol.write(f'n_rad54\t{self.protocol.n_rad54}\n')
        simu_protocol.write(f'n_rdh4\t{self.protocol.n_rdh4}\n')
        simu_protocol.write(f'rad54_footprint\t{self.protocol.rad54_footprint}\n')
        simu_protocol.write(f'mm_rad54\t{self.protocol.mm_rad54}\n')
        simu_protocol.write(f'mm_rad51\t{self.protocol.mm_rad51}\n')

    def _build_dirs(self):
        """
        Construct all the needed directories to store data and results
        By default the name / id of the simulation is the concatenation
        of its main parameters values
        """

        self.dirs['simu'] = join(self.dirs['batch'], self.barcode)
        self.dirs['records'] = join(self.dirs['simu'], 'records')
        self.dirs['plots'] = join(self.dirs['simu'], 'plots')

        os.makedirs(self.dirs['simu'], exist_ok=True)
        os.makedirs(self.dirs['records'], exist_ok=True)
        os.makedirs(self.dirs['plots'], exist_ok=True)
        self.make_logfile()

    def _build_tqdm(self):
        #  Whole simulation Progressbars
        self._tdqm["n"] = tqdm(
            total=self.protocol.n_cells * len(self.filaments) * self.protocol.n_timepoints,
            position=0,
            desc='Simulation',
            leave=True,
            colour='yellow',
            bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

        #  Cell Progressbar
        self._tdqm["c"] = tqdm(
            total=self.protocol.n_cells,
            position=1,
            desc='Cell',
            leave=True,
            colour='green',
            bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

        #  Filament Progressbar
        self._tdqm["f"] = tqdm(
            total=len(self.filaments),
            position=2,
            desc='Filament',
            leave=True,
            colour='blue',
            bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

        #  Time step Progressbar
        # self._tdqm["t"] = [tqdm(
        #     total=self.protocol.n_timepoints,
        #     position=3,
        #     desc='Time point',
        #     leave=True,
        #     colour='red',
        #     bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')
        # ] * (SIZE - 1)


    def compress(self):
        if not self.protocol.compress:
            return

        with tarfile.open(join(self.dirs['simu'], 'records.tar.gz'), 'w:gz') as ts_tar:
            ts_tar.add(self.dirs['records'], arcname='')

        with tarfile.open(join(self.dirs['simu'], 'plots.tar.gz'), 'w:gz') as ts_tar:
            ts_tar.add(self.dirs['plots'], arcname='')

        shutil.rmtree(self.dirs['records'])
        shutil.rmtree(self.dirs['plots'])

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
            # if self.protocol.taqaddum:
            #     self._c_bar.reset()

            for cell in range(n_cells):
                self.one_cell(filament, cell)
                # if self.protocol.taqaddum:
                #     self._c_bar.update(1)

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
                        logger.error(f"[MASTER] Worker {source} crashed: {data}")

            else:
                # --------------------------------------------------
                # WORKER processes: request and process work in a loop
                # --------------------------------------------------
                # if self.protocol.taqaddum:
                #     self._c_bar.reset()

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
                            try:
                                self.one_cell(filament, cell)
                                # if self.protocol.taqaddum:
                                #     self._c_bar.update(1)
                            except Exception as e:
                                # If there's an error during cell processing, inform the master
                                COMM.send(str(e), dest=0, tag=ERROR)
                                # Break out of the loop so we don't continue requesting work
                                break

                        elif tag == TERMINATE:
                            # The master signals that there's no more work
                            COMM.send(None, dest=0, tag=TERMINATE)
                            break

                    except Exception as e:
                        # Catch any other errors (MPI issues, etc.) and inform the master
                        COMM.send(str(e), dest=0, tag=ERROR)
                        break

        # Optional: synchronize all ranks here, if desired
        COMM.Barrier()

        # Post-processing: only rank 0 performs this step
        if RANK == 0:
            logger.info(f"Process {RANK} :")
            logger.info(f"Finished running filament {filament.name}")
            logger.info(f"Running post-processing on filament {filament.name}")
            logger.info(f"Aggregating and plotting data for filament {filament.name}")

        pp.aggregate_and_plot(
            self.dirs['records'],
            self.dirs['plots'],
            self.protocol.plot_traj_list,
            self.protocol.plot_format
        )


    def one_cell(self, filament_read_only: fl.Filament, cell: int) -> None:
        if SIZE > 1 and not self.protocol.taqaddum:
            logger.info(f"Running cell {cell} on process {RANK}")

        # ALIAS
        filament = copy.deepcopy(filament_read_only)
        n_timepoints: int = self.protocol.n_timepoints
        capture_every: int = self.protocol.capture_every

        dsb_bin_name = str(DSB_CHR) + ':' + str(DSB_SITE // self.genome.binsize * self.genome.binsize)
        dsb_bin_idx = self.genome.bins_to_idx[dsb_bin_name]

        # Unique SEED
        seed = self.make_seed(
            seed=self.protocol.seed,
            sim_idx=self.id,
            flt_idx=self._filament_to_idx[filament.name],
            cell_idx=cell
        )
        numpy.random.seed(seed)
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

        recombination = False
        h_trials, h_free, h_bound, h_ext, h_dloop, h_rpa = filament.get_total_trials(1, 1, 1, 2, 1)

        # if self.protocol.taqaddum:
        #     self._t_bar.reset()

        t_start = core.resection(
            n_timepoints=n_timepoints,
            exo1_speed_bph=self.protocol.exo1_speed_bph,
            tot_time_h=self.protocol.tot_time_h,
            filament_size=filament.size,
        )

        t_end = n_timepoints

        # if self.protocol.taqaddum and RANK == 0:
        #     self._t_bar.n = t_start // capture_every * capture_every
        #     self._n_bar.update(t_start // capture_every * capture_every)

        # Initially the filament is located near to DSB
        filament.move(0, self.hicmap, dsb_bin_idx, "proximal", track)

        for t in range(t_start, t_end):
            track.actions["attempts"][t] = h_trials
            track.update_traj_matrix(t)

            p_kmer_sampling = h_free / h_trials
            p_fragment_disruption = (h_free + h_bound)/ h_trials
            p_extension = (h_free + h_bound + h_ext) / h_trials
            p_dloop_disruption = (h_free + h_bound + h_ext + h_dloop) / h_trials
            p_recombination = (h_free + h_bound + h_ext + h_dloop * 2) / h_trials

            rx = random.random()
            if rx < self.protocol.kdist and filament.location_type == "proximal":
                # Move the filament to a random bin
                new_bin_idx = int(random.random() * len(self._bins_names))
                new_location_type = "proximal" if new_bin_idx == dsb_bin_idx else "distal"
                filament.move(t, self.hicmap, new_bin_idx, new_location_type, track)

            elif rx < self.protocol.kproxi and filament.location_type == "distal":
                # Move the filament back to the DSB site areas
                filament.move(t, self.hicmap, dsb_bin_idx, "proximal", track)

            for h in range(h_trials):
                rr = random.random()
                if rr < p_kmer_sampling:
                    core.kmer_sampling(
                        genome=self.genome,
                        filament=filament,
                        t=t,
                        kon=self.protocol.kon,
                        donors=self.donors,
                        track=track
                    )

                elif rr < p_fragment_disruption:
                    core.fragment_disruption(
                        filament=filament,
                        t=t,
                        koff1=self.protocol.koff1,
                        track=track
                    )

                elif rr < p_extension:
                    core.extension(
                        genome=self.genome,
                        filament=filament,
                        track=track,
                        t=t,
                        crosslink_d=self.protocol.crosslink_density,
                        k_ext=self.protocol.kext,
                        mm_rad51=self.protocol.mm_rad51,
                        mm_rad54=self.protocol.mm_rad54
                    )

                elif rr < p_dloop_disruption:
                    core.dloop_disruption(
                        filament=filament,
                        t=t,
                        koff2=self.protocol.koff2,
                        crosslink_d=self.protocol.crosslink_density,
                        track=track
                    )

                elif rr < p_recombination:
                    recombination = core.recombine(
                        filament=filament,
                        donors=self.donors,
                        kre=self.protocol.kre,
                        t=t,
                        track=track
                    )

                    if recombination:
                        break
                else:
                    core.bind_rad51_on_filament(
                        t=t,
                        kon2=self.protocol.kon2,
                        filament=filament,
                        track=track
                    )

            if t % capture_every == 0:
                time_record = t // capture_every
                core.update_records(
                    t=time_record,
                    genome=self.genome,
                    filament=filament,
                    track=track,
                )


            h_trials, h_free, h_bound, h_ext, h_dloop, h_rpa = filament.get_total_trials(1, 1, 1, 2, 1)

            if recombination:
                # if self.protocol.taqaddum and RANK == 0:
                #     self._t_bar.n = n_timepoints
                #     self._n_bar.update(n_timepoints - ((t // capture_every) * capture_every) + capture_every)
                #     time.sleep(0.1)
                break

            # if t % capture_every == 0 and RANK == 0 and self.protocol.taqaddum:
            #     self._t_bar.update(capture_every)
            #     self._n_bar.update(capture_every)


        track.summarize()
        track.save(self.dirs['records'])

        if cell in self._cells_to_plot:
            # occupancy matrix
            filament.occupancy.save(
                c_id=cell,
                records_dir=self.dirs['records'],
                rad54mat=filament.rad54_matrix,
                rdh54mat=filament.rdh54_matrix
            )

        del filament
        del track
        gc.collect()

    def run(self):
        # init
        if RANK == 0:
            self._cells_to_plot = random.sample(
                range(self.protocol.n_cells),
                min(self.protocol.n_traj, self.protocol.n_cells)
            )

            self._build_dirs()

            logger.info(f"Running simulation #{Simu._next_id} with barcode {self.barcode}\n")
            now = datetime.now()
            dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
            logger.info(f"{dt_string}")

            profiler = None
            if self.protocol.profiler:
                profiler = cProfile.Profile()
                profiler.enable()

            if self.protocol.taqaddum:
                self._build_tqdm()

        else:
            self._cells_to_plot = None
            self.dirs = None
            self.filaments = None

        # Broadcast shared data to all processes
        self._cells_to_plot = COMM.bcast(self._cells_to_plot, root=0)
        self.dirs = COMM.bcast(self.dirs, root=0)
        self.filaments = COMM.bcast(self.filaments, root=0)

        # if self.protocol.taqaddum:
        #     self._f_bar.reset()

        for filament in self.filaments:
            self.one_filament(filament)
            # if RANK == 0 and self.protocol.taqaddum:
            #     self._f_bar.update(1)


        # Finalize
        if RANK == 0:
            # if self.protocol.taqaddum:
            #     self._n_bar.close()
            #     self._c_bar.close()
            #     self._f_bar.close()
            #     self._t_bar.close()

            if self.protocol.profiler:
                profiler.disable()
                profiler.dump_stats(join(self.dirs['simu'], self.barcode + '.prof'))

            if self.protocol.compress:
                self.compress()
