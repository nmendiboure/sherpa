import cProfile
import copy
import os
import gc
import random
import numpy
import shutil
import sys
import tarfile
from os.path import join
from datetime import datetime

import multiprocessing as mp

import genomatch.classes.genome as gn
import genomatch.classes.donor as dn
import genomatch.classes.filament as fl
import genomatch.classes.protocol as pt
import genomatch.classes.track as tr
import genomatch.common.log as log
import genomatch.core as core

logger = log.logger


class Simu(object):

    _next_id = 0

    def __init__(self, params: dict, n_cpus: int = 1):
        self.protocol: pt.SimuProtocol = pt.SimuProtocol()
        self.protocol.build(**params)
        self.filaments: list[fl.Filament] = []
        self.genome: gn.Genome = gn.Genome.default()
        self.donors: list[dn.Donor] = []
        self.dirs: dict[str, str] = {}
        self.name: str = self.protocol.create_uid()
        self.id: int = Simu._next_id
        self.n_cpus: int = n_cpus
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

    def make_logfile(self):
        """
        Create a logfile of the simulation parameters inside the simulation directory
        """
        logfile_path = join(self.dirs['simu'], "logfile.txt")
        logfile = open(logfile_path, "w")
        logfile.write('SIMULATION PARAMETERS logfileFILE \n')

        logfile.write('kon : ' + str(self.protocol.kon) + '\n')
        logfile.write('koff1 : ' + str(self.protocol.koff1) + '\n')
        logfile.write('koff2 : ' + str(self.protocol.koff2) + '\n')
        logfile.write('ke1 : ' + str(self.protocol.ke1) + '\n')
        logfile.write('ke2 : ' + str(self.protocol.ke2) + '\n')
        logfile.write('RAD54 proportion : ' + str(self.protocol.prop_rad54) + '\n')
        logfile.write('RDH54 proportion : ' + str(self.protocol.prop_rdh54) + '\n')
        logfile.write('RAD54 footprint : ' + str(self.protocol.rad54_footprint) + '\n')
        logfile.write(f"RAD54 tolerance : 1 / {self.protocol.rad54_alpha} \n")
        logfile.write('allowed max mismatches per triplet of RAD51 : ' + str(self.protocol.n_triplet) + '\n')
        logfile.write('allowed contiguous: ' + str(self.protocol.n_contiguous) + '\n\n')

    def _build_dirs(self):
        """
        Construct all the needed directories to store data and results
        By default the name / id of the simulation is the concatenation
        of its main parameters values
        """

        self.dirs['simu'] = join(self.dirs['batch'], self.name)
        self.dirs['records'] = join(self.dirs['simu'], 'records')
        self.dirs['plots'] = join(self.dirs['simu'], 'plots')

        if not os.path.exists(self.dirs['simu']):
            os.makedirs(self.dirs['simu'])
        else:
            shutil.rmtree(self.dirs['simu'])
            os.makedirs(self.dirs['simu'])

        #   making tables and text results directories
        os.makedirs(self.dirs['records'])
        os.makedirs(self.dirs['plots'])
        self.make_logfile()

    def compress(self):
        if not self.protocol.compress:
            return

        with tarfile.open(join(self.dirs['simu'], 'records.tar.gz'), 'w:gz') as ts_tar:
            ts_tar.add(self.dirs['records'], arcname='')
        shutil.rmtree(self.dirs['records'])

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

    def one_filament(self, filament: fl.Filament):
        # ALIAS

        filament.occupancy = tr.Occupancy(
            n_tp=self.protocol.n_timepoints,
            ts=self.protocol.timestep_capture,
            flt_size=filament.size,
            flt_name=filament.name,
        )

        n_cells = self.protocol.n_cells
        n_cpus = self.n_cpus
        if n_cpus > 1:
            with mp.Pool(processes=n_cpus) as pool:
                results = pool.starmap(
                    self.one_cell,
                    [(filament, cell) for cell in range(n_cells)]
                )
            cells_tracks: dict[int, tr.SingleTrack] = {track.id: track for track in results}
            cells_tracks = {k: cells_tracks[k] for k in sorted(cells_tracks)}

        else:
            cells_tracks: dict[int, tr.SingleTrack] = {}
            for cell in range(n_cells):
                singletrack = self.one_cell(filament, cell)
                cells_tracks[cell] = singletrack

        tr.merge_tracks(
            tracks=cells_tracks,
            filament_name=filament.name,
            records_dir=self.dirs['records'],
            plots_dir=self.dirs['plots']
        )

    def one_cell(self, filament_read_only: fl.Filament, cell: int) -> tr.SingleTrack:
        # log info of the threads running
        logger.info(f"Running {cell} on threads {mp.current_process().name}")

        # ALIAS
        filament = copy.deepcopy(filament_read_only)
        n_timepoints: int = self.protocol.n_timepoints
        timestep_capture: int = self.protocol.timestep_capture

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
            tp=n_timepoints,
            ts=timestep_capture,
            bins=self._bins_names,
            donors=self._donors_names
        )

        filament.set_proteins(
            self.protocol.prop_rad54,
            self.protocol.prop_rdh54,
            self.protocol.rad54_footprint,
            self.protocol.rad54_alpha
        )

        recombination = False
        h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(1, 1, 2)
        for t in range(n_timepoints):
            for h in range(h_trials):
                rr = random.random()
                if rr < h_free / h_trials:
                    core.invasion(
                        genome=self.genome,
                        filament=filament,
                        donors=self.donors,
                        time=t,
                        kon=self.protocol.kon,
                        n_triplet=self.protocol.n_triplet,
                        n_contiguous=self.protocol.n_contiguous,
                        track=track
                    )
                elif rr < (h_free + h_bound) / h_trials:
                    core.fragment_disruption(filament=filament, koff1=self.protocol.koff1, track=track)
                elif rr < (h_free + h_bound + h_dloop) / h_trials:
                    core.dloop_disruption(filament=filament, koff2=self.protocol.koff2, track=track)
                else:
                    recombination = core.trigger_extension(
                        filament=filament,
                        donors=self.donors,
                        ke1=self.protocol.ke1,
                        ke2=self.protocol.ke2,
                        t=t,
                        track=track
                    )

                    if recombination:
                        break

            if t % timestep_capture == 0:
                time_record = t // timestep_capture
                core.update_records(
                    t=time_record,
                    genome=self.genome,
                    filament=filament,
                    donors=self.donors,
                    track=track,
                    crosslink_density=self.protocol.crosslink_density
                )

            if recombination:
                break

            h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(1, 1, 2)

        track.avg_dloops_sizes()
        track.save_matrix(self.dirs['records'], filament.name)

        if cell in self._cells_to_plot:
            track.plot_trajectories(self.dirs['plots'], filament.name, filament.size)
            # occupancy matrix
            filament.occupancy.save(
                records_dir=self.dirs['records'],
                c_id=cell,
                rad54mat=filament.rad54_matrix,
                rdh54mat=filament.rdh54_matrix
            )

            filament.occupancy.plot(
                records_dir=self.dirs['records'],
                plot_dir=self.dirs['plots'],
                c_id=cell,
            )

        del filament
        gc.collect()
        return track

    def run(self):
        """
        Run a simulation
        """
        self._cells_to_plot = random.sample(
            range(self.protocol.n_cells),
            min(self.protocol.n_traj, self.protocol.n_cells)
        )

        self._build_dirs()

        logger.info(f"Running simulation {self.name}\n")
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
        logger.info(f"{dt_string}")

        profiler = None
        if self.protocol.profiler:
            profiler = cProfile.Profile()
            profiler.enable()

        for filament in self.filaments:
            self.one_filament(filament)

        if self.protocol.profiler:
            profiler.disable()
            profiler.dump_stats(join(self.dirs['simu'], self.name + '.prof'))
