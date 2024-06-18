import cProfile
import copy
import os
import gc
import random
import numpy
import shutil
import sys
import tarfile
import yaml
import numpy as np
import pandas as pd
from numpy import int64, float64

from os.path import join
from datetime import datetime
from mpi4py import MPI

import genomatch.classes.genome as gn
import genomatch.classes.donor as dn
import genomatch.classes.filament as fl
import genomatch.classes.protocol as pt
import genomatch.classes.track as tr
import genomatch.common.log as log
import genomatch.core as core
import genomatch.plot as plot

logger = log.logger


class Simu(object):

    _next_id = 0

    def __init__(self, params: dict):
        self.protocol: pt.SimuProtocol = pt.SimuProtocol()
        self.protocol.build(**params)
        self.filaments: list[fl.Filament] = []
        self.genome: gn.Genome = gn.Genome.default()
        self.donors: list[dn.Donor] = []
        self.dirs: dict[str, str] = {}
        self.name: str = self.protocol.create_uid()
        self.id: int = Simu._next_id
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

        os.makedirs(self.dirs['simu'], exist_ok=True)
        os.makedirs(self.dirs['records'], exist_ok=True)
        os.makedirs(self.dirs['plots'], exist_ok=True)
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

    def one_filament(self, filament: fl.Filament) -> None:
        # ALIAS
        n_cells = self.protocol.n_cells
        timepoints = self.protocol.n_timepoints
        timestep = self.protocol.timestep_capture
        n_bins = len(self._bins_names)
        n_donors = len(self._donors_names)

        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()

        cells_per_rank = n_cells // size
        extra_cells = n_cells % size

        filament.occupancy = tr.Occupancy(
            n_tp=self.protocol.n_timepoints,
            ts=self.protocol.timestep_capture,
            flt_size=filament.size,
            flt_name=filament.name,
        )

        if rank < extra_cells:
            start_cell = rank * (cells_per_rank + 1)
            end_cell = start_cell + cells_per_rank + 1
        else:
            start_cell = rank * cells_per_rank + extra_cells
            end_cell = start_cell + cells_per_rank

        local_cells = range(start_cell, end_cell)
        for cell in local_cells:
            self.one_cell(filament, cell)

        # Synchronize all processes
        comm.Barrier()

        # TODO : refactor this part into a separate method
        # TODO : USE MPI
        # TODO : allow independent runs of the simulation for this part
        if rank == 0:
            aggr_dlc: np.array(float64) = np.zeros((n_donors, timepoints // timestep), dtype=float64)
            aggr_bins_contacts_all: np.array(int64) = np.zeros((timepoints // timestep, n_bins), dtype=int64)
            aggr_bins_contacts_dloops: np.array(int64) = np.zeros((timepoints // timestep, n_bins), dtype=int64)

            homology_search_cols = [
                "associations_count",
                "10%_homologous_timepoint",
                "25%_homologous_timepoint",
                "50%_homologous_timepoint",
                "dloops_count",
                "dloops_homologous_count",
                "1st_dloop_timepoint",
                "1st_dloop_homologous_timepoint",
                "dloops_heterologous_average_size",
                "dloops_homologous_average_size",
                "koff1_disruptions_count",
                "koff2_disruptions_count",
            ]

            recomb_cols = [
                "recombination_trigger_timepoint",
                "recombination_location",
                "recombination_donor"
            ]

            df_stats_hs = pd.DataFrame(columns=homology_search_cols)
            df_stats_recomb = pd.DataFrame(index=range(n_cells), columns=recomb_cols)

            for c in range(n_cells):
                # track about trajectory and occupancy
                npz_traj_path = join(self.dirs['records'], f"{filament.name}_track_traj_cell_{c}.npz")
                npz_traj = np.load(npz_traj_path, allow_pickle=True)

                aggr_dlc += npz_traj["donors_dloops"]
                aggr_bins_contacts_all += npz_traj["bins_contacts_all"]
                aggr_bins_contacts_dloops += npz_traj["bins_contacts_dloops"]

                if c in self._cells_to_plot:
                    plot.plot_trajectories(npz_traj, self.dirs['plots'])
                    npz_occu_path = join(self.dirs["records"], f"{filament.name}_occupancy_matrix_cell_{c}.npz")
                    npz_occu = np.load(npz_occu_path, allow_pickle=True)
                    plot.plot_occupancy_npz(npz_occu, self.dirs['plots'])
                    del npz_occu
                del npz_traj

                # track about recombination and homology search stats
                yaml_stats_path = join(self.dirs['records'], f"{filament.name}_track_stats_cell_{c}.yaml")
                stats = yaml.safe_load(open(yaml_stats_path, 'r'))
                data_stats: np.array(float) = np.zeros(len(homology_search_cols), dtype=float64)
                for k, key in enumerate(homology_search_cols):
                    value = stats.get(key)
                    if value == -1:
                        value = np.nan
                    data_stats[k] = value
                df_stats_hs.loc[c] = data_stats

                for col in recomb_cols:
                    if stats[col] == -1 or stats[col] == "":
                        df_stats_recomb.loc[c, col] = np.nan
                    else:
                        df_stats_recomb.loc[c, col] = stats[col]

            df_stats_t_hs = df_stats_hs.transpose()
            df_stats_t_hs.to_csv(join(self.dirs["records"], f"{filament.name}_homology_search_stats.tsv"), sep="\t", index=True, header=True)

            df_summary = pd.DataFrame(index=homology_search_cols, columns=["mean", "median", "std"])
            df_summary["mean"] = df_stats_hs.mean().to_list()
            df_summary["median"] = df_stats_hs.median().to_list()
            df_summary["std"] = df_stats_hs.std().to_list()
            df_summary.to_csv(join(self.dirs["records"], f"{filament.name}_homology_search_summary.tsv"), sep="\t", index=True, header=True)

            df_stats_t_recomb = df_stats_recomb.transpose()
            df_stats_t_recomb.to_csv(join(self.dirs["records"], f"{filament.name}_recombination_stats.tsv"), sep="\t", index=True, header=True)

            aggr_args = {
                "dloops_dloops": aggr_dlc,
                "bins_contacts_all": aggr_bins_contacts_all,
                "bins_contacts_dloops": aggr_bins_contacts_dloops,
                "filament_name": np.array([filament.name]),
                "timestep": np.array([timestep]),
                "timepoints": np.array([timepoints]),
                "bins": np.array([self._bins_names]),
                "donors": np.array([self._donors_names])
            }

            np.savez_compressed(join(self.dirs['records'], f"{filament.name}_aggregated.npz"), **aggr_args)

            for convo in [0, 5, 10, 15, 20, 25]:
                plot.plot_aggregated_dlc(
                    mat=aggr_dlc,
                    donors=self._donors_names,
                    timestep=timestep,
                    filament_name=filament.name,
                    outdir=self.dirs['plots'],
                    convolution=convo
                )

            for (mat, attr) in zip([aggr_bins_contacts_all, aggr_bins_contacts_dloops], ["all", "dloops"]):
                plot.plot_bins_heatmap(
                    mat=mat,
                    attr=attr,
                    bins=self._bins_names,
                    filament_name=filament.name,
                    plots_dir=self.dirs['plots'],
                    timestep=timestep,
                    timepoints=timepoints,
                )

    def one_cell(self, filament_read_only: fl.Filament, cell: int) -> None:

        rank = MPI.COMM_WORLD.Get_rank()
        logger.info(f"Running cell {cell} on process {rank}")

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
            fil_name=filament.name,
            fil_size=filament.size,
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
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()

        # init
        if rank == 0:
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

        else:
            self._cells_to_plot = None
            self.dirs = None
            self.filaments = None

        # Broadcast shared data to all processes
        self._cells_to_plot = comm.bcast(self._cells_to_plot, root=0)
        self.dirs = comm.bcast(self.dirs, root=0)
        self.filaments = comm.bcast(self.filaments, root=0)

        for filament in self.filaments:
            self.one_filament(filament)

        # Finalize
        if rank == 0:
            if self.protocol.profiler:
                profiler.disable()
                profiler.dump_stats(join(self.dirs['simu'], self.name + '.prof'))
            if self.protocol.compress:
                self.compress()

