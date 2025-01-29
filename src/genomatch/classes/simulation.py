import os
import yaml
import shutil
import random
import hashlib
import cProfile
import numpy as np
from mpi4py import MPI
from os.path import join
from datetime import datetime
from numpy.lib.npyio import NpzFile

import genomatch.classes.filament as fl
import genomatch.classes.genome as gn
import genomatch.classes.donor as dn
import genomatch.classes.track as tr
import genomatch.common.utils as ut
import genomatch.common.log as log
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

def check_if_exists(path: str) -> bool:
    return os.path.exists(path)


class Simu(object):

    def __init__(self, cell_id: int, path_to_yaml: str, path_to_fasta: str, path_to_kmerus: str, outdir: str):

        check_if_exists(path_to_yaml)
        check_if_exists(path_to_fasta)
        check_if_exists(path_to_kmerus)

        self.filament: fl.Filament = fl.Filament.default()
        self.genome: gn.Genome = gn.Genome.default()
        self.donors: list[dn.Donor] = []

        self.cell_id = int(cell_id)
        self.hash: int = 0
        self.location: str = outdir

        self.binsize: int = 0
        self.capture_every: int = 0
        self.crosslink_density: int = 0
        self.exo1_speed_bph: int = 0
        self.kre: 0.1
        self.kon1: 0.00001
        self.kon2: 0.0005
        self.kext: 0.9
        self.koff1: 0.001
        self.koff2: 0.0
        self.ksize: int = 8
        self.mm_rad51_every: int = 0
        self.mm_rad54: int = 0
        self.n_rad54: int = 0
        self.n_rdh4: int = 0
        self.n_timepoints: int = 0
        self.rad54_footprint: int = 0
        self.seed: int = 0
        self.tot_time_h: int = 0
        
        self.plot: bool = False
        self.plot_format: str = "png"
        self.plot_types: list[str] = []
        
        self.profiler: cProfile.Profile | None = None

        self.donors_names = []
        self.idx_to_donor: dict[int, str] = {}
        self.donor_to_idx: dict[str, int] = {}
        self.bins_names = []

        self._build(path_to_yaml, path_to_fasta, path_to_kmerus, outdir)

    def _build(self, yaml_path: str, fasta_path: str, kmerus_path: str, outdir_path: str):

        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)

        params = data["parameters"]
        params_string_to_hash = "".join([str(value) for value in params.values()])
        self.hash = int(hashlib.sha256(params_string_to_hash.encode()).hexdigest(), 16) % 10 ** 10
        self.location = join(self.location, str(self.hash))
        if not os.path.exists(self.location):
            os.makedirs(self.location)

        # parameters
        self.binsize = params["binsize"]
        self.capture_every = params["capture_every"]
        self.crosslink_density = params["crosslink_density"]
        self.exo1_speed_bph = params["exo1_speed_bph"]
        self.kre = params["kre"]
        self.kon1 = params["kon1"]
        self.kon2 = params["kon2"]
        self.kext = params["kext"]
        self.koff1 = params["koff1"]
        self.koff2 = params["koff2"]
        self.ksize = params["ksize"]
        self.mm_rad51_every = params["mm_rad51_every"]
        self.mm_rad54 = params["mm_rad54"]
        self.n_rad54 = params["n_rad54"]
        self.n_rdh4 = params["n_rdh4"]
        self.n_timepoints = params["n_timepoints"]
        self.rad54_footprint = params["rad54_footprint"]
        self.seed = params["seed"]
        self.tot_time_h = params["tot_time_h"]

        # seeding
        self.seed += self.cell_id
        logger.info(f"Seed : {self.seed}")
        np.random.seed(self.seed)
        random.seed(self.seed)

        # plotting
        self.plot = data["plotting"]["plot"]
        self.plot_format = data["plotting"]["plot_format"]
        self.plot_types = data["plotting"]["plot_types"]

        # profiler
        if data["profiler"]:
            self.profiler = cProfile.Profile()

        # checking parameters coherence
        if ut.is_debug():
            logger.warning("DEBUGGING MODE")
            self.profiler = None

        if self.profiler:
            logger.warning("CPROFILER MODE")
            self.plot = False

        if self.capture_every < 1:
            self.capture_every = 1

        accepted_plot_formats = ["png", "pdf", "svg", "jpeg", "tiff", "eps"]
        if self.plot_format not in accepted_plot_formats:
            self.plot_format = "png"

        # profiling start here
        if self.profiler:
            self.profiler.enable()

        # genome
        self.genome = gn.Genome(fasta_path=fasta_path, binsize=self.binsize)
        self.bins_names = list(self.genome.bins_to_idx.keys())

        # donors
        donors = data["donors"]
        for ii_d, d in enumerate(donors):
            new_donor: dn.Donor = dn.Donor.default()
            new_donor.name = d["name"]
            new_donor.chr = d["chr"]
            new_donor.strand = d["strand"]
            new_donor.start = d["start"]
            new_donor.end = d["end"]
            new_donor.set_positions(bin_size=self.binsize, genome=self.genome, k_size=self.ksize)
            self.donors.append(new_donor)
            self.donors_names.append(new_donor.name)
            self.donor_to_idx[new_donor.name] = ii_d
            self.idx_to_donor[ii_d] = new_donor.name

        # kmerus
        kmerus: NpzFile = np.load(kmerus_path)
        hicmap: np.array(float) = kmerus['hic']

        # filament
        filament_conf = data["filament"]
        dsb_chr, dsb_pos = filament_conf["dsb_pos"].split(":")
        dsb_bin = dsb_chr + ":" + str(int(dsb_pos) // self.binsize * self.binsize)
        dsb_bin_idx = self.genome.bins_to_idx[dsb_bin]

        self.filament = fl.Filament(
            name=filament_conf["name"],
            sequence=filament_conf["sequence"],
            ksize=self.ksize,
            n_rad54=self.n_rad54,
            n_rdh54=self.n_rdh4,
            rad54_fp=self.rad54_footprint,
        )
        self.filament.set_kmers(kmerus)
        self.filament.set_4c_profile(dsb_bin_idx=dsb_bin_idx, hicmat=hicmap)
        self.filament.set_occupancy(n_timepoints=self.n_timepoints, every=self.capture_every)
        path_to_scatter_kmers_distrib = join(self.location, f"{self.filament.name}_kmers_distribution.png")
        if self.plot and not os.path.exists(path_to_scatter_kmers_distrib):
            self.filament.scatter_plot_kmers_distribution(path_to_scatter_kmers_distrib)
        logger.info(f"ssDNA Rad51 fialment {self.filament.name} of size {self.filament.size} created")


        # logging files and tracability
        copy_yaml = join(self.location, str(self.hash) + "_config.yaml")
        if not os.path.exists(copy_yaml):
            shutil.copy(yaml_path, copy_yaml)

        bin_file = join(self.location, "bins.yaml")
        if not os.path.exists(bin_file):
            with open(bin_file, "w") as f:
                yaml.dump(self.bins_names, f, default_flow_style=False)


    def run(self):
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
        logger.info(f"Running simulation #{self.hash}, for cell {self.cell_id} -- {dt_string}")

        records_dir: str = join(self.location, "records")
        plots_dir: str = join(self.location, "plots")
        os.makedirs(records_dir, exist_ok=True)
        os.makedirs(plots_dir, exist_ok=True)

        tracker = tr.SingleTrack(
            cell_id=self.cell_id,
            fil_name=self.filament.name,
            fil_size=self.filament.size,
            tp=self.n_timepoints,
            capture=self.capture_every,
            bins=self.bins_names,
            donors=self.donors_names,
        )

        t_start = self.filament.resection(
            n_timepoints=self.n_timepoints,
            exo1_speed_bph=self.exo1_speed_bph,
            tot_time_h=self.tot_time_h
        )

        t_end = self.n_timepoints

        self.filament.update_open_sites_full()
        recombination = False

        for t in range(t_start, t_end):
            h_trials, h_free, h_bound, h_ext, h_dloop, h_rpa = self.filament.get_total_trials()
            tracker.actions["attempts"][t] = h_trials
            p_kmer_sampling = h_free / h_trials
            p_fragment_disruption = (h_free + h_bound)/ h_trials
            p_extension = (h_free + h_bound + h_ext) / h_trials
            p_dloop_disruption = (h_free + h_bound + h_ext + h_dloop) / h_trials
            p_recombination = (h_free + h_bound + h_ext + h_dloop * 2) / h_trials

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
                        if r_kon1 < self.kon1:
                            self.filament.kmer_sampling(
                                genome=self.genome,
                                t=t,
                                donors=self.donors,
                                track=tracker
                            )

                elif r_trial < p_fragment_disruption:
                    if h_bound > 0:
                        r_koff1 = r_koff1_array[r_koff1_idx]
                        r_koff1_idx += 1
                        if r_koff1 < self.koff1:
                            self.filament.fragment_disruption(
                                t=t,
                                r_koff1=r_koff1,
                                koff1=self.koff1,
                                track=tracker
                            )

                elif r_trial < p_extension:
                    self.filament.extension(
                        genome=self.genome,
                        track=tracker,
                        t=t,
                        crosslink_d=self.crosslink_density,
                        k_ext=self.kext,
                        mm_rad51_every=self.mm_rad51_every,
                        mm_rad54=self.mm_rad54
                    )

                elif r_trial < p_dloop_disruption:
                    self.filament.dloop_disruption(
                        t=t,
                        koff2=self.koff2,
                        crosslink_d=self.crosslink_density,
                        track=tracker
                    )

                elif r_trial < p_recombination:
                    recombination = self.filament.recombine(
                        donors=self.donors,
                        t=t,
                        kre=self.kre,
                        track=tracker
                    )

                    if recombination:
                        break
                else:
                    self.filament.bind_rad51_on_filament(kon2=self.kon2)

            if t % self.capture_every == 0:
                time_record = t // self.capture_every
                self.filament.update_records(
                    t=time_record,
                    genome=self.genome,
                    track=tracker,
                )

            if recombination:
                break

        tracker.summarize()
        yaml_stat_path = join(records_dir, f"{self.filament.name}_track_stats_cell_{self.cell_id}.yaml")
        npz_traj_path = join(records_dir, f"{self.filament.name}_track_traj_cell_{self.cell_id}.npz")
        tracker.save_stat(yaml_stat_path)
        tracker.save_traj(npz_traj_path)

        if self.plot and len(self.plot_types) > 0:
            # individual trajectory plot
            npz_traj = np.load(npz_traj_path, allow_pickle=True)
            _possible_plots: list[str] = [
                "n_bp_associated", "n_bp_homologous", "n_bp_heterologous",
                "kon1", "koff1", "koff2", "kext", "attempts"
            ]

            for attr in self.plot_types:
                if attr not in _possible_plots:
                    continue
                plot.plot_trajectories(
                    mat=npz_traj[attr],
                    attr=attr,
                    filament_name=self.filament.name,
                    filament_size=self.filament.size,
                    cell_id=self.cell_id,
                    timepoints=self.n_timepoints,
                    outdir=plots_dir,
                    plot_format=self.plot_format
                )

            # occupancy matrix
            occu_npz_path = join(records_dir, f"{self.filament.name}_occupancy_matrix_cell_{self.cell_id}.npz")
            self.filament.occupancy.save(
                c_id=self.cell_id,
                path=occu_npz_path,
                rad54mat=self.filament.rad54_matrix,
                rdh54mat=self.filament.rdh54_matrix
            )

            if "occupancy_states_cell" in self.plot_types:
                plot.plot_occupancy(occu_npz_path, plots_dir, self.plot_format)


            if "bins_contacts_cell" in self.plot_types:
                plot.plot_bins_heatmap(
                    mat=npz_traj["bins_contacts"],
                    attr=f"bins_contacts_cell_{self.cell_id}",
                    bins=self.genome.bins_names,
                    filament_name=self.filament.name,
                    plots_dir=plots_dir,
                    capture_every=self.capture_every,
                    timepoints=self.n_timepoints,
                    plot_format=self.plot_format
                )


        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
        logger.info(f"Finished simulation #{self.hash}, for cell {self.cell_id} -- {dt_string}")

        # profiling end here
        if self.profiler:
            self.profiler.disable()
            self.profiler.dump_stats(join(self.location, f"profiler_{self.hash}.prof"))