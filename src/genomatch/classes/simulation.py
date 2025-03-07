""" Simulation class for the simulation of the homology search process """
import copy
import os
import random
from datetime import datetime
from itertools import accumulate
from os.path import join

import numpy as np
from mpi4py import MPI

import genomatch.classes.donor as dn
import genomatch.classes.filament as fl
import genomatch.classes.genome as gn
import genomatch.classes.track as tr
import genomatch.common.log as log
import genomatch.plot as plot
import yaml

logger = log.logger

# MPI
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()


def check_if_exists(path: str) -> bool:
    """ Check if a file exists """
    return os.path.exists(path)


class Simu:
    """ Simulation class for the simulation of the homology search process """
    def __init__(
        self,
        uid: int,
        cell_id: int,
        dataset: dict,
        genome: gn.Genome,
        filament: fl.Filament,
        outdir: str,
        make_plot: bool = False,
    ):

        self.filament: fl.Filament = copy.deepcopy(filament)
        self.genome: gn.Genome = genome
        self.tracker: tr.SingleTrack = tr.SingleTrack.default()
        self.donors: list[dn.Donor] = []

        self.cell_id = int(cell_id)
        self.hash: int = uid
        self.location: str = outdir

        params = dataset["parameters"]
        self.binsize = params["binsize"]
        self.capture_every = params["capture_every"]
        self.crosslink_density = params["crosslink_density"]
        self.gamma_k = params["gamma_k"]
        self.gamma_theta = params["gamma_theta"]
        self.kre = params["kre"]
        self.kon1 = params["kon1"]
        self.kon2 = params["kon2"]
        self.kext = params["kext"]
        self.kdist = params["kdist"]
        self.kproxi = params["kproxi"]
        self.koff1 = params["koff1"]
        self.koff2 = params["koff2"]
        self.ksize = params["ksize"]
        self.mm_rad51_every = params["mm_rad51_every"]
        self.mm_rad54 = params["mm_rad54"]
        self.n_rad54 = params["n_rad54"]
        self.n_rdh4 = params["n_rdh4"]
        self.n_timepoints = params["n_timepoints"]
        self.rad54_footprint = params["rad54_footprint"]
        self.seed = None
        self._seeding(params)

        self.plot = make_plot
        self.plot_format = dataset["plotting"]["plot_format"]
        self.plot_types = dataset["plotting"]["plot_types"]

        self.donors_names = []
        self.idx_to_donor: dict[int, str] = {}
        self.donor_to_idx: dict[str, int] = {}
        self.bins_names = list(self.genome.bins_to_idx.keys())

        self._build(dataset)

    def _build(self, dataset: dict):

        self.location = join(self.location, str(self.hash))
        os.makedirs(self.location, exist_ok=True)

        if self.capture_every < 1:
            self.capture_every = 1

        accepted_plot_formats = ["png", "pdf", "svg", "jpeg", "tiff", "eps"]
        if self.plot_format not in accepted_plot_formats:
            self.plot_format = "png"

        # donors
        donors = dataset["donors"]
        for ii_d, d in enumerate(donors):
            new_donor: dn.Donor = dn.Donor.default()
            new_donor.name = d["name"]
            new_donor.chr = d["chr"]
            new_donor.strand = d["strand"]
            new_donor.start = d["start"]
            new_donor.end = d["end"]
            new_donor.set_positions(
                bin_size=self.binsize, genome=self.genome, k_size=self.ksize
            )
            self.donors.append(new_donor)
            self.donors_names.append(new_donor.name)
            self.donor_to_idx[new_donor.name] = ii_d
            self.idx_to_donor[ii_d] = new_donor.name

        # filament
        self.filament.set_occupancy(
            n_timepoints=self.n_timepoints, every=self.capture_every
        )
        self.filament.place_prot54(
            n_rad54=self.n_rad54,
            n_rdh54=self.n_rdh4,
            rad54_footprint=self.rad54_footprint,
        )

        # tracker of simulation dynamics
        self.tracker = tr.SingleTrack(
            cell_id=self.cell_id,
            fil_name=self.filament.name,
            fil_size=self.filament.size,
            tp=self.n_timepoints,
            capture=self.capture_every,
            bins=self.bins_names,
            donors=self.donors_names,
            dsb_bin_id=self.filament.dsb_bin_id,
            crosslink_density=self.crosslink_density,
        )

        # logging files and tracability
        copy_yaml_path = join(self.location, str(self.hash) + ".yaml")

        if not os.path.exists(copy_yaml_path):
            with open(copy_yaml_path, "w", encoding="utf-8") as file:
                yaml.dump(dataset, file, default_flow_style=False)

        bin_file = join(self.location, "bins.yaml")
        if not os.path.exists(bin_file):
            with open(bin_file, "w", encoding="utf-8") as f:
                yaml.dump(self.bins_names, f, default_flow_style=False)

    @staticmethod
    def _get_trials_proportions(*args):
        n = sum(args)
        return [x / n for x in accumulate(args)] if n > 0 else [0] * len(args)

    def _seeding(self, parameters: dict):
        if "force_seed" in parameters:
            self.seed = parameters["force_seed"]
        else:
            seed0 = parameters["seed_zero"]
            self.seed = seed0 + self.hash % 2**32 - 1 + self.cell_id

        np.random.seed(self.seed)
        random.seed(self.seed)

    def run(self):
        """main function to run the simulation"""
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
        logger.info(
            "[START] SIMU: %s :: SEED: %s :: PROCESS: %s :: CELL %s :: %s",
            self.hash, self.seed, RANK, self.cell_id, dt_string
        )

        records_dir: str = join(self.location, "records")
        trajs_dir: str = join(records_dir, "trajectories")
        stats_dir: str = join(records_dir, "statistics")
        occup_dir: str = join(records_dir, "occupancies")
        plots_dir: str = join(self.location, "plots")
        os.makedirs(trajs_dir, exist_ok=True)
        os.makedirs(stats_dir, exist_ok=True)
        os.makedirs(occup_dir, exist_ok=True)
        os.makedirs(plots_dir, exist_ok=True)

        # resection modeling using gamma distribution
        gamma_r = np.random.gamma(shape=self.gamma_k, scale=self.gamma_theta)
        t_start = min(int(gamma_r), self.n_timepoints)

        t_end = self.n_timepoints

        self.filament.update_open_sites_full()
        recombination = False

        r_move_array = np.random.rand(t_end - t_start + 1)
        r_move_idx = 0

        for t in range(t_start, t_end):
            # filament mobility
            r_move = r_move_array[r_move_idx]
            r_move_idx += 1
            if r_move < self.kdist and self.filament.location_type == "proximal":
                # move the filament into another bin, distant from the dsb vicinity
                new_bin_id = int(random.random() * len(self.bins_names))
                self.filament.move(new_bin_id=new_bin_id)
            elif r_move < self.kproxi and self.filament.location_type == "distal":
                # move back the filament in the dsb vicinity bin
                self.filament.move(new_bin_id=self.filament.dsb_bin_id)
            # keep track of the filament location (current filament bin id)
            self.tracker.actions["mobility"][t] = self.filament.current_bin_id

            # filament actions dynamics
            a, b, c, d, e = 1, 1, 1, 2, 1
            h_trials, h_free, h_bound, h_ext, h_dloop, h_rpa = (
                self.filament.get_total_trials(a, b, c, d, e)
            )
            self.tracker.actions["attempts"][t] = h_trials
            p1, p2, p3, p4, p5, _ = Simu._get_trials_proportions(
                h_free, h_bound, h_ext, h_dloop, 2 * h_dloop, h_rpa
            )

            rr = np.random.rand(4 * h_trials)
            r_trial_array = rr[:h_trials]
            r_kon1_array = rr[h_trials : 2 * h_trials]
            r_koff1_array = rr[2 * h_trials : 3 * h_trials]
            r_kext_array = rr[3 * h_trials : 4 * h_trials]

            r_kon1_idx = 0
            r_koff1_idx = 0
            r_kext_idx = 0

            for r_trial in r_trial_array:
                if r_trial < p1:
                    r_kon1 = r_kon1_array[r_kon1_idx]
                    if r_kon1 < self.kon1:
                        self.filament.kmer_sampling(
                            genome=self.genome,
                            t=t,
                            donors=self.donors,
                            track=self.tracker,
                        )
                    r_kon1_idx += 1

                elif r_trial < p2:
                    r_koff1 = r_koff1_array[r_koff1_idx]
                    if r_koff1 < self.koff1:
                        self.filament.fragment_disruption(
                            t=t, r_koff1=r_koff1, koff1=self.koff1, track=self.tracker
                            )
                    r_koff1_idx += 1

                elif r_trial < p3:
                    r_kext = r_kext_array[r_kext_idx]
                    r_kext_idx += 1
                    if r_kext < self.kext:
                        self.filament.extension(
                            genome=self.genome,
                            track=self.tracker,
                            t=t,
                            mm_rad51_every=self.mm_rad51_every,
                            mm_rad54=self.mm_rad54,
                        )

                elif r_trial < p4:
                    self.filament.dloop_disruption(
                        t=t,
                        koff2=self.koff2,
                        track=self.tracker,
                    )

                elif r_trial < p5:
                    recombination = self.filament.recombine(
                        donors=self.donors, t=t, kre=self.kre, track=self.tracker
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
                    track=self.tracker,
                )

            if recombination:
                break

        self.tracker.summarize()
        yaml_stat_path = join(
            stats_dir, f"{self.filament.name}_track_stats_cell_{self.cell_id}.yaml"
        )
        npz_traj_path = join(
            trajs_dir, f"{self.filament.name}_track_traj_cell_{self.cell_id}.npz"
        )
        self.tracker.save_stat(yaml_stat_path)
        self.tracker.save_traj(npz_traj_path)

        if self.plot and len(self.plot_types) > 0:
            # individual trajectory plot
            npz_traj = np.load(npz_traj_path, allow_pickle=True)
            _possible_plots: list[str] = [
                "n_bp_associated",
                "n_bp_homologous",
                "n_bp_heterologous",
                "kon1",
                "koff1",
                "koff2",
                "kext",
                "attempts",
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
                    outdir=plots_dir,
                    plot_format=self.plot_format,
                )

            # occupancy matrix
            occu_npz_path = join(
                occup_dir,
                f"{self.filament.name}_occupancy_matrix_cell_{self.cell_id}.npz",
            )
            self.filament.occupancy.save(
                c_id=self.cell_id,
                path=occu_npz_path,
                rad54mat=self.filament.rad54_matrix,
                rdh54mat=self.filament.rdh54_matrix,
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
                    plot_format=self.plot_format,
                )
            logger.info(
                "[PLOTS] SIMU: %s :: SEED: %s :: PROCESS: %s :: CELL %s :: %s",
                self.hash, self.seed, RANK, self.cell_id, dt_string
            )

        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
        logger.info(
            "[ END ] SIMU: %s :: SEED: %s :: PROCESS: %s :: CELL %s :: %s",
            self.hash, self.seed, RANK, self.cell_id, dt_string
        )
