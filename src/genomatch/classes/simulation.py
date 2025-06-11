""" Simulation class for the simulation of the homology search process """
import copy
import os
import random
from datetime import datetime
from itertools import accumulate
from os.path import join
from scipy.optimize import curve_fit


import numpy as np
import yaml

import genomatch.classes.donor as dn
import genomatch.classes.filament as fl
import genomatch.classes.genome as gn
import genomatch.classes.tracker as tr
import genomatch.plot as plot


def check_if_exists(path: str) -> bool:
    """ Check if a file exists """
    return os.path.exists(path)


class Simu:
    """ Simulation class for the simulation of the homology search process """

    __slots__ = (
        "uid",
        "rank",
        "cell_id",
        "location",
        "records_dir",
        "trajs_dir",
        "stats_dir",
        "occup_dir",
        "plots_dir",
        "binsize",
        "capture_every",
        "crosslink_density",
        "gamma_k",
        "gamma_theta",
        "kext",
        "kjump",
        "kcis_t",
        "ktrans_t",
        "kon",
        "koff1",
        "koff2",
        "kre",
        "ksize",
        "mismatch_gap",
        "mm_rad54",
        "n_rad54",
        "n_rdh54",
        "n_timepoints",
        "rad54_footprint",
        "seed",
        "plot",
        "plot_format",
        "plot_types",
        "donors_names",
        "idx_to_donor",
        "donor_to_idx",
        "bins_names",
        "filament",
        "genome",
        "tracker",
        "donors",
    )

    def __init__(
        self,
        uid: int,
        rank: int,
        cell_id: int,
        dataset: dict,
        genome: gn.Genome,
        filament: fl.Filament,
        directories: dict[str],
        make_plot: bool = False,
    ):

        self.uid = uid
        self.rank = rank

        self.filament: fl.Filament = copy.deepcopy(filament)
        self.genome: gn.Genome = genome
        self.tracker: tr.Tracker = tr.Tracker.default()
        self.donors: list[dn.Donor] = []

        self.cell_id = int(cell_id)
        self.location: str = directories["simu"]
        self.records_dir: str = directories["records"]
        self.trajs_dir: str = directories["trajs"]
        self.stats_dir: str = directories["stats"]
        self.occup_dir: str = directories["occup"]
        self.plots_dir: str = directories["plots"]

        params = dataset["parameters"]
        self.binsize            = int(params["binsize"])
        self.capture_every      = int(params["capture_every"])
        self.crosslink_density  = int(params["crosslink_density"])
        self.gamma_k            = int(params["gamma_k"])
        self.gamma_theta        = int(params["gamma_theta"])
        self.kre                = float(params["kre"])
        self.kon                = float(params["kon"])
        self.kext               = float(params["kext"])
        self.kjump              = float(params["kjump"])
        self.koff1              = float(params["koff1"])
        self.koff2              = float(params["koff2"])
        self.ksize              = int(params["ksize"])
        self.mismatch_gap       = int(params["mismatch_gap"])
        self.n_rad54            = int(params["n_rad54"])
        self.n_rdh54            = int(params["n_rdh54"])
        self.n_timepoints       = int(params["n_timepoints"])
        self.rad54_footprint    = int(params["rad54_footprint"])
        self.seed               = None
        self.kcis_t            = np.zeros(self.n_timepoints, dtype=float)
        self.ktrans_t          = np.zeros(self.n_timepoints, dtype=float)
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

        if self.capture_every < 1:
            self.capture_every = 1
            
        accepted_plot_formats = ["png", "pdf", "svg", "jpeg", "tiff", "eps"]
        if self.plot_format not in accepted_plot_formats:
            self.plot_format = "png"

        if self.n_timepoints % self.capture_every != 0:
            raise ValueError(
                f"n_timepoints ({self.n_timepoints}) must be a multiple of capture_every ({self.capture_every})"
            )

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
            n_rdh54=self.n_rdh54,
            rad54_footprint=self.rad54_footprint,
        )

        # tracker of simulation dynamics
        self.tracker = tr.Tracker(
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
        copy_yaml_path = join(self.location, str(self.uid) + ".yaml")

        if not os.path.exists(copy_yaml_path):
            with open(copy_yaml_path, "w", encoding="utf-8") as file:
                yaml.dump(dataset, file, default_flow_style=False)

        bin_file = join(self.location, "bins.yaml")
        if not os.path.exists(bin_file):
            with open(bin_file, "w", encoding="utf-8") as f:
                yaml.dump(self.bins_names, f, default_flow_style=False)

        self.exp_jumping()

    def exp_jumping(self):
        # Timepoints for the piecewise exponential calibration
        t_points = np.linspace(0, self.n_timepoints, 5, dtype=int)
        p_cis = np.array([1.0, 0.5, 0.3, 0.2, 0.2], dtype=float)

        # Exponential decay model
        def exp_model(t, alpha, lambd, beta):
            return alpha * np.exp(-lambd * t) + beta

        # Fit the model to experimental points
        p0 = [1.0, 0.0005, 0.05]
        bounds = ([0, 0, 0], [1.5, 1, 1])
        params, _ = curve_fit(exp_model, t_points, p_cis, p0=p0, bounds=bounds)
        alpha, lambd, beta = params

        # Apply model to all timepoints
        t = np.arange(0, self.n_timepoints)
        p_cis_fit = exp_model(t, alpha, lambd, beta)
        p_cis_fit = np.clip(p_cis_fit, 0, 1)  # Ensure valid probability

        p_trans_fit = 1 - p_cis_fit
        self.kcis_t = np.clip(self.kjump * p_cis_fit, 0, 1)
        self.ktrans_t = np.clip(self.kjump * p_trans_fit, 0, 1)


    @staticmethod
    def _get_trials_proportions(*args):
        n = sum(args)
        return [x / n for x in accumulate(args)] if n > 0 else [0] * len(args)

    def _seeding(self, parameters: dict):
        if "force_seed" in parameters:
            self.seed = parameters["force_seed"]
        else:
            seed0 = parameters["seed_zero"]
            self.seed = seed0 + self.uid + self.cell_id
            # to have a 32-bit integer
            self.seed = self.seed % 2**32 - 1

        np.random.seed(self.seed)
        random.seed(self.seed)

    def run(self):
        """main function to run the simulation"""
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
        print(
            f"[START] :: SIMU: {self.uid:>12} | SEED: {self.seed:>12} | RANK: {self.rank:>3} | CELL {self.cell_id:>5} | {dt_string}", flush=True
        )

        # resection modeling using gamma distribution
        gamma_r = np.random.gamma(shape=self.gamma_k, scale=self.gamma_theta)
        t_start = min(int(gamma_r), self.n_timepoints)
        t_end = self.n_timepoints

        # spent the resection time in the dsb vicinity bin
        self.tracker.mobility[:t_start] = self.filament.current_bin_id

        self.filament.update_open_sites_full()
        recombination = False

        r_move_array = np.random.rand(t_end - t_start + 1)
        
        for idx, t in enumerate(range(t_start, t_end)):
            # filament mobility dynamics
            r_move = r_move_array[idx]
            if r_move < self.kjump:
                if r_move < self.kcis_t[t]:
                    # moving in a cis bin
                    new_bin_id = self.genome.cis_bins_idx[int(random.random() * len(self.genome.cis_bins))]
                else:
                    new_bin_id = self.genome.trans_bins_idx[int(random.random() * len(self.genome.trans_bins))]

                self.filament.move(new_bin_id)
            self.tracker.mobility[t] = self.filament.current_bin_id



            # if self.filament.location_type == "cis" and r_move < self.ktrans:                # move the filament into another bin, distant from the dsb vicinity
            #     new_bin_id = int(random.random() * len(self.bins_names))
            #     self.filament.move(new_bin_id)
            #
            # elif self.filament.location_type == "trans" and r_move < self.kcis:                # move back the filament in the dsb vicinity bin
            #     self.filament.move(self.filament.dsb_bin_id)
            #
            # self.tracker.mobility[t] = self.filament.current_bin_id
                
            # filament actions dynamics
            a, b, c, d = 1, 1, 1, 2
            h_trials, h_free, h_bound, h_ext, h_dloop = (
                self.filament.get_total_trials(a, b, c, d)
            )
            self.tracker.counter["n_attempts"] += h_trials
            p1, p2, p3, p4, _ = Simu._get_trials_proportions(
                h_free, h_bound, h_ext, h_dloop, 2 * h_dloop
            )

            rr = np.random.rand(4 * h_trials)
            r_trial_array = rr[:h_trials]
            r_kon_array = rr[h_trials : 2 * h_trials]
            r_koff1_array = rr[2 * h_trials : 3 * h_trials]
            r_kext_array = rr[3 * h_trials : 4 * h_trials]

            r_kon_idx = 0
            r_koff1_idx = 0
            r_kext_idx = 0

            for r_trial in r_trial_array:
                if r_trial < p1:
                    r_kon = r_kon_array[r_kon_idx]
                    if r_kon < self.kon:
                        self.filament.kmer_sampling(
                            genome=self.genome,
                            t=t,
                            donors=self.donors,
                            tracker=self.tracker,
                        )
                    r_kon_idx += 1

                elif r_trial < p2:
                    r_koff1 = r_koff1_array[r_koff1_idx]
                    if r_koff1 < self.koff1:
                        self.filament.fragment_disruption(
                            t=t,
                            r_koff1=r_koff1,
                            koff1=self.koff1,
                            tracker=self.tracker
                        )
                    r_koff1_idx += 1

                elif r_trial < p3:
                    r_kext = r_kext_array[r_kext_idx]
                    r_kext_idx += 1
                    if r_kext < self.kext:
                        self.filament.extension(
                            genome=self.genome,
                            tracker=self.tracker,
                            t=t,
                            mismatch_gap=self.mismatch_gap
                        )

                elif r_trial < p4:
                    self.filament.dloop_disruption(
                        t=t,
                        koff2=self.koff2,
                        tracker=self.tracker,
                    )

                else:
                    recombination = self.filament.recombine(
                        donors=self.donors,
                        t=t,
                        kre=self.kre,
                        tracker=self.tracker
                    )

                    if recombination:
                        break


            if t % self.capture_every == 0:
                time_record = t // self.capture_every
                self.filament.update_records(
                    t=time_record,
                    genome=self.genome,
                    tracker=self.tracker,
                )

            if recombination:
                break

        self.tracker.summarize()

        if self.cell_id == 0:
            # save summary attr for aggregation later (just once, with cell id 0)
            attr_summary_path = join(
                self.stats_dir, f"{self.filament.name}_summary_attributes.yaml"
            )
            self.tracker.save_summary_attr(attr_summary_path)

        yaml_stat_path = join(
            self.stats_dir, f"{self.filament.name}_summary_cell_{self.cell_id}.yaml"
        )
        yaml_dloops_specs_path = join(
            self.stats_dir, f"{self.filament.name}_dloops_specs_cell_{self.cell_id}.yaml"
        )
        npz_traj_path = join(
            self.trajs_dir, f"{self.filament.name}_track_traj_cell_{self.cell_id}.npz"
        )
        self.tracker.save_summary(yaml_stat_path)
        self.tracker.save_traj(npz_traj_path)
        self.tracker.save_dloops(yaml_dloops_specs_path)

        if self.plot and len(self.plot_types) > 0:
            # individual trajectory plot
            npz_traj = np.load(npz_traj_path, allow_pickle=True)
            _possible_plots: list[str] = [
                "n_bp_associated",
                "n_bp_homologous",
                "n_bp_heterologous",
                "mobility",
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
                    outdir=self.plots_dir,
                    plot_format=self.plot_format,
                )

            # occupancy matrix
            occu_npz_path = join(
                self.occup_dir,
                f"{self.filament.name}_occupancy_matrix_cell_{self.cell_id}.npz",
            )
            self.filament.occupancy.save(
                c_id=self.cell_id,
                path=occu_npz_path,
                rad54mat=self.filament.rad54_matrix,
                rdh54mat=self.filament.rdh54_matrix,
            )

            if "occupancy_states_cell" in self.plot_types:
                plot.plot_occupancy(occu_npz_path, self.plots_dir, self.plot_format)

            if "bins_contacts_cell" in self.plot_types:
                plot.plot_bins_heatmap(
                    mat=npz_traj["bins_contacts"],
                    attr=f"bins_contacts_cell_{self.cell_id}",
                    bins=self.genome.bins_names,
                    filament_name=self.filament.name,
                    plots_dir=self.plots_dir,
                    capture_every=self.capture_every,
                    timepoints=self.n_timepoints,
                    plot_format=self.plot_format,
                )

        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
        print(
            f"[ END ] :: SIMU: {self.uid:>12} | SEED: {self.seed:>12} | RANK: {self.rank:>3} | CELL {self.cell_id:>5} | {dt_string}", flush=True
        )
