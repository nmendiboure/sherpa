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
        "verbose",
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
        "cis_window",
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
        "reset_lvl",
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
        donors: list[dn.Donor],
        directories: dict[str, str],
        make_plot: bool = False,
        verbose: bool = False,
    ):

        self.uid = uid
        self.rank = rank
        self.verbose = verbose

        self.filament: fl.Filament = copy.deepcopy(filament)
        self.genome: gn.Genome = genome
        self.tracker: tr.Tracker = tr.Tracker.default()
        self.donors: list[dn.Donor] = donors

        self.binsize = self.genome.binsize
        self.ksize = self.filament.ksize

        self.cell_id = int(cell_id)
        self.location: str = directories["simu"]
        self.records_dir: str = directories["records"]
        self.trajs_dir: str = directories["trajs"]
        self.stats_dir: str = directories["stats"]
        self.occup_dir: str = directories["occup"]
        self.plots_dir: str = directories["plots"]

        params = dataset["parameters"]
        self.capture_every      = int(params["capture_every"])
        self.cis_window         = int(params["cis_window"])
        self.crosslink_density  = int(params["crosslink_density"])
        self.gamma_k            = int(params["gamma_k"])
        self.gamma_theta        = int(params["gamma_theta"])
        self.kre                = float(params["kre"])
        self.kon                = float(params["kon"])
        self.kext               = float(params["kext"])
        self.kjump              = float(params["kjump"])
        self.koff1              = float(params["koff1"])
        self.koff2              = float(params["koff2"])
        self.mismatch_gap       = int(params["mismatch_gap"])
        self.n_rad54            = int(params["n_rad54"])
        self.n_rdh54            = int(params["n_rdh54"])
        self.n_timepoints       = int(params["n_timepoints"])
        self.rad54_footprint    = int(params["rad54_footprint"])
        self.kcis_t             = np.zeros(self.n_timepoints, dtype=float)
        self.ktrans_t           = np.zeros(self.n_timepoints, dtype=float)
        self.reset_lvl          = int(params["reset_lvl"])
        self.seed               = None

        self._seeding(params)

        self.plot = make_plot
        self.plot_format = dataset["plotting"]["plot_format"]
        self.plot_types = dataset["plotting"]["plot_types"]

        # donors related attributes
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
        for ii_d, d in enumerate(self.donors):
            self.donors_names.append(d.name)
            self.donor_to_idx[d.name] = ii_d
            self.idx_to_donor[ii_d] = d.name

        # filament
        self.filament.set_occupancy(
            n_timepoints=self.n_timepoints, every=self.capture_every
        )
        self.filament.place_prot54(
            n_rad54=self.n_rad54,
            n_rdh54=self.n_rdh54,
            rad54_footprint=self.rad54_footprint,
        )

        # genome setting cis / trans bins according to
        # the dsb bin and cis_window size
        self.genome.set_cis_trans_bins(
            dsb_bin_idx=self.filament.dsb_bin_id,
            cis_window_size=self.cis_window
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
            cis_bins_id=self.genome.cis_bins_idx,
            crosslink_density=self.crosslink_density,
        )

        # logging files and traceability
        copy_yaml_path = join(self.location, str(self.uid) + ".yaml")

        if not os.path.exists(copy_yaml_path):
            with open(copy_yaml_path, "w", encoding="utf-8") as file:
                yaml.dump(dataset, file, default_flow_style=False)

        bin_file = join(self.location, "bins.yaml")
        if not os.path.exists(bin_file):
            with open(bin_file, "w", encoding="utf-8") as f:
                yaml.dump(self.bins_names, f, default_flow_style=False)

    def exp_jumping(self, t_start: int, t_end: int):
        # Timepoints for the piecewise exponential calibration
        t_points = np.linspace(t_start, t_end, 5, dtype=int)
        p_cis = np.array([0.99, 0.5, 0.3, 0.2, 0.15], dtype=float)

        # Exponential decay model
        def exp_model(t_, alpha_, lambd_, beta_):
            return alpha_ * np.exp(-lambd_ * t_) + beta_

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
        if self.verbose:
            now = datetime.now()
            dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
            print(
                f"[SIM] :: [START] : {self.uid:>12} | SEED: {self.seed:>12} | RANK: {self.rank:>3} | CELL {self.cell_id:>5} | {dt_string}", flush=True
            )

        # resection modeling using gamma distribution
        gamma_r = np.random.gamma(shape=self.gamma_k, scale=self.gamma_theta)
        t_start = min(int(gamma_r), self.n_timepoints)
        t_end = self.n_timepoints
        self.exp_jumping(0, t_end)

        # spent the resection time in the dsb vicinity bin
        self.tracker.mobility[:t_start] = self.filament.current_bin_id

        self.filament.update_open_sites_full()
        recombination = False

        r_move_array = np.random.rand(t_end - t_start + 1)
        cis_bins_idx = self.genome.cis_bins_idx
        n_bins = len(self.bins_names)

        valid_cis_bins = np.array(list(set(cis_bins_idx) - set(self.genome.blacklist_bins_idx)), dtype=int)
        valid_all_bins = np.array(list(set(range(n_bins)) - set(self.genome.blacklist_bins_idx)), dtype=int)

        # Precompute random moves
        cis_choices = np.random.choice(valid_cis_bins, size=t_end - t_start)
        trans_choices = np.random.choice(valid_all_bins, size=t_end - t_start)

        for idx, t in enumerate(range(t_start, t_end)):
            r_move = r_move_array[idx]
            if r_move < self.kjump:
                # Determine cis or trans move directly
                if r_move < self.kcis_t[t]:
                    new_bin_id = cis_choices[idx]
                else:
                    new_bin_id = trans_choices[idx]

                current_bin = self.filament.current_bin_id

                # Check if move is trans
                if new_bin_id not in cis_bins_idx or current_bin not in cis_bins_idx:
                    self.filament.reset(t=t, tracker=self.tracker, level=self.reset_lvl)

                self.filament.move(int(new_bin_id))

            self.tracker.mobility[t] = self.filament.current_bin_id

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

        if self.verbose:
            now = datetime.now()
            dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
            print(
                f"[SIM] :: [END  ] : {self.uid:>12} | SEED: {self.seed:>12} | RANK: {self.rank:>3} | CELL {self.cell_id:>5} | {dt_string}", flush=True
            )
