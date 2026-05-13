""" Simulation class for the simulation of the homology search process """
import os
import random
import warnings
from datetime import datetime
from os.path import join
from typing import List

import numpy as np
import yaml

import sherpa.classes.donor as dn
import sherpa.classes.filament as fl
import sherpa.classes.genome as gn
import sherpa.classes.tracker as tr
import sherpa.plot as plot


class Simu:
    """Simulation of the homology search process."""

    __slots__ = (
        # ------------------------------------------------------------------
        # Identity / execution context
        # ------------------------------------------------------------------
        "uid",
        "rank",
        "verbose",
        "cell_id",
        "seed",

        # ------------------------------------------------------------------
        # Core objects
        # ------------------------------------------------------------------
        "genome",
        "filament",
        "tracker",
        "donors",

        # ------------------------------------------------------------------
        # Directories / output locations
        # ------------------------------------------------------------------
        "location",
        "records_dir",
        "trajs_dir",
        "stats_dir",
        "occup_dir",
        "plots_dir",

        # ------------------------------------------------------------------
        # Global metadata
        # ------------------------------------------------------------------
        "binsize",
        "bins_names",
        "ksize",

        # ------------------------------------------------------------------
        # Simulation parameters
        # ------------------------------------------------------------------
        "capture_every",
        "cis_window",
        "gamma_k",
        "gamma_theta",
        "kon",
        "koff1",
        "koff2",
        "kdloop",
        "kext",
        "kjump",
        "krec",
        "kcis_t",
        "ktrans_t",
        "mm_gap",
        "n_hours",
        "n_rad54",
        "n_rdh54",
        "n_timepoints",
        "pcis_inf",
        "tau_open",
        "rad54_fp",
        "resec_time_avg",
        "resec_time_sd",
        "reset_sc_level",

        # ------------------------------------------------------------------
        # Plotting
        # ------------------------------------------------------------------
        "plot",
        "plot_format",
        "plot_types",

        # ------------------------------------------------------------------
        # Donor-related metadata
        # ------------------------------------------------------------------
        "donors_names",
        "idx_to_donor",
        "donor_to_idx",

        # ------------------------------------------------------------------
        # Pre-allocated scratch buffers (re-used every step)
        # ------------------------------------------------------------------
        "_events_buf",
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
    ) -> None:
        # ------------------------------------------------------------------
        # Identity / execution context
        # ------------------------------------------------------------------
        self.uid: str = str(uid)
        self.rank: int = int(rank)
        self.verbose: bool = bool(verbose)
        self.cell_id: int = int(cell_id)
        self.seed: int | None = None

        # ------------------------------------------------------------------
        # Core objects
        # ------------------------------------------------------------------
        self.genome: gn.Genome = genome
        self.filament: fl.Filament = filament.spawn_replicate()
        self.tracker: tr.Tracker = tr.Tracker.default()
        self.donors: list[dn.Donor] = donors

        # ------------------------------------------------------------------
        # Global metadata
        # ------------------------------------------------------------------
        self.binsize: int = self.genome.binsize
        self.ksize: int = self.filament.ksize
        self.bins_names: list[str] = self.genome.bins_names

        # ------------------------------------------------------------------
        # Directories / output locations
        # ------------------------------------------------------------------
        self.location: str = directories["simu"]
        self.records_dir: str = directories["records"]
        self.trajs_dir: str = directories["trajs"]
        self.stats_dir: str = directories["stats"]
        self.occup_dir: str = directories["occup"]
        self.plots_dir: str = directories["plots"]

        # ------------------------------------------------------------------
        # Simulation parameters
        # ------------------------------------------------------------------
        params = dataset["parameters"]

        self.capture_every: int     = int(params["capture_every"])
        self.cis_window: int        = int(params["cis_window"])

        self.kon: float             = float(params["kon"])
        self.koff1: float           = float(params["koff1"])
        self.koff2: float           = float(params["koff2"])
        self.kdloop: float          = float(params["kdloop"])
        self.kext: float            = float(params["kext"])
        self.kjump: float           = float(params["kjump"])
        self.pcis_inf: float        = float(params["pcis_inf"])
        self.tau_open: float        = float(params["tau_open"])
        self.krec: float             = float(params["krec"])

        self.mm_gap: int            = int(params["mm_gap"])
        self.n_hours: int           = int(params["n_hours"])
        self.n_rad54: int           = int(params["n_rad54"])
        self.n_rdh54: int           = int(params["n_rdh54"])
        self.n_timepoints: int      = int(params["n_timepoints"])
        self.rad54_fp: int          = int(params["rad54_fp"])
        self.resec_time_avg: float  = float(params["resec_time_avg"])
        self.resec_time_sd: float   = float(params["resec_time_sd"])
        self.reset_sc_level: int    = int(params["reset_sc_level"])


        self.kcis_t: np.ndarray     = np.zeros(self.n_timepoints, dtype=float)
        self.ktrans_t: np.ndarray   = np.zeros(self.n_timepoints, dtype=float)

        # ------------------------------------------------------------------
        # Plotting
        # ------------------------------------------------------------------
        self.plot: bool             = bool(make_plot)
        self.plot_format: str       = dataset["plots"]["format"]
        self.plot_types: list[str]  = dataset["plots"]["traj"]["list"]

        if not self.plot_types:
            self.plot_types = []
            self.plot = False

        # ------------------------------------------------------------------
        # Donor-related metadata
        # ------------------------------------------------------------------
        self.donors_names: list[str] = []
        self.idx_to_donor: dict[int, str] = {}
        self.donor_to_idx: dict[str, int] = {}

        # ------------------------------------------------------------------
        # Pre-allocated event buffer for _sample_events. Each step at most one
        # event per k-mer site (binomials are drawn from disjoint populations
        # bounded by n_kmer_sites), so this is a safe upper bound and avoids
        # one np.empty allocation per step.
        # ------------------------------------------------------------------
        self._events_buf: np.ndarray = np.empty(self.filament.n_kmer_sites, dtype=np.uint8)

        # ------------------------------------------------------------------
        # Final setup
        # ------------------------------------------------------------------
        self._seeding(params)
        self._build(dataset)

    def _build(self, dataset: dict) -> None:
        # ------------------------------------------------------------------
        # Basic validation / normalization
        # ------------------------------------------------------------------
        if self.capture_every < 1:
            self.capture_every = 1

        accepted_plot_formats = {"png", "pdf", "svg", "jpeg", "tiff", "eps"}
        if self.plot_format not in accepted_plot_formats:
            self.plot_format = "png"

        if self.n_timepoints % self.capture_every != 0:
            raise ValueError(
                f"n_timepoints ({self.n_timepoints}) must be a multiple of "
                f"capture_every ({self.capture_every})"
            )

        # ------------------------------------------------------------------
        # Donor indexing
        # ------------------------------------------------------------------
        for donor_idx, donor in enumerate(self.donors):
            self.donors_names.append(donor.name)
            self.donor_to_idx[donor.name] = donor_idx
            self.idx_to_donor[donor_idx] = donor.name

        # ------------------------------------------------------------------
        # Filament: place Rad54 / Rdh54
        # ------------------------------------------------------------------
        self.filament.place_prot54(
            n_rad54=self.n_rad54,
            n_rdh54=self.n_rdh54,
            rad54_footprint=self.rad54_fp,
        )

        # ------------------------------------------------------------------
        # Genome: define cis / trans bins relative to the DSB bin
        # ------------------------------------------------------------------
        self.genome.set_cis_trans_bins(
            dsb_bin_idx=self.filament.dsb_bin_id,
            cis_window_size=self.cis_window,
        )

        # ------------------------------------------------------------------
        # Tracker
        # ------------------------------------------------------------------
        self.tracker = tr.Tracker(
            cell_id=self.cell_id,
            fil_name=self.filament.name,
            fil_size=self.filament.size,
            tp=self.n_timepoints,
            capture=self.capture_every,
            bins=self.bins_names,
            donors=self.donors_names,
            cis_bins_id=self.genome.cis_bins_idx,
        )

        # ------------------------------------------------------------------
        # Traceability files
        # ------------------------------------------------------------------
        copy_yaml_path = join(self.location, f"{self.uid}.yaml")
        if not os.path.exists(copy_yaml_path):
            with open(copy_yaml_path, "w", encoding="utf-8") as file:
                yaml.dump(dataset, file, default_flow_style=False)

        bins_file = join(self.location, "bins_meta.yaml")
        bins_data: dict = {
            "bin_size": self.binsize,
            "bins_names": self.bins_names,
            "dsb_bin_id": self.filament.dsb_bin_id,
            "cis_bins_id": self.genome.cis_bins_idx,
        }

        for donor in self.donors:
            bins_data[f"donor_{donor.name}_bins"] = donor.bins_str

        if not os.path.exists(bins_file):
            with open(bins_file, "w", encoding="utf-8") as file:
                yaml.dump(bins_data, file, default_flow_style=False)

    def _compute_gamma_properties(self) -> None:
        # time in minutes
        # e.g. 45 min +/- 15 min -> avg = 45, sd = 15
        avg = self.resec_time_avg
        sd  = self.resec_time_sd

        # convert to timepoints using n_hours and n_timepoints
        avg_tp = int(round((avg / 60) / self.n_hours * self.n_timepoints))
        sd_tp = int(round((sd / 60) / self.n_hours * self.n_timepoints))

        # Convert mean and sd to gamma shape (k) and scale (theta)
        self.gamma_k        = int((avg_tp / sd_tp) ** 2)
        self.gamma_theta    = int((sd_tp ** 2) / avg_tp)


    def _init_jump_probabilities(self) -> None:
        """
        Initialize time-dependent jump probabilities.

        The filament alternates strictly between cis and trans (fold / unfold);
        cis -> cis and trans -> trans jumps are forbidden. The arrays here are
        the per-step *conditional* transition probabilities of a two-state
        Markov chain:
            - self.ktrans_t = kjump * ptrans(t)  : P(cis -> trans | in cis)
            - self.kcis_t   = kjump * pcis(t)    : P(trans -> cis | in trans)

        Stationary occupancy of the chain is then
            pi_cis(t)   = pcis(t)
            pi_trans(t) = 1 - pcis(t)
        so the time spent in cis vs trans matches the desired ratios on
        average, while every jump is a true cis <-> trans alternation.

        pcis(t) is modelled as a single exponential relaxation from the
        post-resection initial condition (filament at the DSB, pcis = 1) to
        an asymptotic cis fraction:
            pcis(t) = pcis_inf + (1 - pcis_inf) * exp(-t / tau_open)
        with tau_open expressed in hours and converted to step units.
        """
        # Convert tau_open (hours) into simulation step units
        tau_steps = (self.tau_open / self.n_hours) * self.n_timepoints
        if tau_steps <= 0.0:
            raise ValueError("tau_open must be strictly positive.")

        t = np.arange(self.n_timepoints, dtype=float)
        p_cis = self.pcis_inf + (1.0 - self.pcis_inf) * np.exp(-t / tau_steps)
        np.clip(p_cis, 0.0, 1.0, out=p_cis)
        p_trans = 1.0 - p_cis

        self.kcis_t = self.kjump * p_cis
        self.ktrans_t = self.kjump * p_trans

        # Safety clamp in case kjump is large
        np.clip(self.kcis_t, 0.0, 1.0, out=self.kcis_t)
        np.clip(self.ktrans_t, 0.0, 1.0, out=self.ktrans_t)

    def _seeding(self, parameters: dict):
        if "force_seed" in parameters:
            self.seed = parameters["force_seed"]
        else:
            import sherpa.utils as _ut
            seed0 = int(parameters["seed_zero"])
            uid_int = _ut.uid_to_seed_int(self.uid)
            self.seed = (seed0 + uid_int + self.cell_id) % 2**32

        np.random.seed(self.seed)
        random.seed(self.seed)

    @staticmethod
    def _sample_competing_events(n: int, p_a: float, p_b: float) -> tuple[int, int]:
        """
        Exclusive multinomial sampling for two competing events A and B
        on a population of size n.

        Each entity undergoes at most one event per timestep:
            - event A with probability p_a
            - event B with probability p_b
            - no event with probability 1 - p_a - p_b

        Uses two nested Binomials to enforce mutual exclusivity:
            1. Binomial(n, p_a + p_b)          → how many entities react at all
            2. Binomial(n_events, p_b / p_tot) → how many of those are type B
        """
        if n <= 0 or p_a <= 0.0 and p_b <= 0.0:
            return 0, 0

        p_tot = min(p_a + p_b, 1.0)

        n_events = np.random.binomial(n, p_tot)
        if n_events == 0:
            return 0, 0

        n_b = np.random.binomial(n_events, p_b / p_tot)
        return n_events - n_b, n_b

    def _sample_events(self) -> np.ndarray:
        """
        Sample all events occurring during the current timestep.

        Event codes
        -----------
        0 : kon
        1 : koff1
        2 : kdloop
        3 : kext
        4 : koff2
        5 : recombination
        """

        # --- filament population sizes ---
        n_free, n_bound, n_ext, n_dloop_ready, n_dloop = self.filament.get_population_sizes()

        # --- kon on free segments ---
        n_kon_events = (
            np.random.binomial(n_free, self.kon)
            if (self.kon > 0.0 and n_free > 0)
            else 0
        )

        # --- koff1 & kext: exclusive competition on extendable vs non-extendable bound ---
        #  n_bound       = all bound segments
        #  n_ext         = extendable ones (subset of bound -> n_ext <= n_bound)
        #  n_dloop_ready = ready for D-loop formation, but not extendable
        #                  (subset of bound -> n_dloop_ready <= n_bound)
        #
        # We split the bound population into 3 groups:
        #    - dead-end bound     -> only koff1
        #    - extendable bound   -> exclusive competition: koff1 OR kext (NOT both)
        #    - dloop-ready bound  -> exclusive competition: koff1 OR kdloop (NOT both)

        # n_ext and n_dloop_ready are subsets of n_bound.
        n_dead_end = n_bound - n_ext - n_dloop_ready

        # koff1 applies to non-extendable / non-dloop-ready bound only
        n_koff1_dead_end = (
            np.random.binomial(n_dead_end, self.koff1)
            if (self.koff1 > 0.0 and n_dead_end > 0)
            else 0
        )

        # For extendable ones: exclusive competition between koff1 and kext
        n_koff1_ext, n_kext_events = self._sample_competing_events(
            n=n_ext,
            p_a=self.koff1,  # dissociation
            p_b=self.kext,  # extension
        )

        # For dloop-ready ones: exclusive competition between koff1 and kdloop
        n_koff1_dloop, n_kdloop_events = self._sample_competing_events(
            n=n_dloop_ready,
            p_a=self.koff1,  # dissociation
            p_b=self.kdloop,  # D-loop formation
        )

        # Total koff1 from both sub-populations
        n_koff1_events = n_koff1_dead_end + n_koff1_ext + n_koff1_dloop

        # --- koff2 & krec: exclusive stochastic competition on the D-loop population ---
        # Same logic as above:
        #   each D-loop can either disrupt (koff2) OR recombine (krec), but NOT BOTH.
        n_koff2_events, n_recomb_events = self._sample_competing_events(
            n=n_dloop,
            p_a=self.koff2,  # disruption
            p_b=self.krec,  # recombination
        )

        # --- build a randomized event array ---
        n_events = (
                n_kon_events
                + n_koff1_events
                + n_kdloop_events
                + n_kext_events
                + n_koff2_events
                + n_recomb_events
        )

        # Slice a view from the pre-allocated buffer (no per-step allocation).
        # Returning a slice is safe because the caller iterates it within the
        # current step; we overwrite it on the next call.
        events = self._events_buf[:n_events]
        if n_events == 0:
            return events

        i = 0

        if n_kon_events:
            events[i:i + n_kon_events] = 0
            i += n_kon_events

        if n_koff1_events:
            events[i:i + n_koff1_events] = 1
            i += n_koff1_events

        if n_kdloop_events:
            events[i:i + n_kdloop_events] = 2
            i += n_kdloop_events

        if n_kext_events:
            events[i:i + n_kext_events] = 3
            i += n_kext_events

        if n_koff2_events:
            events[i:i + n_koff2_events] = 4
            i += n_koff2_events

        if n_recomb_events:
            events[i:i + n_recomb_events] = 5

        # Single event -> no shuffle needed; saves a numpy call on the
        # frequent tails of the event distribution.
        if n_events > 1:
            np.random.shuffle(events)
        return events

    def run(self):
        """
        Public wrapper around _run().
        Captures warnings and exceptions, and enriches them with simulation context.
        """

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")  # capture ALL warnings

            try:
                result = self._run()

            except Exception as e:
                msg = (
                    f"[SIM CRASH] UID={self.uid} | CELL={self.cell_id} | "
                    f"SEED={self.seed} | RANK={self.rank} | "
                    f"ERROR={type(e).__name__}: {e}"
                )
                raise RuntimeError(msg) from e

            # --- Handle warnings AFTER execution ---
            if caught_warnings:
                formatted = []
                for w in caught_warnings:
                    formatted.append(
                        f"{w.category.__name__}: {w.message} "
                        f"(file={w.filename}, line={w.lineno})"
                    )

                msg = (
                        f"[SIM WARNING] UID={self.uid} | CELL={self.cell_id} | "
                        f"SEED={self.seed} | RANK={self.rank} | "
                        + " | ".join(formatted)
                )

                # OPTION 1: just a log
                print(msg)

                # OPTION 2 : transform to crash
                # raise RuntimeError(msg)

            return result

    def _run(self):
        """main function to run the simulation"""
        if self.verbose:
            now = datetime.now()
            dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
            print(
                f"[SIM] :: [START] : {self.uid:>12} | SEED: {self.seed:>12} | RANK: {self.rank:>3} | CELL {self.cell_id:>5} | {dt_string}", flush=True
            )

        # resection modeling using gamma distribution
        self._compute_gamma_properties()
        gamma_r = np.random.gamma(shape=self.gamma_k, scale=self.gamma_theta)
        t_start = min(int(gamma_r), self.n_timepoints)
        t_end = self.n_timepoints
        self._init_jump_probabilities()

        # spent the resection time in the dsb vicinity bin
        self.tracker.mobility[:t_start] = self.filament.current_bin_id

        self.filament.update_open_sites_full()

        n_steps             = t_end - t_start
        r_move_array        = np.random.rand(n_steps)
        cis_bins_idx_set    = set(self.genome.cis_bins_idx)
        n_bins              = len(self.bins_names)
        bins_parsed: list[tuple[int, int]] = [
            (int(b[:b.index(":")]), int(b[b.index(":") + 1:]))
            for b in self.bins_names
        ]

        blacklist_set       = set(self.genome.blacklist_bins_idx)
        valid_cis_bins      = np.array(
            list(cis_bins_idx_set - blacklist_set),
            dtype=np.uint32,
        )
        valid_trans_bins    = np.array(
            list(set(self.genome.trans_bins_idx) - blacklist_set),
            dtype=np.uint32,
        )

        # Precompute random moves (one numpy call beats N scalar draws)
        cis_choices   = np.random.choice(valid_cis_bins, size=n_steps)
        trans_choices = np.random.choice(valid_trans_bins, size=n_steps)

        # --- Initial viewpoint-dependent probabilities ---
        # set-up kmers X Hi-C matrix probas
        self.filament.move(self.filament.dsb_bin_id, force=True)

        # Hot-loop local bindings: each `self.attr` lookup costs one dict probe.
        # Hoisting them shaves ~10-20% off the per-step Python overhead.
        filament         = self.filament
        tracker          = self.tracker
        tracker_mobility = tracker.mobility
        genome           = self.genome
        donors           = self.donors
        cis_set          = cis_bins_idx_set
        kcis_t           = self.kcis_t
        ktrans_t         = self.ktrans_t
        reset_level      = self.reset_sc_level
        do_reset         = reset_level > 0
        mismatch_gap     = self.mm_gap
        capture_every    = self.capture_every
        sample_events    = self._sample_events

        for idx, t in enumerate(range(t_start, t_end)):
            r_move = r_move_array[idx]

            # Two-state telegraph dynamics: the filament alternates cis <-> trans
            # (fold / unfold). State is read from current_bin_id; only the
            # opposite transition is allowed at each step.
            if filament.current_bin_id in cis_set:
                # cis -> trans only, with rate kjump * ptrans(t)
                if r_move < ktrans_t[t]:
                    filament.move(int(trans_choices[idx]))
                    if do_reset:
                        filament.reset(t=t, tracker=tracker, level=reset_level)
            else:
                # trans -> cis only, with rate kjump * pcis(t)
                if r_move < kcis_t[t]:
                    filament.move(int(cis_choices[idx]))
                    if do_reset:
                        filament.reset(t=t, tracker=tracker, level=reset_level)

            tracker_mobility[t] = filament.current_bin_id

            # --- sample events ---
            events = sample_events()

            # --- apply events ---
            recombination = False
            for ev in events:
                if ev == 0:  # kon
                    filament.kmer_sampling(
                        t=t,
                        n_bins=n_bins,
                        bins_parsed=bins_parsed,
                        donors=donors,
                        tracker=tracker,
                    )

                elif ev == 1:  # koff1
                    filament.fragment_disruption(
                        t=t,
                        tracker=tracker,
                    )

                elif ev == 2:  # kdloop
                    filament.dloop_formation(
                        genome=genome,
                        t=t,
                        tracker=tracker,
                        mismatch_gap=mismatch_gap,
                    )

                elif ev == 3:  # kext
                    filament.extension(
                        genome=genome,
                        t=t,
                        tracker=tracker,
                        mismatch_gap=mismatch_gap,
                    )

                elif ev == 4:  # koff2
                    filament.dloop_disruption(
                        t=t,
                        tracker=tracker,
                    )

                else:  # recombination
                    recombination = filament.recombine(
                        t=t,
                        tracker=tracker,
                    )
                    if recombination:
                        break


            if t % capture_every == 0:
                time_record = t // capture_every
                filament.update_records(t=time_record, tracker=tracker)

            if recombination:
                break

        self.tracker.summarize()
        npz_traj_path = join(
            self.trajs_dir, f"{self.filament.name}_track_traj_cell_{self.cell_id}.npz"
        )
        json_stat_path = join(
            self.stats_dir, f"{self.filament.name}_stats_cell_{self.cell_id}.json"
        )
        self.tracker.save_traj_npz(npz_traj_path)
        self.tracker.save_stats_json(json_stat_path)

        if self.plot and len(self.plot_types) > 0:
            # individual trajectory plot
            npz_traj = np.load(npz_traj_path, allow_pickle=True)
            _possible_plots: List[str] = [
                "n_bp_total",
                "n_bp_homologous",
                "n_bp_genome_wide",
                "mobility",
            ]

            for attr in self.plot_types:
                if attr not in _possible_plots:
                    continue
                if attr == "mobility":
                    y_max = n_bins
                elif 'n_bp' in attr:
                    y_max = self.filament.size
                else:
                    y_max = None

                plot.plot_trajectories(
                    mat             =   npz_traj[attr],
                    attr            =   attr,
                    filament_name   =   self.filament.name,
                    y_max           =   y_max,
                    x_max           =   self.n_timepoints,
                    n_hours         =   self.n_hours,
                    cell_id         =   self.cell_id,
                    outdir          =   self.plots_dir,
                    plot_format     =   self.plot_format,
                )

            # occupancy matrix
            occu_npz_path = join(
                self.occup_dir,
                f"{self.filament.name}_occupancy_matrix_cell_{self.cell_id}.npz",
            )
            self.filament.occupancy.save(
                c_id                =   self.cell_id,
                path                =   occu_npz_path,
                rad54mat            =   self.filament.rad54_matrix,
                rdh54mat            =   self.filament.rdh54_matrix,
            )

            if "occupancy_states_cell" in self.plot_types:
                plot.plot_occupancy(
                    occupancy_npz   = occu_npz_path,
                    outdir          =   self.plots_dir,
                    n_hours         =   self.n_hours,
                    plot_format     =   self.plot_format
                )

            if "bins_contacts_cell" in self.plot_types:
                plot.plot_bins_heatmap(
                    mat             =   npz_traj["bins_contacts"],
                    attr            =   f"bins_contacts_cell_{self.cell_id}",
                    bins            =   self.genome.bins_names,
                    filament_name   =   self.filament.name,
                    plots_dir       =   self.plots_dir,
                    capture_every   =   self.capture_every,
                    timepoints      =   self.n_timepoints,
                    n_hours         =   self.n_hours,
                    plot_format     =   self.plot_format,
                )

        if self.verbose:
            now = datetime.now()
            dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
            print(
                f"[SIM] :: [END  ] : {self.uid:>12} | SEED: {self.seed:>12} | RANK: {self.rank:>3} | CELL {self.cell_id:>5} | {dt_string}", flush=True
            )