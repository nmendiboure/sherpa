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
import sherpa.classes.kinetics as kn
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

        # Time discretization
        "time_grid",
        "dt_seconds",
        "n_hours",
        "n_timepoints",

        # ------------------------------------------------------------------
        # Kinetic parameters.
        #   r_*       physical rates (1/min, or nt/min for r_elong), dt-independent
        #   kon/koff* per-step Bernoulli probabilities derived from r_* in _build
        #   r_elong   processive extension velocity -- no probability counterpart
        # ------------------------------------------------------------------
        "r_on",        # 1/min   k-mer association              -> kon
        "r_off1",      # 1/min   fragment dissociation          -> koff1
        "r_dloop",     # 1/min   nascent D-loop formation       -> kdloop
                       #         (folds Rad54 engagement and the silent
                       #         competition with Rdh54 into one rate)
        "r_off2",      # 1/min   nascent D-loop reversal        -> koff2  (flat spontaneous reversal / sink)
        "r_dext",      # 1/min   extension nascent -> extended  -> kdext  (size + heteroduplex-rejection gated)
        # Extended-D-loop fate, parameterized as {exit rate, commit fraction}:
        "r_ext_exit",  # 1/min   total rate of leaving the extended state (= koff3 + krecomb)
        "f_commit",    #         fraction of exits that COMMIT (terminal); 1 - f_commit reverses (SDSA)
        "r_off3",      # 1/min   derived: (1 - f_commit) * r_ext_exit  -> koff3   (flat, non-terminal, SDSA turnover)
        "r_recomb",    # 1/min   derived: f_commit * r_ext_exit        -> krecomb (flat, terminal)
        "r_jump",      # 1/min   filament relocation            -> kjump
        "r_elong",     # nt/min  Rad51 processive elongation velocity
        "kon",
        "koff1",
        "kdloop",
        "koff2",
        "kdext",
        "koff3",
        "krecomb",
        "kjump",

        # cis/trans telegraph: per-step jump probabilities, time-resolved
        #   ktrans_t[t] = P(cis  -> trans at step t)
        #   kcis_t[t]   = P(trans -> cis  at step t)
        "kcis_t",
        "ktrans_t",

        "mm_gap_rad51",
        # p_cis(t) anchors: cis/trans fraction read from data (Hi-C 0h,
        # sshic 2/4h), linearly interpolated; 6/8h held flat for now.
        "pcis_0h",
        "pcis_2h",
        "pcis_4h",
        "pcis_6h",
        "pcis_8h",
        "presyn_time_avg",   # min, presynaptic complex onset
        "presyn_time_sd",    # min
        "r_resec",           # nt/min, Exo1 5' resection (0 = disabled)
        "resec_initial",     # nt of ssDNA exposed at t_onset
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

        # --- Time grid: n_hours + dt (s) -> n_timepoints (derived) ----------
        self.time_grid: kn.TimeGrid = kn.build_time_grid(params)
        self.dt_seconds: float      = self.time_grid.dt_seconds
        self.n_hours: float         = float(self.time_grid.n_hours)
        self.n_timepoints: int      = self.time_grid.n_timepoints

        # --- Rates (1/min, or nt/min for r_elong) ---------------------------
        self.r_on: float            = float(params["r_on"])
        self.r_off1: float          = float(params["r_off1"])
        self.r_dloop: float         = float(params["r_dloop"])
        self.r_off2: float          = float(params["r_off2"])
        self.r_dext: float          = float(params["r_dext"])
        # Extended-D-loop fate as {exit rate, commit fraction}. koff3/krecomb are
        # derived: r_recomb = f_commit*r_ext_exit, r_off3 = (1-f_commit)*r_ext_exit.
        # Back-compat: a YAML may give the two rates directly -> recover the pair.
        if "r_ext_exit" in params or "f_commit" in params:
            self.r_ext_exit: float  = float(params.get("r_ext_exit", 0.0))
            self.f_commit: float    = float(params.get("f_commit", 0.0))
            if not 0.0 <= self.f_commit <= 1.0:
                raise ValueError(
                    f"f_commit must be in [0, 1], got {self.f_commit}."
                )
            self.r_recomb: float    = self.f_commit * self.r_ext_exit
            self.r_off3: float      = (1.0 - self.f_commit) * self.r_ext_exit
        else:
            self.r_off3: float      = float(params.get("r_off3", 0.0))
            self.r_recomb: float    = float(params.get("r_recomb", 0.0))
            self.r_ext_exit: float  = self.r_off3 + self.r_recomb
            self.f_commit: float    = (
                self.r_recomb / self.r_ext_exit if self.r_ext_exit > 0.0 else 0.0
            )
        self.r_jump: float          = float(params["r_jump"])
        self.r_elong: float         = float(params["r_elong"])

        # --- Per-step probabilities (filled in _build) ----------------------
        # No elong counterpart: elongation is processive (r_elong * dt nt/step).
        self.kon: float             = 0.0
        self.koff1: float           = 0.0
        self.kdloop: float          = 0.0
        self.koff2: float           = 0.0
        self.kdext: float           = 0.0
        self.koff3: float           = 0.0
        self.krecomb: float         = 0.0
        self.kjump: float           = 0.0

        # Filament-opening telegraph: p_cis(t) is read straight from the
        # measured cis/trans fraction at 0/2/4/6/8 h (no fitted shape).
        self.pcis_0h: float         = float(params["pcis_0h"])
        self.pcis_2h: float         = float(params["pcis_2h"])
        self.pcis_4h: float         = float(params["pcis_4h"])
        self.pcis_6h: float         = float(params["pcis_6h"])
        self.pcis_8h: float         = float(params["pcis_8h"])

        self.mm_gap_rad51: int            = int(params["mm_gap_rad51"])
        self.presyn_time_avg: float = float(params["presyn_time_avg"])
        self.presyn_time_sd: float  = float(params["presyn_time_sd"])
        # Defaults preserve legacy behavior (r_resec=0 -> fully exposed).

        self.r_resec: float         = float(params.get("r_resec", 0.0))
        self.resec_initial: int     = int(params.get("resec_initial", self.filament.size))
        self.reset_sc_level: int    = int(params["reset_sc_level"])

        self.kcis_t: np.ndarray   = np.zeros(self.n_timepoints, dtype=float)
        self.ktrans_t: np.ndarray = np.zeros(self.n_timepoints, dtype=float)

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
        # Convert rates (1/min) -> per-step Bernoulli probabilities.
        # Calibration warnings are emitted once on RANK 0 by
        # commands.prepare_simulation_data; here we just do the math.
        # r_elong (nt/min) bypasses this and is consumed directly by
        # Filament.extend_all_processively each step.
        # ------------------------------------------------------------------
        self.kon     = self.time_grid.rate_to_prob(self.r_on)
        self.koff1   = self.time_grid.rate_to_prob(self.r_off1)
        self.kdloop  = self.time_grid.rate_to_prob(self.r_dloop)
        self.koff2   = self.time_grid.rate_to_prob(self.r_off2)
        self.kdext   = self.time_grid.rate_to_prob(self.r_dext)
        # Extended-state exit as ONE event split by f_commit: p_exit is the
        # per-step exit prob; _sample_events routes f_commit to krecomb (commit),
        # the rest to koff3 (SDSA reversal).
        p_exit       = self.time_grid.rate_to_prob(self.r_ext_exit)
        self.krecomb = self.f_commit * p_exit
        self.koff3   = (1.0 - self.f_commit) * p_exit
        self.kjump   = self.time_grid.rate_to_prob(self.r_jump)

        # ------------------------------------------------------------------
        # Donor indexing
        # ------------------------------------------------------------------
        for donor_idx, donor in enumerate(self.donors):
            self.donors_names.append(donor.name)
            self.donor_to_idx[donor.name] = donor_idx
            self.idx_to_donor[donor_idx] = donor.name

        # Seed the resection front so only the 3'-side resec_initial nt are
        # exposed at t_onset.
        self.filament.resection_front = max(0, self.filament.size - self.resec_initial)

        # ------------------------------------------------------------------
        # Genome: define cis / trans bins relative to the DSB bin
        # ------------------------------------------------------------------
        self.genome.set_cis_trans_bins(
            dsb_bin_idx=self.filament.dsb_bin_id,
            cis_window_size=self.cis_window,
        )
        # Gate move()'s cache writes to cis bins so the shared dict stays
        # bounded (uniform bin sampling would otherwise fill it with the
        # whole genome — ~32 MB per entry).
        self.filament.set_cis_bins(self.genome.cis_bins_idx)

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
        """
        Gamma(shape, scale) for DSB resection, in step units.

        presyn_time_avg / presyn_time_sd are in minutes; the TimeGrid does
        the conversion so the distribution is automatically rescaled when
        dt changes. Shape and scale are floats (an integer cast biases
        the SD upward).
        """
        shape, scale = self.time_grid.gamma_shape_scale_from_min(
            mean_minutes=self.presyn_time_avg,
            sd_minutes=self.presyn_time_sd,
        )
        self.gamma_k = float(shape)
        self.gamma_theta = float(scale)


    def _init_jump_probabilities(self) -> None:
        """
        Per-step cis<->trans transition probabilities for the telegraph.

        Two-state Markov chain with strict alternation:
            ktrans_t[t] = kjump * p_trans(t)   P(cis  -> trans | cis)
            kcis_t[t]   = kjump * p_cis(t)     P(trans -> cis | trans)

        Stationary occupancy is pi_cis(t) = p_cis(t), so the cis/trans time
        fractions match p_cis(t) on average. p_cis(t) is read straight from
        the measured cis/trans fraction (Hi-C at 0 h, sshic at 2/4 h; 6/8 h
        held at the 4 h value for now) by linear interpolation between the
        anchors -- no fitted shape, no free parameter. np.interp holds the
        boundary values outside the anchor range, so p_cis plateaus after the
        last anchor. kjump (= r_jump) is the switch-speed scale, pinned to the
        Liu et al. 2023 dwell times (1/5 + 1/19 ~ 0.25 /min).
        """
        anchor_min = (0.0, 120.0, 240.0, 360.0, 480.0)   # 0/2/4/6/8 h
        anchor_steps = np.array(
            [self.time_grid.minutes_to_steps(m) for m in anchor_min],
            dtype=float,
        )
        anchor_pcis = np.array(
            [self.pcis_0h, self.pcis_2h, self.pcis_4h, self.pcis_6h, self.pcis_8h],
            dtype=float,
        )

        t = np.arange(self.n_timepoints, dtype=float)
        p_cis = np.interp(t, anchor_steps, anchor_pcis)
        np.clip(p_cis, 0.0, 1.0, out=p_cis)
        p_trans = 1.0 - p_cis

        self.kcis_t   = self.kjump * p_cis
        self.ktrans_t = self.kjump * p_trans
        np.clip(self.kcis_t,   0.0, 1.0, out=self.kcis_t)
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
        Draw all stochastic events for the current timestep.

        Event codes:
            0 : kon      k-mer association
            1 : koff1    fragment dissociation
            2 : kdloop   nascent D-loop formation
            3 : koff2    nascent D-loop reversal (flat)
            4 : kdext    extension nascent -> extended (size + heteroduplex gated)
            5 : koff3    extended D-loop reversal (flat)
            6 : krecomb  commitment / recombination (terminal)

        Bound fragments split into two sub-populations (dloop_ready ⊆ bound):
          - non-dloop-ready (size < dloop_min_size, only koff1 applies)
                            -> Binomial(n_bound - n_dloop_ready, koff1)
          - dloop-ready     (size >= dloop_min_size, eligible for kdloop)
                            -> exclusive competition koff1 vs kdloop

        Elongation (r_elong) is processive/deterministic and applied in
        Filament.extend_all_processively before this method; dloop-ready
        fragments keep extending in _extending until kdloop fires.
        """

        # --- filament population sizes ---
        # Two D-loop pools, each an exclusive binomial competition: NASCENT
        # (koff2 vs kdext) and EXTENDED (koff3 vs krecomb).
        (n_free, n_bound, n_ext, n_dloop_ready,
         n_dloop_nascent, n_dloop_extended) = self.filament.get_population_sizes()

        # --- kon on free k-mer sites ---
        n_kon = (
            np.random.binomial(n_free, self.kon)
            if (self.kon > 0.0 and n_free > 0)
            else 0
        )

        # --- koff1 on the non-dloop-ready bound pool ---
        n_below = n_bound - n_dloop_ready
        n_koff1_below = (
            np.random.binomial(n_below, self.koff1)
            if (self.koff1 > 0.0 and n_below > 0)
            else 0
        )

        # --- koff1 vs kdloop on the dloop-ready pool (exclusive) ---
        n_koff1_ready, n_kdloop = self._sample_competing_events(
            n   = n_dloop_ready,
            p_a = self.koff1,
            p_b = self.kdloop,
        )

        n_koff1 = n_koff1_below + n_koff1_ready

        # --- koff2 vs kdext on NASCENT D-loops (exclusive) ---
        n_koff2, n_kdext = self._sample_competing_events(
            n   = n_dloop_nascent,
            p_a = self.koff2,
            p_b = self.kdext,
        )

        # --- koff3 vs krecomb on EXTENDED D-loops (exclusive) ---
        n_koff3, n_krecomb = self._sample_competing_events(
            n   = n_dloop_extended,
            p_a = self.koff3,
            p_b = self.krecomb,
        )

        # --- pack and shuffle into the event buffer ---
        n_events = (n_kon + n_koff1 + n_kdloop + n_koff2 + n_kdext
                    + n_koff3 + n_krecomb)
        events = self._events_buf[:n_events]
        if n_events == 0:
            return events

        i = 0
        if n_kon:
            events[i:i + n_kon] = 0
            i += n_kon
        if n_koff1:
            events[i:i + n_koff1] = 1
            i += n_koff1
        if n_kdloop:
            events[i:i + n_kdloop] = 2
            i += n_kdloop
        if n_koff2:
            events[i:i + n_koff2] = 3
            i += n_koff2
        if n_kdext:
            events[i:i + n_kdext] = 4
            i += n_kdext
        if n_koff3:
            events[i:i + n_koff3] = 5
            i += n_koff3
        if n_krecomb:
            events[i:i + n_krecomb] = 6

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

        # Presynaptic onset (gamma): nothing happens until the filament is competent.
        self._compute_gamma_properties()
        gamma_r = np.random.gamma(shape=self.gamma_k, scale=self.gamma_theta)
        t_start = min(int(gamma_r), self.n_timepoints)
        t_end = self.n_timepoints
        self._init_jump_probabilities()

        self.tracker.mobility[:t_start] = self.filament.current_bin_id
        self.filament.update_open_sites_full()

        n_steps          = t_end - t_start
        r_move_array     = np.random.rand(n_steps)
        cis_bins_idx_set = set(self.genome.cis_bins_idx)
        n_bins           = len(self.bins_names)
        bins_parsed: list[tuple[int, int]] = [
            (int(b[:b.index(":")]), int(b[b.index(":") + 1:]))
            for b in self.bins_names
        ]

        blacklist_set    = set(self.genome.blacklist_bins_idx)
        valid_cis_bins   = np.array(
            list(cis_bins_idx_set - blacklist_set),
            dtype=np.uint32,
        )
        valid_trans_bins = np.array(
            list(set(self.genome.trans_bins_idx) - blacklist_set),
            dtype=np.uint32,
        )

        cis_choices   = np.random.choice(valid_cis_bins,   size=n_steps)
        trans_choices = np.random.choice(valid_trans_bins, size=n_steps)

        # Initial viewpoint = DSB bin (cis).
        self.filament.move(self.filament.dsb_bin_id, force=True)

        # Hot-loop local bindings: each `self.attr` lookup costs one dict probe.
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
        mismatch_gap     = self.mm_gap_rad51
        capture_every    = self.capture_every
        sample_events    = self._sample_events
        extend_all       = filament.extend_all_processively
        r_elong          = self.r_elong
        dt_minutes       = self.time_grid.dt_minutes
        advance_resection = filament.advance_resection
        r_resec_per_step  = self.r_resec * dt_minutes
        do_resec          = r_resec_per_step > 0.0

        for idx, t in enumerate(range(t_start, t_end)):
            if do_resec:
                advance_resection(r_resec_per_step)

            # Telegraph runs from filament competence (t_start); the early
            # cis bias is carried by the high p_cis(t) anchors (Hi-C ~0.9 at
            # 0 h), not a hard gate.
            r_move = r_move_array[idx]
            if filament.current_bin_id in cis_set:
                if r_move < ktrans_t[t]:
                    filament.move(int(trans_choices[idx]))
                    if do_reset:
                        filament.reset(t=t, tracker=tracker, level=reset_level)
            else:
                if r_move < kcis_t[t]:
                    filament.move(int(cis_choices[idx]))
                    if do_reset:
                        filament.reset(t=t, tracker=tracker, level=reset_level)

            tracker_mobility[t] = filament.current_bin_id

            # --- Processive Rad51 extension ---
            # Deterministic continuous elongation of every extensible fragment
            # by r_ext * dt nucleotides (with fractional accumulator). Must
            # run BEFORE _sample_events so that "unbind" acts on the freshly
            # extended fragments and fragments that just hit a Rad54
            # roadblock are correctly listed as dloop-ready for the
            # dloop_form competition.
            extend_all(
                genome       = genome,
                tracker      = tracker,
                t            = t,
                mismatch_gap = mismatch_gap,
                r_elong      = r_elong,
                dt_minutes   = dt_minutes,
            )

            # --- sample events ---
            events = sample_events()

            # --- apply events ---
            recombination = False
            for ev in events:
                if ev == 0:  # kon -- k-mer association
                    filament.kmer_sampling(
                        t=t,
                        n_bins=n_bins,
                        bins_parsed=bins_parsed,
                        donors=donors,
                        tracker=tracker,
                    )

                elif ev == 1:  # koff1 -- fragment dissociation
                    filament.fragment_disruption(
                        t=t,
                        tracker=tracker,
                    )

                elif ev == 2:  # kdloop -- D-loop formation on a large fragment
                    filament.dloop_formation(
                        t=t,
                        tracker=tracker,
                        genome=genome,
                        mismatch_gap=mismatch_gap,
                    )

                elif ev == 3:  # koff2 -- D-loop disruption
                    filament.dloop_disruption(
                        t=t,
                        tracker=tracker,
                    )

                elif ev == 4:  # kdext -- extension: nascent D-loop -> extended
                    filament.dext(t=t, tracker=tracker)

                elif ev == 5:  # koff3 -- extended D-loop reversal (SDSA recycling)
                    filament.extended_disruption(t=t, tracker=tracker)

                else:  # ev == 6 -- krecomb: commitment (terminal), cell recombines
                    recombination = filament.recombine(t=t, tracker=tracker)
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