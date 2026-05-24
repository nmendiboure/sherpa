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
        #   r_*       physical rates (1/min, or nt/min for r_ext), dt-independent
        #   kon/koff* per-step Bernoulli probabilities derived from r_* in _build
        #             (legacy literature names kept on purpose)
        #   r_ext     processive extension velocity -- no probability counterpart
        # ------------------------------------------------------------------
        "r_bind",      # 1/min   k-mer association         -> kon
        "r_unbind",    # 1/min   fragment dissociation     -> koff1
        "r_disrupt",   # 1/min   D-loop disruption         -> koff2
        "r_dloop",     # 1/min   D-loop formation          -> kdloop
        "r_jump",      # 1/min   filament relocation       -> kjump
        "r_recomb",    # 1/min   recombination commitment  -> krec
        "r_ext",       # nt/min  Rad51 processive extension velocity
        "kon",
        "koff1",
        "koff2",
        "kdloop",
        "kjump",
        "krec",

        # cis/trans telegraph: per-step jump probabilities, time-resolved
        #   ktrans_t[t] = P(cis  -> trans at step t)
        #   kcis_t[t]   = P(trans -> cis  at step t)
        "kcis_t",
        "ktrans_t",

        "mm_gap",
        # p_rad54 / p_rdh54: stoichiometric ratios vs RAD51 (YAML inputs).
        # n_rad54 / n_rdh54: derived ints filled in _build for the analysis
        # pipeline (which references them by name).
        "p_rad54",
        "p_rdh54",
        "n_rad54",
        "n_rdh54",
        "pcis_inf",
        "tau_open",          # min
        "rad54_fp",
        "presyn_time_avg",   # min, presynaptic complex onset
        "presyn_time_sd",    # min
        # Cis-locked warm-up after t_onset: telegraph stays gated until
        # t_onset + jump_delay (gamma-distributed per cell).
        "jump_time_avg",
        "jump_time_sd",
        "r_resec",           # nt/min, Exo1 5' resection (0 = disabled)
        "resec_initial",     # nt of ssDNA exposed at t_onset
        "reset_sc_level",
        # Jump destination bias on cis/trans pools. mode in {uniform,
        # marginal, viewpoint}; alpha is the exponent on the bias vector
        # (alpha=0 falls back to uniform regardless of mode).
        "jump_bias_mode",
        "jump_bias_alpha",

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

        # --- Rates (1/min, or nt/min for r_ext) -----------------------------
        self.r_bind: float          = float(params["r_bind"])
        self.r_unbind: float        = float(params["r_unbind"])
        self.r_disrupt: float       = float(params["r_disrupt"])
        self.r_dloop: float         = float(params["r_dloop"])
        self.r_jump: float          = float(params["r_jump"])
        self.r_recomb: float        = float(params["r_recomb"])
        self.r_ext: float           = float(params["r_ext"])

        # --- Per-step probabilities (filled in _build) ----------------------
        # No ext counterpart: extension is processive (r_ext * dt nt/step).
        self.kon: float             = 0.0
        self.koff1: float           = 0.0
        self.koff2: float           = 0.0
        self.kdloop: float          = 0.0
        self.kjump: float           = 0.0
        self.krec: float            = 0.0

        # Filament-opening telegraph: tau_open is in minutes.
        self.pcis_inf: float        = float(params["pcis_inf"])
        self.tau_open: float        = float(params["tau_open"])

        self.mm_gap: int            = int(params["mm_gap"])
        # RAD54/RDH54: ratios are the YAML inputs; counts are derived in _build.
        self.p_rad54: float         = float(params["p_rad54"])
        self.p_rdh54: float         = float(params["p_rdh54"])
        self.n_rad54: int           = 0
        self.n_rdh54: int           = 0
        self.rad54_fp: int          = int(params["rad54_fp"])
        self.presyn_time_avg: float = float(params["presyn_time_avg"])
        self.presyn_time_sd: float  = float(params["presyn_time_sd"])
        self.jump_time_avg: float   = float(params["jump_time_avg"])
        self.jump_time_sd: float    = float(params["jump_time_sd"])
        # Defaults preserve legacy behavior (r_resec=0 -> fully exposed).

        self.r_resec: float         = float(params.get("r_resec", 0.0))
        self.resec_initial: int     = int(params.get("resec_initial", self.filament.size))
        self.reset_sc_level: int    = int(params["reset_sc_level"])
        # Jump bias config. Defaults preserve legacy uniform behavior.
        self.jump_bias_mode: str    = str(params.get("jump_bias_mode", "uniform")).lower()
        self.jump_bias_alpha: float = float(params.get("jump_bias_alpha", 0.0))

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
        # r_ext (nt/min) bypasses this and is consumed directly by
        # Filament.extend_all_processively each step.
        # ------------------------------------------------------------------
        self.kon    = self.time_grid.rate_to_prob(self.r_bind)
        self.koff1  = self.time_grid.rate_to_prob(self.r_unbind)
        self.koff2  = self.time_grid.rate_to_prob(self.r_disrupt)
        self.kdloop = self.time_grid.rate_to_prob(self.r_dloop)
        self.kjump  = self.time_grid.rate_to_prob(self.r_jump)
        self.krec   = self.time_grid.rate_to_prob(self.r_recomb)

        # ------------------------------------------------------------------
        # Donor indexing
        # ------------------------------------------------------------------
        for donor_idx, donor in enumerate(self.donors):
            self.donors_names.append(donor.name)
            self.donor_to_idx[donor.name] = donor_idx
            self.idx_to_donor[donor_idx] = donor.name

        # Seed the resection front so only the 3'-side resec_initial nt are
        # exposed at t_onset. Must run BEFORE place_rad54_rdh54 (which ends
        # with update_open_sites_full() and picks up the lock from this field).
        self.filament.resection_front = max(0, self.filament.size - self.resec_initial)

        # place_rad54_rdh54 derives integer counts internally; mirror them
        # back on self for the analysis pipeline / parameters_space.tsv.
        self.filament.place_rad54_rdh54(
            p_rad54=self.p_rad54,
            p_rdh54=self.p_rdh54,
            rad54_footprint=self.rad54_fp,
        )
        self.n_rad54 = self.filament.n_rad54
        self.n_rdh54 = self.filament.n_rdh54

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
        fractions match p_cis(t) on average. p_cis relaxes from 1 (initial
        filament at the DSB) towards pcis_inf with timescale tau_open:
            p_cis(t) = pcis_inf + (1 - pcis_inf) * exp(-t / tau_open)
        """
        tau_steps = self.time_grid.minutes_to_steps(self.tau_open)
        if tau_steps <= 0.0:
            raise ValueError("tau_open must be strictly positive (minutes).")

        t = np.arange(self.n_timepoints, dtype=float)
        p_cis = self.pcis_inf + (1.0 - self.pcis_inf) * np.exp(-t / tau_steps)
        np.clip(p_cis, 0.0, 1.0, out=p_cis)
        p_trans = 1.0 - p_cis

        self.kcis_t   = self.kjump * p_cis
        self.ktrans_t = self.kjump * p_trans
        np.clip(self.kcis_t,   0.0, 1.0, out=self.kcis_t)
        np.clip(self.ktrans_t, 0.0, 1.0, out=self.ktrans_t)

    def _compute_jump_weights(self, bins_subset: np.ndarray) -> np.ndarray | None:
        """
        Per-bin sampling probabilities for a jump destination pool.

        Returns None to request uniform sampling (np.random.choice default).
        Modes:
          - "uniform"  : None (current default, backward-compatible)
          - "marginal" : weights proportional to (sum_j hicmap[i, j])^alpha,
                         i.e. intrinsic Hi-C centrality of each bin
          - "viewpoint": weights proportional to hicmap[dsb_bin, i]^alpha,
                         i.e. 3D proximity to the DSB

        alpha=0 falls back to uniform regardless of mode (the bias vector
        becomes 1 everywhere). Negative or non-finite weights are clamped
        to 0 so the normalisation never blows up.
        """
        mode = self.jump_bias_mode
        alpha = self.jump_bias_alpha

        if mode == "uniform" or alpha == 0.0:
            return None

        hicmap = self.filament.hicmap
        if mode == "marginal":
            base = hicmap.sum(axis=1)[bins_subset]
        elif mode == "viewpoint":
            base = hicmap[self.filament.dsb_bin_id, bins_subset]
        else:
            raise ValueError(
                f"unknown jump_bias_mode: {mode!r} "
                f"(expected 'uniform', 'marginal', or 'viewpoint')"
            )

        w = np.power(base.astype(np.float64, copy=False), alpha)
        # Guard against 0**negative or NaN from numerical edge cases.
        np.nan_to_num(w, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        s = float(w.sum())
        if s <= 0.0:
            return None  # degenerate -> fall back to uniform
        return w / s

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
            0 : kon     k-mer association
            1 : koff1   fragment dissociation
            2 : kdloop  D-loop formation   (vs koff1 on dloop-ready, exclusive)
            3 : koff2   D-loop disruption  (vs krec  on D-loops,     exclusive)
            4 : krec    recombination commitment

        Extension (r_ext) is NOT sampled here: it is handled deterministically
        by Filament.extend_all_processively, called before this method each
        step. As a result koff1 no longer competes with extension on the
        extensible pool -- it acts as a plain Bernoulli on (dead-end +
        extensible) bound fragments, while keeping the exclusive competition
        with kdloop on dloop-ready fragments.
        """

        # --- filament population sizes ---
        n_free, n_bound, n_ext, n_dloop_ready, n_dloop = self.filament.get_population_sizes()

        # --- bind on free k-mer sites ---
        n_bind = (
            np.random.binomial(n_free, self.kon)
            if (self.kon > 0.0 and n_free > 0)
            else 0
        )

        # --- unbind on bound fragments that are NOT dloop-ready ---
        n_simple = n_bound - n_dloop_ready
        n_unbind_simple = (
            np.random.binomial(n_simple, self.koff1)
            if (self.koff1 > 0.0 and n_simple > 0)
            else 0
        )

        # --- unbind vs dloop_form on dloop-ready fragments (exclusive) ---
        n_unbind_on_ready, n_dloop_form = self._sample_competing_events(
            n   = n_dloop_ready,
            p_a = self.koff1,
            p_b = self.kdloop,
        )

        n_unbind = n_unbind_simple + n_unbind_on_ready

        # --- disrupt vs recomb on D-loops (exclusive) ---
        n_disrupt, n_recomb = self._sample_competing_events(
            n   = n_dloop,
            p_a = self.koff2,
            p_b = self.krec,
        )

        # --- pack and shuffle into the event buffer ---
        n_events = n_bind + n_unbind + n_dloop_form + n_disrupt + n_recomb
        events = self._events_buf[:n_events]
        if n_events == 0:
            return events

        i = 0
        if n_bind:
            events[i:i + n_bind] = 0
            i += n_bind
        if n_unbind:
            events[i:i + n_unbind] = 1
            i += n_unbind
        if n_dloop_form:
            events[i:i + n_dloop_form] = 2
            i += n_dloop_form
        if n_disrupt:
            events[i:i + n_disrupt] = 3
            i += n_disrupt
        if n_recomb:
            events[i:i + n_recomb] = 4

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

        # Cis-locked warm-up: telegraph stays gated until t_onset + jump_delay.
        g_jump = self.time_grid.gamma_shape_scale_from_min(self.jump_time_avg, self.jump_time_sd)
        t_jump_start = t_start + max(1, int(np.random.gamma(*g_jump)))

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

        # Jump-destination biases (mode + alpha from YAML). Computed once
        # per simulation since hicmap and the bin pools are static.
        cis_p   = self._compute_jump_weights(valid_cis_bins)
        trans_p = self._compute_jump_weights(valid_trans_bins)

        cis_choices   = np.random.choice(valid_cis_bins,   size=n_steps, p=cis_p)
        trans_choices = np.random.choice(valid_trans_bins, size=n_steps, p=trans_p)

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
        mismatch_gap     = self.mm_gap
        capture_every    = self.capture_every
        sample_events    = self._sample_events
        extend_all       = filament.extend_all_processively
        r_ext            = self.r_ext
        dt_minutes       = self.time_grid.dt_minutes
        advance_resection = filament.advance_resection
        r_resec_per_step  = self.r_resec * dt_minutes
        do_resec          = r_resec_per_step > 0.0

        for idx, t in enumerate(range(t_start, t_end)):
            if do_resec:
                advance_resection(r_resec_per_step)

            # Telegraph is gated until the warm-up gamma expires.
            if t >= t_jump_start:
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
                r_ext        = r_ext,
                dt_minutes   = dt_minutes,
            )

            # --- sample events ---
            events = sample_events()

            # --- apply events ---
            recombination = False
            for ev in events:
                if ev == 0:  # kon  -- k-mer association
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

                elif ev == 2:  # kdloop -- D-loop formation
                    filament.dloop_formation(
                        genome=genome,
                        t=t,
                        tracker=tracker,
                        mismatch_gap=mismatch_gap,
                    )

                elif ev == 3:  # koff2 -- D-loop disruption
                    filament.dloop_disruption(
                        t=t,
                        tracker=tracker,
                    )

                else:  # krec -- recombination commitment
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