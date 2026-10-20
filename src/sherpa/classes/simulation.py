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



def _as_bool(value, name: str) -> bool:
    """A YAML boolean, or its round trip through a parameters TSV ('True', 1, ...)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0"):
        return value.strip().lower() in ("true", "1")
    raise ValueError(f"{name} must be true or false, got {value!r}")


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
        "r_dext",      # 1/min   extension = recombination (terminal) -> kdext  (size + heteroduplex-rejection gated)
        "r_elong",     # nt/min  Rad51 processive elongation velocity
        "kon",
        "koff1",
        "kdloop",
        "koff2",
        "kdext",
        "p_koff1_ready",
        "p_kdloop_ready",
        "p_koff2_nascent",
        "p_kdext_nascent",

        # cis/trans telegraph. Two states, two rates:
        #   r_jump1(t) -> P(leave | in the cis window). Destination: ANY bin of
        #                 the genome. NOT constant: the confinement opens as the
        #                 Rad51 filament grows (see tau_open), so this one is a
        #                 per-step array built in _run, not a scalar.
        #   r_jump2    -> kjump2 = P(return | outside). Destination: any bin of
        #                 the cis window (filament compaction). Constant.
        "r_jump1_max",
        "r_jump2",
        "kjump2",
        # min: opening time constant of the cis confinement, = L_open / r_resec.
        "tau_open",

        "mm_gap_rad51",
        # Filament onset = t_cut. Nothing happens before it (no filament, no
        # contacts). t_cut ~ Exp(t_cut_tau) is the only stochastic step; from
        # there a deterministic resection front exposes the tract from its 3'
        # end at r_resec, so the whole filament is ssDNA at t_cut + size/r_resec.
        "t_cut_tau",
        "r_resec",
        # What a relocation costs the filament (Filament.shed / anchor_bin):
        #   shed_frags    fragments (synaptic complexes) dissociate on every move
        #   anchor_dloops a D-loop holds the filament at its donor bin: no jump
        #                 while one exists, and forming one pulls the filament
        #                 there. False: D-loops dissociate on a jump instead.
        "shed_frags",
        "anchor_dloops",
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
        self.r_jump1_max: float     = float(params["r_jump1_max"])
        self.r_jump2: float         = float(params["r_jump2"])
        self.tau_open: float        = float(params["tau_open"])
        self.r_elong: float         = float(params["r_elong"])
        self.r_resec: float         = float(params["r_resec"])

        # --- Per-step probabilities (filled in _build) ----------------------
        # No elong counterpart: elongation is processive (r_elong * dt nt/step).
        self.kon: float             = 0.0
        self.koff1: float           = 0.0
        self.kdloop: float          = 0.0
        self.koff2: float           = 0.0
        self.kdext: float           = 0.0
        self.kjump2: float          = 0.0
        self.p_koff1_ready: float   = 0.0
        self.p_kdloop_ready: float  = 0.0
        self.p_koff2_nascent: float = 0.0
        self.p_kdext_nascent: float = 0.0

        self.mm_gap_rad51: int            = int(params["mm_gap_rad51"])
        self.t_cut_tau: float       = float(params["t_cut_tau"])
        if "reset_sc_level" in params:
            raise ValueError(
                "reset_sc_level is gone: set shed_frags (true/false, fragments "
                "dissociate on a move) and anchor_dloops (true = a D-loop holds "
                "the filament at its donor bin, false = D-loops dissociate on a "
                "jump). The old level 1 is shed_frags: true + anchor_dloops: true."
            )
        self.shed_frags: bool       = _as_bool(params["shed_frags"], "shed_frags")
        self.anchor_dloops: bool    = _as_bool(params["anchor_dloops"], "anchor_dloops")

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
        # No kjump1 counterpart: r_jump1 is time-dependent (tau_open) and its
        # clock starts at the cell's own cut time, so its per-step probability
        # is a per-cell array built in _run.
        self.kjump2  = self.time_grid.rate_to_prob(self.r_jump2)
        self.p_koff1_ready, self.p_kdloop_ready = (
            self.time_grid.competing_rates_to_probs(self.r_off1, self.r_dloop)
        )
        self.p_koff2_nascent, self.p_kdext_nascent = (
            self.time_grid.competing_rates_to_probs(self.r_off2, self.r_dext)
        )

        # ------------------------------------------------------------------
        # Donor indexing
        # ------------------------------------------------------------------
        for donor_idx, donor in enumerate(self.donors):
            self.donors_names.append(donor.name)
            self.donor_to_idx[donor.name] = donor_idx
            self.idx_to_donor[donor_idx] = donor.name

        # ------------------------------------------------------------------
        # Genome: define intra / inter bins relative to the DSB bin
        # ------------------------------------------------------------------
        self.genome.set_intra_inter_bins(dsb_bin_idx=self.filament.dsb_bin_id)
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
            intra_bins_id=self.genome.intra_bins_idx,
            dsb_bin_id=self.filament.dsb_bin_id,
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
            "intra_bins_id": self.genome.intra_bins_idx,
        }

        for donor in self.donors:
            bins_data[f"donor_{donor.name}_bins"] = donor.bins_str

        if not os.path.exists(bins_file):
            with open(bins_file, "w", encoding="utf-8") as file:
                yaml.dump(bins_data, file, default_flow_style=False)

    def _draw_onset(self) -> tuple[float, int]:
        """Draw this cell's HO cut time and derive its filament onset, in steps.

        Returns (t_cut, t_start). Everything is in step units; the TimeGrid does
        the conversion so both rescale automatically when dt changes.

            t_cut   ~ Exp(t_cut_tau)   the only stochastic step
            t_start = first step at or after the cut

        The filament does not wait for the whole tract to be resected: the 3'
        end is ssDNA from the cut on, and the resection front exposes the rest.
        Waiting for the full tract delayed a 2 kb filament by 31 min against
        8 min for a 500 bp one, a penalty on long homology the cell does not pay.
        """
        tau_steps = self.time_grid.minutes_to_steps(self.t_cut_tau)
        t_cut     = float(np.random.exponential(scale=tau_steps))
        t_start   = min(int(np.ceil(t_cut)), self.n_timepoints)
        return t_cut, t_start

    def _resection_front_at(self, steps_since_cut: float) -> int:
        """Exo1 exposes r_resec nt/min from the 3' end (index size-1, the DSB)
        toward the 5' end (index 0): front = size - floor(r_resec * (t - t_cut)),
        floored at 0 once the whole tract is ssDNA. The run loop inlines this
        same expression; this is the readable copy, used once at onset."""
        exposed = int(self.r_resec * self.time_grid.dt_minutes * steps_since_cut)
        return max(self.filament.size - exposed, 0)


    def _seeding(self, parameters: dict):
        if "force_seed" in parameters:
            self.seed = parameters["force_seed"]
        else:
            import sherpa.utils as _ut
            seed0 = int(parameters["seed_zero"])
            uid_int = _ut.uid_to_seed_int(self.uid)
            # Hash the positional key (seed0, uid, cell_id) with SeedSequence:
            # statistically independent streams even for adjacent (uid, cell_id).
            # MT19937 backs np.random / random, so the scalar hot-path draws are
            # unchanged.
            ss = np.random.SeedSequence([seed0, uid_int, int(self.cell_id)])
            self.seed = int(ss.generate_state(1, dtype=np.uint32)[0])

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

        p_tot = p_a + p_b
        if p_tot > 1.0 + 1e-12:
            raise ValueError(
                f"Competing probabilities must sum to <= 1 (got {p_tot})."
            )
        p_tot = min(p_tot, 1.0)

        n_events = np.random.binomial(n, p_tot)
        if n_events == 0:
            return 0, 0

        n_b = np.random.binomial(n_events, p_b / p_tot)
        return n_events - n_b, n_b

    def _sample_events(
        self,
    ) -> tuple[list[int], list[int], list[int], list[int], int]:
        """Draw all stochastic events for the current step and resolve which
        entities they hit.

        1. COUNTS -- how many of each event fires, from the start-of-step
           populations:
             kon    : Binomial(n_free, kon)      on free k-mer sites
             koff1  : Binomial(n_below, koff1) on the below-threshold pool, plus
                      the koff1 share of the koff1-vs-kdloop competition
             kdloop : koff1 vs kdloop, exclusive on the dloop-ready pool
             koff2  : koff2 vs kdext, exclusive on the nascent-D-loop pool
             kdext
        2. SELECTION (select_step_targets) -- picks that many distinct entities
           without replacement, so each undergoes at most one event per step.
           Exact per-entity competing-risks law: Binomial(N, p) + selection
           without replacement == N iid Bernoulli(p). Disjointness is structural,
           so no shuffle is needed.

        Elongation (r_elong) is deterministic and applied in
        extend_all_processively before this method.

        Returns (koff1_uids, kdloop_uids, koff2_uids, kdext_uids, n_kon).
        """

        # Start-of-step population snapshot.
        (n_free, n_bound, n_ext, n_dloop_ready,
         n_dloop_nascent) = self.filament.get_population_sizes()

        # --- kon on free k-mer sites ---
        n_kon = (
            int(np.random.binomial(n_free, self.kon))
            if (self.kon > 0.0 and n_free > 0)
            else 0
        )

        # --- koff1 on the non-dloop-ready bound pool ---
        n_below = n_bound - n_dloop_ready
        n_koff1_below = (
            int(np.random.binomial(n_below, self.koff1))
            if (self.koff1 > 0.0 and n_below > 0)
            else 0
        )

        # --- koff1 vs kdloop on the dloop-ready pool (exclusive) ---
        n_koff1_ready, n_kdloop = self._sample_competing_events(
            n   = n_dloop_ready,
            p_a = self.p_koff1_ready,
            p_b = self.p_kdloop_ready,
        )

        n_koff1 = n_koff1_below + n_koff1_ready

        # --- koff2 vs kdext on NASCENT D-loops (exclusive) ---
        n_koff2, n_kdext = self._sample_competing_events(
            n   = n_dloop_nascent,
            p_a = self.p_koff2_nascent,
            p_b = self.p_kdext_nascent,
        )

        # Resolve which entities are hit, without replacement.
        koff1_uids, kdloop_uids, koff2_uids, kdext_uids = (
            self.filament.select_step_targets(
                n_koff1  = n_koff1,
                n_kdloop = n_kdloop,
                n_koff2  = n_koff2,
                n_kdext  = n_kdext,
            )
        )
        return koff1_uids, kdloop_uids, koff2_uids, kdext_uids, n_kon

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

        # Filament onset: there is no filament before it, so no contact of any
        # kind -- cis included. HO cut (stochastic), then the resection front
        # exposes the tract from its 3' end (deterministic).
        t_cut, t_start = self._draw_onset()
        t_end = self.n_timepoints

        n_steps          = t_end - t_start
        self.filament.resection_front = self._resection_front_at(t_start - t_cut)
        self.filament.place_rdh54()

        self.tracker.mobility[:t_start] = self.filament.current_bin_id
        self.filament.update_open_sites_full()

        r_move_array     = np.random.rand(n_steps)
        n_bins           = len(self.bins_names)
        bins_parsed: list[tuple[int, int]] = [
            (int(b[:b.index(":")]), int(b[b.index(":") + 1:]))
            for b in self.bins_names
        ]

        # jump1 leaves the DSB bin for ANY bin of the genome (it may land back
        # on it: one bin out of ~12000).
        # jump2 returns to the DSB bin, from wherever it is.
        blacklist_set    = set(self.genome.blacklist_bins_idx)
        valid_any_bins   = np.array(
            list(set(range(n_bins)) - blacklist_set),
            dtype=np.uint32,
        )

        any_choices = np.random.choice(valid_any_bins, size=n_steps)

        # --- The confinement to the DSB bin, and how it opens ---------------
        # Resection runs past the modelled tract into non-homologous flank:
        # useless as a probe (no k-mer of it matches a donor, hence not
        # simulated), but its LENGTH licenses the trans search -- Dumont 2024,
        # "long-range resection drives this transition from local to genome-wide
        # search". Hence a Hill on L_npf = r_resec * (t - t_cut), linear in t so
        # never materialised: tau_open IS L_open / r_resec.

        # The hardcoded n_hill exponent 2 is a shape assumption;
        # 1 peaks at t=0 and never confines.

        n_hill   = 2
        x        = np.arange(t_start, t_end, dtype=np.float64) - t_cut
        tau_o    = self.time_grid.minutes_to_steps(self.tau_open)
        gate     = (x ** n_hill) / (tau_o ** n_hill + x * x)
        kjump1_t = -np.expm1(-(self.r_jump1_max * gate) * self.time_grid.dt_minutes)

        # Initial viewpoint = DSB bin (confined).
        dsb_bin_id = self.filament.dsb_bin_id
        self.filament.move(dsb_bin_id, force=True)

        # Hot-loop local bindings: each `self.attr` lookup costs one dict probe.
        filament         = self.filament
        tracker          = self.tracker
        tracker_mobility = tracker.mobility
        genome           = self.genome
        donors           = self.donors
        kjump2           = self.kjump2
        shed_frags       = self.shed_frags
        anchor           = self.anchor_dloops
        shed_dloops      = not anchor
        do_shed          = shed_frags or shed_dloops
        mismatch_gap     = self.mm_gap_rad51
        capture_every    = self.capture_every
        sample_events    = self._sample_events
        extend_all       = filament.extend_all_processively
        advance_resec    = filament.advance_resection
        resec_per_step   = self.r_resec * self.time_grid.dt_minutes   # nt exposed per step
        fil_size         = filament.size
        r_elong          = self.r_elong
        dt_minutes       = self.time_grid.dt_minutes

        for idx, t in enumerate(range(t_start, t_end)):
            # --- Resection front: open the sites exposed since last step ---
            # First, so this step's kon and extensions see the new ssDNA.
            # Same expression as _resection_front_at, inlined: no per-cell array.
            if filament.resection_front > 0:
                advance_resec(fil_size - int(resec_per_step * (t - t_cut)))

            # Telegraph, running from filament onset (t_start). Leaving the DSB
            # bin is gated by kjump1_t (the NPF has to grow first); returning is
            # not. The confined time fraction is therefore
            # r_jump2/(r_jump1(t)+r_jump2), a time-dependent OUTPUT. It is NOT
            # the intra contact fraction: an unconfined filament still lands on
            # the broken chromosome now and then, and those contacts are intra.
            # An anchored filament does not jump: its D-loops hold it in place
            # until the last one is gone (the draw is still consumed, so the
            # random stream does not depend on how long it stayed anchored).
            r_move = r_move_array[idx]
            if anchor and filament.dloops:
                pass
            elif filament.current_bin_id == dsb_bin_id:
                if r_move < kjump1_t[idx]:
                    filament.move(int(any_choices[idx]))
                    if do_shed:
                        filament.shed(t=t, tracker=tracker, frags=shed_frags, dloops=shed_dloops)
            else:
                if r_move < kjump2:
                    filament.move(dsb_bin_id)
                    if do_shed:
                        filament.shed(t=t, tracker=tracker, frags=shed_frags, dloops=shed_dloops)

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
            (koff1_uids, kdloop_uids, koff2_uids,
             kdext_uids, n_kon) = sample_events()

            # --- apply events in a FIXED order ---
            # No shuffle: the selections are already disjoint by construction
            # (koff1/kdloop and koff2/kdext are drawn as disjoint entity sets),
            # so there is no collision left to arbitrate by randomising order.

            # kon first: new microhomologies nucleate on the start-of-step open
            # sites the n_kon count was drawn from.
            for _ in range(n_kon):  # kon -- k-mer association
                filament.kmer_sampling(
                    t=t,
                    bins_parsed=bins_parsed,
                    donors=donors,
                    tracker=tracker,
                )

            # kdloop before koff1: its 5' sweep can consume fragments also picked
            # for koff1 this step; applying it first lets the koff1 liveness guard
            # skip them (a fragment absorbed into a D-loop cannot also dissociate).
            for uid in kdloop_uids:  # kdloop -- D-loop formation on a large fragment
                filament.dloop_formation(
                    uid,
                    t=t,
                    tracker=tracker,
                    genome=genome,
                    mismatch_gap=mismatch_gap,
                )

            for uid in koff1_uids:  # koff1 -- fragment dissociation
                filament.fragment_disruption(uid, t=t, tracker=tracker)

            for uid in koff2_uids:  # koff2 -- nascent D-loop reversal
                filament.dloop_disruption(uid, t=t, tracker=tracker)

            # Anchoring: the D-loops set changed, so the filament follows the bin
            # holding the most engaged bp (Filament.anchor_bin). A joint formed
            # from bin J with a locus in bin B pulls the filament to B; D-loops
            # left in the old bin stay (B was reached through its contact with
            # it). The move sheds fragments like any other when shed_frags.
            if anchor and (kdloop_uids or koff2_uids):
                target = filament.anchor_bin()
                if target is not None and target != filament.current_bin_id:
                    filament.move(target)
                    if shed_frags:
                        filament.shed(t=t, tracker=tracker, frags=True, dloops=False)

            recombination = False
            for uid in kdext_uids:  # kdext -- extension = recombination (terminal)
                if filament.dext(uid, t=t, tracker=tracker):
                    recombination = True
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
        npz_dloops_path = join(
            self.stats_dir, f"{self.filament.name}_dloops_cell_{self.cell_id}.npz"
        )
        self.tracker.save_traj_npz(npz_traj_path)
        self.tracker.save_stats_json(json_stat_path)
        self.tracker.save_dloops_npz(npz_dloops_path)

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
