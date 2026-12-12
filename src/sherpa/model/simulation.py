"""Simulation class for the simulation of the homology search process
"""

import os
import random
import warnings
from datetime import datetime
from os.path import join
from typing import List

import numpy as np
import yaml

import sherpa.design as design
import sherpa.model.filament as fl
import sherpa.model.genome as gn
import sherpa.model.kinetics as kn
import sherpa.model.tracker as tr
import sherpa.plots.cell as cell_plots
import sherpa.plots.simulation.contacts as contact_plots


def _as_bool(value, name: str) -> bool:
    """A YAML boolean, or its round trip through a parameters TSV ('True', 1, ...)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0"):
        return value.strip().lower() in ("true", "1")
    raise ValueError(f"{name} must be true or false, got {value!r}")


def _as_choice(value, name: str) -> str:
    """A categorical YAML value (design.CATEGORICAL_LEVELS), lower-cased."""
    v = str(value).strip().lower()
    if v not in design.CATEGORICAL_LEVELS[name]:
        raise ValueError(f"{name} must be one of {list(design.CATEGORICAL_LEVELS[name])}, got {value!r}")
    return v


class Simu:
    """Simulation of the homology search process."""

    __slots__ = (
        # ------------------------------------------------------------------
        # Identity / execution context
        # ------------------------------------------------------------------
        "uid",
        "worker",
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
        #   k_X       rate of an event (1/min), dt-independent: a YAML parameter
        #   koff1(n), koff2(L, m)  rates derived from them per fragment / D-loop
        #   p_X       per-step Bernoulli probability 1 - exp(-k dt), built in
        #             _build (here) or Rates.set_dloop_fates (p_off, p_any)
        #   See README, "Naming of parameters".
        #   (Rad51 elongation has no rate: a fragment jumps to its wall the step
        #   after it forms, Filament.extend_to_walls)
        # ------------------------------------------------------------------
        "k_on",        # 1/min   k-mer association              -> p_on
        "k_off1",      # 1/min   fragment dissociation          -> koff1 per fragment
        "k_dloop",     # 1/min   nascent D-loop formation       -> kdloop per fragment
                       #         (both turned into each fragment's p_off and
                       #         p_any by Filament.bind_dataset_params)
                       #         (folds Rad54 engagement and the silent
                       #         competition with Rdh54 into one rate)
                       # koff2 has no rate of its own: it is set from k_dext,
                       # l_mid and l_half per joint (Rates.set_dloop_fates)
        "k_dext",      # 1/min   D-loop extension, flat; the extended joint leaves the filament
        "k_clip",      # 1/min   3' flap clipping of an internal D-loop, before kdext
                       #         (tail_3p >= l_flap; per D-loop, in Rates.set_dloop_fates)
        "k_stop",      # 1/min   search stop after the first extension -> p_stop (0 = never)
        "p_on",
        "p_stop",

        # cis/trans telegraph. Two states, two rates:
        #   k_jump1(t) -> P(leave | in the cis window). Destination: ANY bin of
        #                 the genome. NOT constant: the confinement opens as the
        #                 Rad51 filament grows (see tau_open), so this one is a
        #                 per-step array built in _run, not a scalar.
        #   k_jump2    -> p_jump2 = P(return | outside). Destination: any bin of
        #                 the cis window (filament compaction). Constant.
        "k_jump1_max",
        "k_jump2",
        "p_jump2",
        # min: opening time constant of the cis confinement, = L_open / v_resec.
        "tau_open",

        "mm_gap_rad51",
        # Filament onset = t_cut. Nothing happens before it (no filament, no
        # contacts). t_cut ~ Exp(tau_cut) is the only stochastic step; from
        # there a deterministic resection front exposes the tract from its 3'
        # end at v_resec, so the whole filament is ssDNA at t_cut + size/v_resec.
        "tau_cut",
        "v_resec",
        # What a jump does to what the filament holds (Filament.shed):
        #   frags_on_move   drop: the fragments (synapses) dissociate; keep: they
        #                   stay paired on their donor
        #   dloops_on_move  drop: the D-loops dissociate (booked as koff2); keep:
        #                   they stay on their donor while the filament moves on;
        #                   anchor: a D-loop holds the filament, no jump while one
        #                   exists
        "frags_on_move",
        "dloops_on_move",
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
        worker: int,
        cell_id: int,
        dataset: dict,
        genome: gn.Genome,
        filament: fl.Filament,
        donors: list[gn.Donor],
        directories: dict[str, str],
        make_plot: bool = False,
        verbose: bool = False,
    ) -> None:
        # ------------------------------------------------------------------
        # Identity / execution context
        # ------------------------------------------------------------------
        self.uid: str = str(uid)
        self.worker: int = int(worker)
        self.verbose: bool = bool(verbose)
        self.cell_id: int = int(cell_id)
        self.seed: int | None = None

        # ------------------------------------------------------------------
        # Core objects
        # ------------------------------------------------------------------
        self.genome: gn.Genome = genome
        self.filament: fl.Filament = filament.spawn_replicate()
        self.tracker: tr.Tracker = tr.Tracker.default()
        self.donors: list[gn.Donor] = donors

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

        # --- Rates (1/min) ----------------------------------------------------
        self.k_on: float            = float(params["k_on"])
        self.k_off1: float          = float(params["k_off1"])
        self.k_dloop: float         = float(params["k_dloop"])
        self.k_dext: float          = float(params["k_dext"])
        self.k_clip: float          = float(params["k_clip"])
        self.k_stop: float          = float(params["k_stop"])
        self.k_jump1_max: float     = float(params["k_jump1_max"])
        self.k_jump2: float         = float(params["k_jump2"])
        self.tau_open: float        = float(params["tau_open"])

        # --- Speed (nt/min) ---------------------------------------------------
        self.v_resec: float         = float(params["v_resec"])

        # --- Per-step probabilities p_X = 1 - exp(-k_X dt) (filled in _build) -
        self.p_on: float            = 0.0
        self.p_stop: float          = 0.0
        self.p_jump2: float         = 0.0

        self.mm_gap_rad51: int            = int(params["mm_gap_rad51"])
        self.tau_cut: float         = float(params["tau_cut"])
        # What a jump of the filament does to what it holds (README, "Moves of
        # the filament").
        self.frags_on_move: str     = _as_choice(params["frags_on_move"], "frags_on_move")
        self.dloops_on_move: str    = _as_choice(params["dloops_on_move"], "dloops_on_move")
        if self.dloops_on_move == "drop" and self.frags_on_move == "keep":
            raise ValueError(
                "dloops_on_move: drop with frags_on_move: keep would let the "
                "fragments survive a jump that the D-loops, more stable, do not. "
                "Keep the D-loops too, or drop the fragments."
            )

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
        # Calibration warnings are emitted once, before the first cell, by
        # run.prepare.prepare_simulation_data; here we just do the math.
        # ------------------------------------------------------------------
        self.p_on    = self.time_grid.rate_to_prob(self.k_on)
        self.p_stop  = self.time_grid.rate_to_prob(self.k_stop)
        # No p_jump1 scalar: k_jump1 is time-dependent (tau_open) and its
        # clock starts at the cell's own cut time, so its per-step probability
        # is a per-cell array built in _run.
        self.p_jump2 = self.time_grid.rate_to_prob(self.k_jump2)
        # koff1 vs kdloop are per fragment and koff2 vs kdext per D-loop:
        # Filament.bind_dataset_params builds both tables.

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

            t_cut   ~ Exp(tau_cut)     the only stochastic step
            t_start = first step at or after the cut

        The filament does not wait for the whole tract to be resected: the 3'
        end is ssDNA from the cut on, and the resection front exposes the rest.
        Waiting for the full tract delayed a 2 kb filament by 31 min against
        8 min for a 500 bp one, a penalty on long homology the cell does not pay.
        """
        tau_steps = self.time_grid.minutes_to_steps(self.tau_cut)
        t_cut     = float(np.random.exponential(scale=tau_steps))
        t_start   = min(int(np.ceil(t_cut)), self.n_timepoints)
        return t_cut, t_start

    def _resection_front_at(self, steps_since_cut: float) -> int:
        """Exo1 exposes v_resec nt/min from the 3' end (index size-1, the DSB)
        toward the 5' end (index 0): front = size - floor(v_resec * (t - t_cut)),
        floored at 0 once the whole tract is ssDNA. The run loop inlines this
        same expression; this is the readable copy, used once at onset."""
        exposed = int(self.v_resec * self.time_grid.dt_minutes * steps_since_cut)
        return max(self.filament.size - exposed, 0)


    def _seeding(self, parameters: dict):
        if "force_seed" in parameters:
            self.seed = parameters["force_seed"]
        else:
            seed0 = int(parameters["seed_zero"])
            uid_int = design.uid_to_seed_int(self.uid)
            # Hash the positional key (seed0, uid, cell_id) with SeedSequence:
            # statistically independent streams even for adjacent (uid, cell_id).
            # MT19937 backs np.random / random, so the scalar hot-path draws are
            # unchanged.
            ss = np.random.SeedSequence([seed0, uid_int, int(self.cell_id)])
            self.seed = int(ss.generate_state(1, dtype=np.uint32)[0])

        np.random.seed(self.seed)
        random.seed(self.seed)

    def _sample_events(
        self,
    ) -> tuple[list[int], list[int], list[int], list[int], list[int], int]:
        """Draw all stochastic events for the current step and resolve which
        entities they hit, on the start-of-step pools.

          kon             Binomial(n_free, p_on) on free k-mer sites
          koff1 / kdloop  draw_frag_fates, each fragment against its own law
          koff2 / kclip / kdext   draw_dloop_fates, each D-loop against its own law

        Each entity gets at most one fate per step. Elongation is instantaneous
        and applied in extend_to_walls before this method.

        Returns (koff1_uids, kdloop_uids, koff2_uids, kclip_uids, kdext_uids, n_kon).
        """
        filament = self.filament
        n_free = filament.n_kon_trials()
        n_kon = (
            int(np.random.binomial(n_free, self.p_on))
            if (self.p_on > 0.0 and n_free > 0)
            else 0
        )
        koff1_uids, kdloop_uids = filament.draw_frag_fates()
        koff2_uids, kclip_uids, kdext_uids = filament.draw_dloop_fates()
        return koff1_uids, kdloop_uids, koff2_uids, kclip_uids, kdext_uids, n_kon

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
                    f"SEED={self.seed} | WORKER={self.worker} | "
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
                        f"SEED={self.seed} | WORKER={self.worker} | "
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
                f"[SIM] :: [START] : {self.uid:>12} | SEED: {self.seed:>12} | WORKER: {self.worker:>3} | CELL {self.cell_id:>5} | {dt_string}", flush=True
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
        # search". Hence a Hill on L_npf = v_resec * (t - t_cut), linear in t so
        # never materialised: tau_open IS L_open / v_resec.

        # The hardcoded n_hill exponent 2 is a shape assumption;
        # 1 peaks at t=0 and never confines.

        n_hill   = 2
        x        = np.arange(t_start, t_end, dtype=np.float64) - t_cut
        tau_o    = self.time_grid.minutes_to_steps(self.tau_open)
        gate     = (x ** n_hill) / (tau_o ** n_hill + x * x)
        p_jump1_t = -np.expm1(-(self.k_jump1_max * gate) * self.time_grid.dt_minutes)

        # Initial viewpoint = DSB bin (confined).
        dsb_bin_id = self.filament.dsb_bin_id
        self.filament.move(dsb_bin_id, force=True)

        # Hot-loop local bindings: each `self.attr` lookup costs one dict probe.
        filament         = self.filament
        tracker          = self.tracker
        tracker_mobility = tracker.mobility
        genome           = self.genome
        p_jump2          = self.p_jump2
        shed_frags       = self.frags_on_move == "drop"
        anchor           = self.dloops_on_move == "anchor"
        shed_dloops      = self.dloops_on_move == "drop"
        do_shed          = shed_frags or shed_dloops
        mismatch_gap     = self.mm_gap_rad51
        capture_every    = self.capture_every
        sample_events    = self._sample_events
        extend_all       = filament.extend_to_walls
        # The site map, not the Filament wrappers: two calls fewer per step.
        # update_open_sites_full rebuilds it in place, so the binding holds.
        sites            = filament.sites
        advance_resec    = sites.advance_resection
        resec_per_step   = self.v_resec * self.time_grid.dt_minutes   # nt exposed per step
        fil_size         = filament.size

        # The search stops a Geometric(p_stop) number of steps after the FIRST
        # extension: Srs2, recruited by PCNA, strips Rad51 upstream of the
        # extended joint (Mendiboure 2026). Nothing is left 3' of it (terminal
        # joint, or internal one already clipped), so that ends the search. Until
        # then the filament keeps its fragments and D-loops where it is, and
        # further extensions are recorded; they do not redraw the delay (it is
        # memoryless, a redraw would not change its law).
        # k_stop = 0: no post-extension inactivation (one of the srs2 defects).
        p_stop           = self.p_stop
        t_stop           = t_end

        for idx, t in enumerate(range(t_start, t_end)):
            # --- Resection front: open the sites exposed since last step ---
            # First, so this step's kon and extensions see the new ssDNA.
            # Same expression as _resection_front_at, inlined: no per-cell array.
            if sites.front > 0:
                advance_resec(fil_size - int(resec_per_step * (t - t_cut)))

            # Telegraph, running from filament onset (t_start). Leaving the DSB
            # bin is gated by p_jump1_t (the NPF has to grow first); returning is
            # not. The confined time fraction is therefore
            # k_jump2/(k_jump1(t)+k_jump2), a time-dependent OUTPUT. It is NOT
            # the intra contact fraction: an unconfined filament still lands on
            # the broken chromosome now and then, and those contacts are intra.
            # An anchored filament does not jump: its D-loops hold it in place
            # until the last one is gone (the draw is still consumed, so the
            # random stream does not depend on how long it stayed anchored).
            r_move = r_move_array[idx]
            if anchor and filament.dloops:
                pass
            elif filament.current_bin_id == dsb_bin_id:
                if r_move < p_jump1_t[idx]:
                    filament.move(int(any_choices[idx]))
                    if do_shed:
                        filament.shed(t=t, tracker=tracker, frags=shed_frags, dloops=shed_dloops)
            else:
                if r_move < p_jump2:
                    filament.move(dsb_bin_id)
                    if do_shed:
                        filament.shed(t=t, tracker=tracker, frags=shed_frags, dloops=shed_dloops)

            tracker_mobility[t] = filament.current_bin_id

            # --- Rad51 elongation ---
            # Every fragment formed last step jumps to its wall, and every one
            # whose blocking neighbour left resumes. Must run BEFORE
            # _sample_events: it refreshes each grown fragment's p_off / p_any,
            # so koff1 and kdloop see this step's lengths.
            extend_all(
                genome       = genome,
                tracker      = tracker,
                t            = t,
                mismatch_gap = mismatch_gap,
            )

            # --- sample events ---
            (koff1_uids, kdloop_uids, koff2_uids,
             kclip_uids, kdext_uids, n_kon) = sample_events()

            # --- apply events in a FIXED order ---
            # No shuffle: one uniform per entity settles its fate, so the
            # koff1/kdloop and koff2/kdext lists are disjoint by construction.

            # kon first: new microhomologies nucleate on the start-of-step open
            # sites the n_kon count was drawn from.
            for _ in range(n_kon):  # kon -- k-mer association
                filament.kmer_sampling(
                    t=t,
                    bins_parsed=bins_parsed,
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

            for uid in kclip_uids:  # kclip -- 3' flap clipped, the joint can now extend
                filament.dloop_clip(uid, t=t, tracker=tracker)

            for uid in kdext_uids:  # kdext -- extension, the joint leaves the filament
                first = filament.dext(uid, t=t, tracker=tracker) and tracker.counter["n_kdext"] == 1
                if first and p_stop > 0.0:
                    t_stop = t + int(np.random.geometric(p_stop))

            if t % capture_every == 0:
                time_record = t // capture_every
                filament.update_records(t=time_record, tracker=tracker)

            if t >= t_stop:
                tracker.t_stop = t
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
                "n_bp_ontarget",
                "n_bp_offtarget",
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

                cell_plots.plot_trajectories(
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
                cell_plots.plot_occupancy(
                    occupancy_npz   = occu_npz_path,
                    outdir          =   self.plots_dir,
                    n_hours         =   self.n_hours,
                    plot_format     =   self.plot_format
                )

            if "bins_contacts_cell" in self.plot_types:
                contact_plots.plot_bins_heatmap(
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
                f"[SIM] :: [END  ] : {self.uid:>12} | SEED: {self.seed:>12} | WORKER: {self.worker:>3} | CELL {self.cell_id:>5} | {dt_string}", flush=True
            )
