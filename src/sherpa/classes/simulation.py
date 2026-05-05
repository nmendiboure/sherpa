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
        "kon",
        "koff1",
        "koff2",
        "kdloop",
        "kext",
        "krec",
        "mm_gap",
        "n_hours",
        "n_rad54",
        "n_rdh54",
        "n_timepoints",
        "rad54_fp",

        # ------------------------------------------------------------------
        # Filament dynamics (semi-Markov compaction / extension cycle)
        # All time inputs are expressed in minutes; converted to timepoints
        # at simulation setup. See _sample_gamma_durations_tp.
        # ------------------------------------------------------------------
        "resec_time_avg",
        "resec_time_sd",
        "mature_time_avg",
        "mature_time_sd",
        "extend_time_avg",
        "extend_time_sd",
        "compact_time_avg",
        "compact_time_sd",

        # Internal cis/trans bin sets (built once, used hot in the run loop)
        "_cis_bins_set",
        "_valid_trans_bins",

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
        self.cis_window: int        = int(params["cis_window"])

        self.kon: float             = float(params["kon"])
        self.koff1: float           = float(params["koff1"])
        self.koff2: float           = float(params["koff2"])
        self.kdloop: float          = float(params["kdloop"])
        self.kext: float            = float(params["kext"])
        self.krec: float            = float(params["krec"])

        self.mm_gap: int            = int(params["mm_gap"])
        self.n_hours: int           = int(params["n_hours"])
        self.n_rad54: int           = int(params["n_rad54"])
        self.n_rdh54: int           = int(params["n_rdh54"])
        self.n_timepoints: int      = int(params["n_timepoints"])
        self.rad54_fp: int          = int(params["rad54_fp"])

        # ----- Filament dynamics: gamma-distributed durations (minutes) -----
        # Resection: time before Rad51 can load and start its activity
        # Maturation: time for the focus to elongate into a full filament;
        #             during this window kon/kdloop fire from the DSB viewpoint
        #             but no trans relocation is allowed.
        # Extend / Compact: alternating dwell durations of the rod state
        #                   (anchored to a single trans bin) and the compact
        #                   state (back to the DSB cis vicinity).
        # Defaults are anchored on Liu et al. NSMB 2023 in vivo measurements.
        self.resec_time_avg: float   = float(params["resec_time_avg"])
        self.resec_time_sd: float    = float(params["resec_time_sd"])
        self.mature_time_avg: float  = float(params["mature_time_avg"])
        self.mature_time_sd: float   = float(params["mature_time_sd"])
        self.extend_time_avg: float  = float(params["extend_time_avg"])
        self.extend_time_sd: float   = float(params["extend_time_sd"])
        self.compact_time_avg: float = float(params["compact_time_avg"])
        self.compact_time_sd: float  = float(params["compact_time_sd"])

        # Built lazily in _build (we need genome cis/trans assignment first)
        self._cis_bins_set: set[int]            = set()
        self._valid_trans_bins: np.ndarray      = np.empty(0, dtype=np.uint32)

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
        # Precompute hot lookups for the cycling scheduler
        # ------------------------------------------------------------------
        # cis bins set: O(1) membership tests inside kmer_sampling and the
        # post-run mobility classification.
        self._cis_bins_set = set(self.genome.cis_bins_idx)

        # valid trans bins: trans bins minus genome blacklist.
        # uniform sampling over this array is the cycling target distribution.
        blacklist = set(self.genome.blacklist_bins_idx)
        self._valid_trans_bins = np.array(
            sorted(set(self.genome.trans_bins_idx) - blacklist),
            dtype=np.uint32,
        )
        if self._valid_trans_bins.size == 0:
            raise ValueError(
                "No valid trans bin available: every trans bin is blacklisted."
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

    def _minutes_to_tp(self, minutes: float) -> float:
        """Convert a duration in minutes into a duration in simulation timepoints."""
        return (minutes / 60.0) / self.n_hours * self.n_timepoints

    def _sample_gamma_durations_tp(
        self,
        avg_min: float,
        sd_min: float,
        n: int,
    ) -> np.ndarray:
        """
        Vectorized sampling of `n` dwell durations (in timepoints) from a Gamma
        distribution parameterized by a target mean and standard deviation
        expressed in minutes.

        Mean = k * theta, Var = k * theta^2.
        Returned values are clamped to >= 1 timepoint so a zero-length dwell
        cannot stall the cycling scheduler.
        """
        if n <= 0:
            return np.empty(0, dtype=np.int64)
        if avg_min <= 0.0 or sd_min <= 0.0:
            raise ValueError(
                f"Gamma parameters must be strictly positive "
                f"(avg_min={avg_min}, sd_min={sd_min})."
            )

        avg_tp = self._minutes_to_tp(avg_min)
        sd_tp  = self._minutes_to_tp(sd_min)

        shape = (avg_tp / sd_tp) ** 2
        scale = (sd_tp ** 2) / avg_tp

        samples = np.random.gamma(shape=shape, scale=scale, size=n)
        out = samples.astype(np.int64, copy=False)
        np.maximum(out, 1, out=out)
        return out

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

    def _step_events(
        self,
        t: int,
        n_bins: int,
        bins_parsed: list[tuple[int, int]],
        cis_bins_set: set[int],
        donors,
        filament,
        genome,
        tracker,
        mm_gap: int,
    ) -> bool:
        """
        Sample and apply all stochastic events for a single timepoint.

        Returns True iff a recombination event terminates the simulation here.
        """
        events = self._sample_events()

        for ev in events:
            if ev == 0:  # kon
                filament.kmer_sampling(
                    t=t,
                    n_bins=n_bins,
                    bins_parsed=bins_parsed,
                    cis_bins_set=cis_bins_set,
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
                    mismatch_gap=mm_gap,
                )

            elif ev == 3:  # kext
                filament.extension(
                    genome=genome,
                    t=t,
                    tracker=tracker,
                    mismatch_gap=mm_gap,
                )

            elif ev == 4:  # koff2
                filament.dloop_disruption(
                    t=t,
                    tracker=tracker,
                )

            else:  # recombination
                if filament.recombine(t=t, tracker=tracker):
                    return True

        return False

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

        if n_events == 0:
            return np.empty(0, dtype=np.uint8)

        events = np.empty(n_events, dtype=np.uint8)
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
        """
        Run a single-cell simulation.

        Three-phase timeline (Liu et al. NSMB 2023):
          1. Resection      : no Rad51 activity. The filament sits at the DSB
                              bin; tracker.mobility is filled in bulk.
          2. Maturation     : the focus elongates into a filament. State C
                              (compact at DSB), full DSB Hi-C viewpoint.
                              kon/kdloop/kext/etc fire normally but no trans
                              relocation is allowed.
          3. Cycling        : alternating extended (E) / compact (C) dwells
                              with gamma-distributed durations. On every
                              C -> E transition a new trans target bin is
                              picked uniformly; on every E -> C transition the
                              filament collapses back to the DSB bin.
        """
        if self.verbose:
            now = datetime.now()
            dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
            print(
                f"[SIM] :: [START] : {self.uid:>12} | SEED: {self.seed:>12} | RANK: {self.rank:>3} | CELL {self.cell_id:>5} | {dt_string}", flush=True
            )

        # ------------------------------------------------------------------
        # Phase boundaries (resection + maturation)
        # ------------------------------------------------------------------
        n_timepoints = self.n_timepoints
        dsb_bin_id   = self.filament.dsb_bin_id

        t_resec_end = int(self._sample_gamma_durations_tp(
            self.resec_time_avg, self.resec_time_sd, n=1,
        )[0])
        t_resec_end = min(t_resec_end, n_timepoints)

        t_mature_end = t_resec_end + int(self._sample_gamma_durations_tp(
            self.mature_time_avg, self.mature_time_sd, n=1,
        )[0])
        t_mature_end = min(t_mature_end, n_timepoints)

        # ------------------------------------------------------------------
        # Pre-sampled cycling dwells and trans targets
        # ------------------------------------------------------------------
        # Tight upper bound on the number of cycles: with both dwells clamped
        # to >= 1 tp, the number of complete C/E swaps is at most
        # (n_timepoints - t_mature_end). The expected count is much smaller;
        # we pre-sample 6x the expectation with a comfortable floor so we do
        # not pay any per-iteration RNG cost in the hot loop.
        cycling_window_tp = max(0, n_timepoints - t_mature_end)
        mean_cycle_tp = max(
            1,
            int(self._minutes_to_tp(self.extend_time_avg + self.compact_time_avg)),
        )
        n_pre_cycles = max(64, 6 * (cycling_window_tp // mean_cycle_tp + 1))

        extend_dwells_tp  = self._sample_gamma_durations_tp(
            self.extend_time_avg, self.extend_time_sd, n=n_pre_cycles,
        )
        compact_dwells_tp = self._sample_gamma_durations_tp(
            self.compact_time_avg, self.compact_time_sd, n=n_pre_cycles,
        )
        trans_targets = np.random.choice(
            self._valid_trans_bins, size=n_pre_cycles,
        ).astype(np.uint32, copy=False)

        # ------------------------------------------------------------------
        # Loop-invariant lookups
        # ------------------------------------------------------------------
        n_bins        = len(self.bins_names)
        bins_parsed: list[tuple[int, int]] = [
            (int(b[:b.index(":")]), int(b[b.index(":") + 1:]))
            for b in self.bins_names
        ]
        cis_bins_set  = self._cis_bins_set
        capture_every = self.capture_every
        tracker       = self.tracker
        filament      = self.filament
        genome        = self.genome
        donors        = self.donors
        mm_gap        = self.mm_gap

        # Resection: bulk-fill mobility, no events run.
        if t_resec_end > 0:
            tracker.mobility[:t_resec_end] = dsb_bin_id

        # Initial viewpoint = DSB Hi-C row. force=True ensures kmer weights
        # are recomputed even though current_bin_id is already dsb_bin_id.
        filament.move(dsb_bin_id, force=True)
        filament.update_open_sites_full()

        # ------------------------------------------------------------------
        # Phase 2 (maturation): events active, filament locked at DSB
        # ------------------------------------------------------------------
        recombination = False
        for t in range(t_resec_end, t_mature_end):
            tracker.mobility[t] = dsb_bin_id

            recombination = self._step_events(
                t=t,
                n_bins=n_bins,
                bins_parsed=bins_parsed,
                cis_bins_set=cis_bins_set,
                donors=donors,
                filament=filament,
                genome=genome,
                tracker=tracker,
                mm_gap=mm_gap,
            )

            if t % capture_every == 0:
                filament.update_records(
                    t=t // capture_every,
                    genome=genome,
                    tracker=tracker,
                )

            if recombination:
                break

        # ------------------------------------------------------------------
        # Phase 3 (cycling): extended <-> compact with gamma dwells
        # ------------------------------------------------------------------
        if not recombination and t_mature_end < n_timepoints:
            # Enter the first extended state immediately at t_mature_end.
            state_is_extended = True
            extend_idx  = 0
            compact_idx = 0
            filament.move(int(trans_targets[extend_idx]))
            dwell_end = t_mature_end + int(extend_dwells_tp[extend_idx])
            extend_idx += 1
            tracker.counter["n_extensions"] = 1

            for t in range(t_mature_end, n_timepoints):
                if t >= dwell_end:
                    if state_is_extended:
                        # E -> C : collapse back to the DSB bin
                        state_is_extended = False
                        filament.move(dsb_bin_id)
                        dwell_end = t + int(compact_dwells_tp[compact_idx])
                        compact_idx += 1
                    else:
                        # C -> E : extend toward a fresh trans bin
                        state_is_extended = True
                        filament.move(int(trans_targets[extend_idx]))
                        dwell_end = t + int(extend_dwells_tp[extend_idx])
                        extend_idx += 1
                        tracker.counter["n_extensions"] += 1

                    # Defensive: if the cell happens to cycle more than the
                    # generous pre-sampled budget, top up in batch rather than
                    # per-iteration.
                    if extend_idx >= n_pre_cycles or compact_idx >= n_pre_cycles:
                        extra = max(64, n_pre_cycles)
                        extend_dwells_tp = np.concatenate([
                            extend_dwells_tp,
                            self._sample_gamma_durations_tp(
                                self.extend_time_avg, self.extend_time_sd, n=extra,
                            ),
                        ])
                        compact_dwells_tp = np.concatenate([
                            compact_dwells_tp,
                            self._sample_gamma_durations_tp(
                                self.compact_time_avg, self.compact_time_sd, n=extra,
                            ),
                        ])
                        trans_targets = np.concatenate([
                            trans_targets,
                            np.random.choice(
                                self._valid_trans_bins, size=extra,
                            ).astype(np.uint32, copy=False),
                        ])
                        n_pre_cycles += extra

                tracker.mobility[t] = filament.current_bin_id

                recombination = self._step_events(
                    t=t,
                    n_bins=n_bins,
                    bins_parsed=bins_parsed,
                    cis_bins_set=cis_bins_set,
                    donors=donors,
                    filament=filament,
                    genome=genome,
                    tracker=tracker,
                    mm_gap=mm_gap,
                )

                if t % capture_every == 0:
                    filament.update_records(
                        t=t // capture_every,
                        genome=genome,
                        tracker=tracker,
                    )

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