"""Simulation class for the simulation of the homology search process
"""

import os
import warnings
from datetime import datetime
from os.path import join
from typing import List

import numpy as np
import yaml

import sherpa.design as design
import sherpa.model.donor as dn
import sherpa.model.engine.bridge as bridge
import sherpa.model.engine.params as pm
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
        "occupancy",       # state of each nt of the filament, at each snapshot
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
        #             _build (here), Rates or engine/dloop.py (p_off, p_any)
        #   See docs/parameters.md.
        #   (Rad51 elongation has no rate: a fragment jumps to its wall the step
        #   after it forms, engine/events.py grow_fragments)
        # ------------------------------------------------------------------
        "k_on",        # 1/min   k-mer association              -> p_on
        "k_off1",      # 1/min   fragment dissociation          -> koff1 per fragment
        "k_dloop",     # 1/min   nascent D-loop formation       -> kdloop per fragment
                       #         (both turned into each fragment's p_off and
                       #         p_any by Filament.bind_dataset_params)
                       #         (folds Rad54 engagement and the silent
                       #         competition with Rdh54 into one rate)
        "k_off2",      # 1/min   D-loop reversal at l_ref nt     -> koff2 per D-loop
                       #         (engine/dloop.py, set_fates)
        "k_dext",      # 1/min   D-loop extension, flat; the extended joint leaves the filament
        "k_clip",      # 1/min   3' flap clipping of an internal D-loop, before kdext
                       #         (tail_3p >= l_flap)
        "k_stop",      # 1/min   search stop after the first extension -> p_stop (0 = never)
        "p_on",
        "p_stop",

        # cis/trans telegraph. Two states, two rates:
        #   k_jump1(t) -> P(leave | in the cis window). Destination: ANY bin of
        #                 the genome. NOT constant: the confinement opens as the
        #                 Rad51 filament grows (see tau_open), so this one is a
        #                 computed at each step (engine/events.py, p_jump1).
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
        # What a jump does to what the filament holds (engine/events.py, jump):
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
        donors: list[dn.Donor],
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
        self.filament: fl.Filament = filament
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

        # --- Rates (1/min) ----------------------------------------------------
        self.k_on: float            = float(params["k_on"])
        self.k_off1: float          = float(params["k_off1"])
        self.k_dloop: float         = float(params["k_dloop"])
        self.k_off2: float          = float(params["k_off2"])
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
        # What a jump of the filament does to what it holds (docs/parameters.md,
        # "Mobility").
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


    def _seeding(self, parameters: dict):
        if "force_seed" in parameters:
            self.seed = int(parameters["force_seed"])
        else:
            seed0 = int(parameters["seed_zero"])
            uid_int = design.uid_to_seed_int(self.uid)
            # Hash the positional key (seed0, uid, cell_id) with SeedSequence:
            # statistically independent streams even for adjacent (uid, cell_id).
            # The engine seeds itself with it (engine/loop.py).
            ss = np.random.SeedSequence([seed0, uid_int, int(self.cell_id)])
            self.seed = int(ss.generate_state(1, dtype=np.uint32)[0])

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
        # No p_jump1 scalar: k_jump1 is time-dependent (tau_open) and its clock
        # starts at the cell's own cut time (engine/events.py, p_jump1).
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
        # Genome: which bins are on the broken chromosome
        # ------------------------------------------------------------------
        self.genome.set_intra_bins(dsb_bin_idx=self.filament.dsb_bin_id)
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

        self.occupancy = tr.Occupancy(
            n_tp=self.n_timepoints,
            capture=self.capture_every,
            flt_size=self.filament.size,
            flt_name=self.filament.name,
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
        """One cell: simulate it, save its records, draw its figures if asked."""
        self._log("START")
        bridge.simulate(self.seed, self.filament.engine_inputs, self.engine_params(),
                        self.tracker, self.occupancy, self.genome)
        self.tracker.summarize()
        npz_traj_path = self._save_records()
        if self.plot and len(self.plot_types) > 0:
            self._plot_cell(npz_traj_path)
        self._log("END")

    def _log(self, tag: str) -> None:
        if self.verbose:
            now = datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
            print(f"[SIM] :: [{tag:<5}] : {self.uid:>12} | SEED: {self.seed:>12} | "
                  f"WORKER: {self.worker:>3} | CELL {self.cell_id:>5} | {now}", flush=True)

    def engine_params(self) -> pm.Params:
        """This parameter set, as the compiled engine reads it."""
        grid = self.time_grid
        return bridge.to_params(
            self.filament.rates,
            ksize=self.ksize, spacing=int(self.filament.kmer_spacing), mm_gap=self.mm_gap_rad51,
            n_steps=self.n_timepoints, capture=self.capture_every,
            tau_cut=grid.minutes_to_steps(self.tau_cut),
            resected=self.v_resec * grid.dt_minutes,
            rdh54_mean=self.filament.size * self.filament.rates.rdh54_per_kb / 1000.0,
            p_on=self.p_on, p_stop=self.p_stop,
            dsb_bin=self.filament.dsb_bin_id, k_jump1_max=self.k_jump1_max,
            tau_open=grid.minutes_to_steps(self.tau_open), p_jump2=self.p_jump2,
            drop_frags=self.frags_on_move == "drop", drop_dloops=self.dloops_on_move == "drop",
            anchor=self.dloops_on_move == "anchor")

    def _save_records(self) -> str:
        """Write the records of the cell. Returns the path of its trajectories."""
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
        return npz_traj_path

    def _plot_cell(self, npz_traj_path: str) -> None:
        """The figures of this cell alone."""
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
                y_max = len(self.bins_names)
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
        self.occupancy.save(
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
