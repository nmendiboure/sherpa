"""One cell: run the engine on it, keep its records, draw its figures if asked.

The orchestrator makes one CellSimulation per cell and calls run(). The model itself is in
engine/, the summary of a cell in tracker.py.
"""

import warnings
from datetime import datetime
from os.path import join

import numpy as np

import sherpa.design as design
import sherpa.model.engine.bridge as bridge
import sherpa.model.kinetics as kn
import sherpa.plots.cell as cell_plots
import sherpa.plots.simulation.contacts as contact_plots
from sherpa.model.engine.params import Params
from sherpa.model.filament import Filament
from sherpa.model.genome import Genome
from sherpa.model.tracker import Occupancy, Tracker
from sherpa.records.totals import Totals


def cell_seed(seed_zero: int, uid: str, cell_id: int) -> int:
    """The seed of a cell. Hashed, so that neighbouring cells or sets have independent draws."""
    key = [int(seed_zero), design.uid_to_seed_int(uid), int(cell_id)]
    return int(np.random.SeedSequence(key).generate_state(1, dtype=np.uint32)[0])


class CellSimulation:
    """One cell of one parameter set.

    dataset      the yaml, with the values of this parameter set
    filament     bound to the donors and to the rates of this set
    directories  where its files go (orchestrator)
    totals       the cell is added to it; None: the cell gets its own files
    """

    def __init__(self, uid: str, cell_id: int, dataset: dict, genome: Genome, filament: Filament,
                 donors: list, directories: dict[str, str], *, worker: int = 0,
                 make_plot: bool = False, verbose: bool = False,
                 totals: Totals | None = None) -> None:
        self.uid = uid
        self.cell_id = cell_id
        self.params = dataset["parameters"]
        self.plots = dataset["plots"]
        self.genome = genome
        self.filament = filament
        self.directories = directories
        self.worker = worker
        self.make_plot = make_plot
        self.verbose = verbose
        self.totals = totals

        self.seed = cell_seed(self.params["seed_zero"], uid, cell_id)
        self.grid = kn.build_time_grid(self.params)
        n_steps, capture = self.grid.n_timepoints, self.grid.capture_every
        self.tracker = Tracker(cell_id=cell_id, n_steps=n_steps, capture=capture,
                               bins=genome.bins_names, donors=[d.name for d in donors],
                               intra_bins_id=genome.intra_bins_idx, dsb_bin_id=filament.dsb_bin_id)
        self.occupancy = Occupancy(n_steps, capture, filament.size, filament.name)

    def run(self) -> None:
        """Run the cell. An error or a warning says which cell it comes from."""
        who = f"UID={self.uid} | CELL={self.cell_id} | SEED={self.seed} | WORKER={self.worker}"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                self._run()
            except Exception as e:
                raise RuntimeError(f"[SIM CRASH] {who} | ERROR={type(e).__name__}: {e}") from e
        for w in caught:
            print(f"[SIM WARNING] {who} | {w.category.__name__}: {w.message} "
                  f"(file={w.filename}, line={w.lineno})", flush=True)

    # ------------------------------------------------------------------
    # The steps of run()
    # ------------------------------------------------------------------
    def _run(self) -> None:
        self._log("START")
        bridge.simulate(self.seed, self.filament.engine_inputs, self._engine_params(),
                        self.tracker, self.occupancy, self.genome)
        self.tracker.summarize()
        if self.totals is None:
            self.tracker.save(self.directories["trajs"], self.directories["stats"],
                              self.filament.name)
        else:
            self.totals.add(self.cell_id, self.tracker.trajectories(), self.tracker.summary,
                            self.tracker.dloops)
        if self.make_plot and self.plots["traj"]["list"]:
            self._plot()
        self._log("END")

    def _log(self, tag: str) -> None:
        if self.verbose:
            now = datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
            print(f"[SIM] :: [{tag:<5}] : {self.uid:>12} | SEED: {self.seed:>12} | "
                  f"WORKER: {self.worker:>3} | CELL {self.cell_id:>5} | {now}", flush=True)

    def _engine_params(self) -> Params:
        """This parameter set, as the compiled engine reads it."""
        p, grid, filament = self.params, self.grid, self.filament
        return bridge.to_params(
            filament.rates,
            ksize=filament.ksize, spacing=int(filament.kmer_spacing), mm_gap=int(p["mm_gap_rad51"]),
            n_steps=grid.n_timepoints, capture=grid.capture_every,
            tau_cut=grid.minutes_to_steps(p["tau_cut"]),
            resected=float(p["v_resec"]) * grid.dt_minutes,
            rdh54_mean=filament.size * filament.rates.rdh54_per_kb / 1000.0,
            p_on=grid.rate_to_prob(float(p["k_on"])), p_stop=grid.rate_to_prob(float(p["k_stop"])),
            dsb_bin=filament.dsb_bin_id, k_jump1_max=float(p["k_jump1_max"]),
            tau_open=grid.minutes_to_steps(p["tau_open"]),
            p_jump2=grid.rate_to_prob(float(p["k_jump2"])),
            drop_frags=p["frags_on_move"] == "drop", drop_dloops=p["dloops_on_move"] == "drop",
            anchor=p["dloops_on_move"] == "anchor")

    def _plot(self) -> None:
        """The figures of this cell alone, those named in `plots: traj: list:` of the yaml."""
        wanted, plots_dir, plot_format = (self.plots["traj"]["list"], self.directories["plots"],
                                          self.plots["format"])
        name, n_steps, n_hours = (self.filament.name, self.grid.n_timepoints,
                                  float(self.grid.n_hours))
        curves = self.tracker.trajectories()
        highest = {"n_bp_total": self.filament.size, "n_bp_ontarget": self.filament.size,
                   "n_bp_offtarget": self.filament.size, "mobility": len(self.genome.bins_names)}
        for attr in wanted:
            if attr in highest:
                cell_plots.plot_trajectories(
                    mat=curves[attr], attr=attr, filament_name=name, y_max=highest[attr],
                    x_max=n_steps, n_hours=n_hours, cell_id=self.cell_id, outdir=plots_dir,
                    plot_format=plot_format)

        occupancy_npz = join(self.directories["occup"],
                             f"{name}_occupancy_matrix_cell_{self.cell_id}.npz")
        self.occupancy.save(self.cell_id, occupancy_npz)
        if "occupancy_states_cell" in wanted:
            cell_plots.plot_occupancy(occupancy_npz=occupancy_npz, outdir=plots_dir,
                                      n_hours=n_hours, plot_format=plot_format)
        if "bins_contacts_cell" in wanted:
            contact_plots.plot_bins_heatmap(
                mat=self.tracker.bins_contacts_all, attr=f"bins_contacts_cell_{self.cell_id}",
                bins=self.genome.bins_names, filament_name=name, plots_dir=plots_dir,
                capture_every=self.grid.capture_every, timepoints=n_steps, n_hours=n_hours,
                plot_format=plot_format)
