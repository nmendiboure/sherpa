"""One simulation: a parameter set, whose cells are run one by one.

    run_cell    the engine (engine/loop.py) -> Tracker (tracker.py) -> its files and figures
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
from sherpa.model.donor import Donor
from sherpa.model.engine.cell import Inputs
from sherpa.model.filament import Filament
from sherpa.model.genome import Genome
from sherpa.model.rates import make_params
from sherpa.model.tracker import Tracker, savez_fast


def cell_seed(seed_zero: int, uid: str, cell_id: int) -> int:
    """The seed of a cell. Hashed, so that neighbouring cells or sets have independent draws."""
    key = [seed_zero, design.uid_to_seed_int(uid), cell_id]
    return int(np.random.SeedSequence(key).generate_state(1, dtype=np.uint32)[0])


class Simulation:
    """
    dataset      the yaml, with the values of this parameter set
    inputs       the genome, the Hi-C map and the pairs, as the engine reads them
    folders      where its files go (records/layout.py)
    keep_files   each cell also gets its own files
    """

    def __init__(self, uid: str, dataset: dict, genome: Genome, filament: Filament,
                 donors: list[Donor], inputs: Inputs, folders: dict[str, str], *,
                 keep_files: bool = False, worker: int = 0, verbose: bool = False) -> None:
        self.uid = uid
        self.parameters = dataset["parameters"]
        self.plots = dataset["plots"]
        self.genome = genome
        self.filament = filament
        self.donors = [d.name for d in donors]
        self.inputs = inputs
        self.folders = folders
        self.keep_files = keep_files
        self.worker = worker
        self.verbose = verbose

        self.grid = kn.build_time_grid(self.parameters)
        self.params = make_params(self.parameters, self.grid, ksize=filament.ksize,
                                  size=filament.size, dsb_bin=filament.dsb_bin_id)

    def run_cell(self, cell_id: int, draw: bool = False) -> Tracker:
        """Run a cell, write its files, draw its figures if asked. An error or a warning says
        which cell it comes from."""
        seed = cell_seed(self.parameters["seed_zero"], self.uid, cell_id)
        who = f"UID={self.uid} | CELL={cell_id} | SEED={seed} | WORKER={self.worker}"
        self._log("START", cell_id, seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                records, counts, dloops = bridge.simulate(seed, self.inputs, self.params,
                                                          len(self.donors))
                cell = Tracker(cell_id, self.grid, self.genome, self.filament.dsb_bin_id,
                               self.donors, records, counts, dloops)
                if self.keep_files:
                    cell.save(self.folders["trajs"], self.folders["stats"], self.filament.name)
                if draw:
                    self._draw(cell)
            except Exception as e:
                raise RuntimeError(f"[SIM CRASH] {who} | ERROR={type(e).__name__}: {e}") from e
        for w in caught:
            print(f"[SIM WARNING] {who} | {w.category.__name__}: {w.message} "
                  f"(file={w.filename}, line={w.lineno})", flush=True)
        self._log("END", cell_id, seed)
        return cell

    def _log(self, tag: str, cell_id: int, seed: int) -> None:
        if self.verbose:
            now = datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
            print(f"[SIM] :: [{tag:<5}] : {self.uid:>12} | SEED: {seed:>12} | "
                  f"WORKER: {self.worker:>3} | CELL {cell_id:>5} | {now}", flush=True)

    def _draw(self, cell: Tracker) -> None:
        """The figures of one cell, those named in `plots: traj: list:` of the yaml."""
        wanted = self.plots["traj"]["list"]
        if not wanted:
            return
        name = self.filament.name
        common = {"filament_name": name, "n_hours": self.grid.n_hours,
                  "plot_format": self.plots["format"]}
        curves = {"n_bp_total": self.filament.size, "n_bp_ontarget": self.filament.size,
                  "n_bp_offtarget": self.filament.size, "mobility": len(self.genome.bins_names)}
        for attr in (a for a in wanted if a in curves):
            cell_plots.plot_trajectories(
                mat=cell.mobility if attr == "mobility" else cell.curves[attr], attr=attr,
                y_max=curves[attr], dump_every=self.grid.dump_every, cell_id=cell.id,
                outdir=self.folders["plots"], **common)

        savez_fast(join(self.folders["occup"], f"{name}_occupancy_matrix_cell_{cell.id}.npz"),
                   occupancy=cell.occupancy, filament_name=np.array([name]),
                   cell_id=np.array([cell.id]))
        if "occupancy_states_cell" in wanted:
            cell_plots.plot_occupancy(cell.occupancy, cell_id=cell.id,
                                      outdir=self.folders["plots"], **common)
        if "bins_contacts_cell" in wanted:
            contact_plots.plot_bins_heatmap(
                mat=cell.bins_contacts_all, attr=f"bins_contacts_cell_{cell.id}",
                bins=self.genome.bins_names, outdir=self.folders["plots"], **common)
