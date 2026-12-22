"""What one cell leaves: Tracker (counts, curves, contacts, D-loops) and Occupancy (the state of
each nt of the filament). The engine fills them (engine/bridge.py), simulation.py saves them.
"""

import json
import zipfile
from os.path import join

import numpy as np
from numpy import int16, uint8, uint16
from numpy.typing import NDArray

from sherpa.model.kinetics import TimeGrid

# the times of a D-loop, -1 if it never happened
DLOOP_TIMES = ("t_microhomology", "t_creation", "t_disruption", "t_dext", "t_clip")
# the curves that the engine writes as changes; the last two have one row per donor
CURVES = ("n_bp_total", "n_bp_offtarget", "n_bp_ontarget", "n_fragments", "donor_n_bp_total",
          "donor_DLC")


def savez_fast(path: str, **arrays) -> None:
    """np.savez_compressed at the zlib level 1 instead of 6: written twice as fast, for a file a
    quarter larger. For the records of the cells, usually deleted once aggregated."""
    if not path.endswith(".npz"):
        path += ".npz"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1,
                         allowZip64=True) as zf:
        for key, value in arrays.items():
            with zf.open(key + ".npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.asanyarray(value), allow_pickle=False)


def nonzero(name: str, contacts: NDArray) -> dict[str, NDArray]:
    """The contacts [dump, bin] as they are saved: only those that are not 0, about 1 %.

        {name}_at   where they are, dump * n_bins + bin
        {name}_nt   how many nt
    """
    at = np.flatnonzero(contacts != 0)       # 4 times faster than flatnonzero(contacts)
    return {f"{name}_at": at.astype(np.uint32), f"{name}_nt": contacts.ravel()[at]}


class Tracker:
    """One cell. The engine counts in steps and writes the curves as the change at each step.
    summarize() adds them up, crops them where the search stopped, puts the times in seconds,
    computes the summary of the cell at the precision of a step, then keeps the dumps."""

    def __init__(self, cell_id: int, grid: TimeGrid, bins: list[str], donors: list[str],
                 intra_bins_id: list[int], dsb_bin_id: int) -> None:
        self.id = cell_id
        self.grid = grid
        self.donors = donors
        self.intra_bins_id = np.asarray(intra_bins_id, dtype=int)
        self.dsb_bin_id = dsb_bin_id

        # How many times each event happened
        self.counter: dict[str, int] = {
            "n_kon": 0,       # association of a k-mer (k_on)
            "n_koff1": 0,     # dissociation of a fragment (k_off1)
            "n_koff2": 0,     # reversal of a D-loop (k_off2)
            "n_kclip": 0,     # 3' flap clipped on an internal D-loop (k_clip)
            "n_kdloop": 0,    # formation of a D-loop (k_dloop)
            "n_kext": 0,      # elongation of a fragment by 1 nt or more
            "n_kdext": 0,     # extension of a D-loop (k_dext); several per cell until k_stop
        }
        self.t_stop = -1      # the step at which the search stopped, -1 if it never did

        # Curves [steps], then [dumps] once summarized; one row per donor for the last two
        n_steps = grid.n_steps
        self.mobility: NDArray = np.zeros(n_steps, dtype=uint16)      # bin of the DSB
        self.n_bp_total: NDArray = np.zeros(n_steps, dtype=int16)
        self.n_bp_offtarget: NDArray = np.zeros(n_steps, dtype=int16)
        self.n_bp_ontarget: NDArray = np.zeros(n_steps, dtype=int16)
        self.n_fragments: NDArray = np.zeros(n_steps, dtype=int16)
        self.donor_n_bp_total: NDArray = np.zeros((len(donors), n_steps), dtype=int16)
        self.donor_DLC: NDArray = np.zeros((len(donors), n_steps), dtype=int16)

        # Contacts [dumps, bins]
        self.bins_contacts_all: NDArray = np.zeros((grid.n_dumps, len(bins)), dtype=uint16)
        self.bins_contacts_dloops: NDArray = np.zeros((grid.n_dumps, len(bins)), dtype=uint16)

        self.dloops: dict[str, NDArray] = {}      # one array per column, one value per D-loop
        self.summary: dict[str, int | float | str] = {}

    # ------------------------------------------------------------------
    # Once the cell is over
    # ------------------------------------------------------------------
    def summarize(self) -> None:
        """Finish the curves and the D-loops, compute the summary, keep the dumps."""
        self._add_up_curves()
        self._crop()
        self._date_dloops()
        self.summary = {
            **self.counter,
            "n_moves": int(np.count_nonzero(np.diff(self.mobility))),
            "t_1st_association": self._first(self.n_bp_total),
            **self._dloops_summary(),
            **self._extensions_summary(),
            **{f"{d}_t_1st_association": self._first(self.donor_n_bp_total[i])
               for i, d in enumerate(self.donors)},
            **self._places_summary(),
        }
        self._keep_dumps()

    def _add_up_curves(self) -> None:
        """From the change at each step to the value at each step."""
        for name in CURVES:
            setattr(self, name, np.cumsum(getattr(self, name), axis=-1, dtype=uint16))

    def _crop(self) -> None:
        """The cell ends with the step where the search stopped: nothing after."""
        if self.t_stop == -1:
            return
        for name in CURVES:
            getattr(self, name)[..., self.t_stop + 1:] = 0
        self.mobility = self.mobility[:self.t_stop + 1]

    def _date_dloops(self) -> None:
        """The times in seconds. period: how long a D-loop lasted, until its disruption or its
        extension, else until the search stopped, else until the end."""
        d, grid = self.dloops, self.grid
        d.update({name: grid.seconds(d[name]) for name in DLOOP_TIMES})
        end = grid.seconds(self.t_stop if self.t_stop != -1 else grid.n_steps - 1)
        left = np.maximum(d["t_disruption"], d["t_dext"])
        d["period"] = np.where(left == -1, end, left).astype(left.dtype) - d["t_creation"]

    def _first(self, curve: NDArray) -> int | float:
        """When the curve leaves 0, inf if it never does."""
        steps = np.flatnonzero(curve)
        return self.grid.seconds(steps[0]) if steps.size else float("inf")

    def _dloops_summary(self) -> dict[str, int | float]:
        """Number, first time (s), size (nt) and duration (s) of the D-loops."""
        size, start, where = self.dloops["size"], self.dloops["t_creation"], self.dloops["type"]
        kinds = {"": np.ones(len(size), bool), "ontarget_": where != "H", "offtarget_": where == "H"}

        def average(values: NDArray) -> int:
            return int(values.sum()) // len(values) if len(values) else 0

        def earliest(times: NDArray) -> int | float:
            return times.min().item() if len(times) else float("inf")

        out: dict[str, int | float] = {}
        out |= {f"n_{kind}dloops": int(of.sum()) for kind, of in kinds.items()}
        out |= {f"t_1st_{kind}dloop": earliest(start[of]) for kind, of in kinds.items()}
        out["avg_dloop_period"] = average(self.dloops["period"])
        out |= {f"avg_{kind}dloop_size": average(size[of]) for kind, of in kinds.items()}
        for d in self.donors:
            of = where == d
            n = int(of.sum())
            out[f"{d}_n_dloops"] = n
            out[f"{d}_avg_dloop_size"] = int(size[of].sum()) / n if n else 0
            out[f"{d}_t_1st_dloop"] = earliest(start[of])
        return out

    def _extensions_summary(self) -> dict[str, int | float | str]:
        """The first extension, the stop, and the first extension on each donor: its curve over
        the cells is the DLE, the fraction of broken molecules extended on it (Piazza 2019)."""
        extended = np.flatnonzero(self.dloops["t_dext"] >= 0)
        times, where = self.dloops["t_dext"][extended], self.dloops["type"][extended]
        first = int(times.argmin()) if len(times) else None
        out: dict[str, int | float | str] = {
            "t_1st_dext": "" if first is None else times[first].item(),
            "donor_1st_dext": "" if first is None else str(where[first]),
            "t_stop": self.grid.seconds(self.t_stop) if self.t_stop != -1 else "",
        }
        for d in self.donors:
            on_donor = times[where == d]
            out[f"{d}_t_1st_dext"] = on_donor.min().item() if len(on_donor) else float("inf")
            out[f"{d}_n_kdext"] = len(on_donor)
        return out

    def _places_summary(self) -> dict[str, float]:
        """Where the DSB was, in seconds, and what it touched. time_at_dsb is spent in the bin of
        the DSB, the confined state of the model; time_intra on its whole chromosome, what ssHi-C
        measures. nt_in_contact: how many nt are paired, on average over the simulation."""
        dt = self.grid.dt
        intra = int(np.isin(self.mobility, self.intra_bins_id).sum())
        contacts = self.bins_contacts_all[1:].mean(axis=0)
        nt, nt_intra = float(contacts.sum()), float(contacts[self.intra_bins_id].sum())
        return {
            "time_intra": intra * dt,
            "time_inter": (len(self.mobility) - intra) * dt,
            "time_at_dsb": int((self.mobility == self.dsb_bin_id).sum()) * dt,
            "nt_in_contact": round(nt, 3),
            "nt_in_contact_intra": round(nt_intra, 3),
            "nt_in_contact_inter": round(nt - nt_intra, 3),
        }

    def _keep_dumps(self) -> None:
        for name in CURVES:
            setattr(self, name, self.grid.at_dumps(getattr(self, name)))
        self.mobility = self.grid.at_dumps(self.mobility, start=self.dsb_bin_id)

    # ------------------------------------------------------------------
    # Out
    # ------------------------------------------------------------------
    def trajectories(self) -> dict[str, NDArray]:
        """The contacts and the curves of the cell. records/totals.py reads these keys."""
        out = {
            **nonzero("bins_contacts", self.bins_contacts_all),
            **nonzero("bins_contacts_dloops_only", self.bins_contacts_dloops),
            "n_bp_total": self.n_bp_total,
            "n_bp_offtarget": self.n_bp_offtarget,
            "n_bp_ontarget": self.n_bp_ontarget,
            "n_fragments": self.n_fragments,
            "mobility": self.mobility,
        }
        for i, d in enumerate(self.donors):
            out[f"{d}_n_bp_total"] = self.donor_n_bp_total[i]
            out[f"{d}_DLC"] = self.donor_DLC[i]
        return out

    def save(self, trajs_dir: str, stats_dir: str, filament_name: str) -> None:
        """The three files of the cell: curves, summary, D-loops."""
        savez_fast(join(trajs_dir, f"{filament_name}_track_traj_cell_{self.id}.npz"),
                   **self.trajectories())
        with open(join(stats_dir, f"{filament_name}_stats_cell_{self.id}.json"), "w",
                  encoding="utf-8") as fh:
            json.dump({"summary": self.summary}, fh, ensure_ascii=False)
        savez_fast(join(stats_dir, f"{filament_name}_dloops_cell_{self.id}.npz"), **self.dloops)


class Occupancy:
    """The state of each nt of the filament at each dump, for the figure of a cell."""

    def __init__(self, grid: TimeGrid, filament_size: int, filament_name: str):
        self.filament_name = filament_name
        self.mat: NDArray = np.zeros((grid.n_dumps, filament_size), dtype=uint8)

    def save(self, cell_id: int, path: str) -> None:
        savez_fast(path, occupancy=self.mat, filament_name=np.array([self.filament_name]),
                   cell_id=np.array([cell_id]))
