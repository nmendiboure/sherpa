"""What one cell leaves. The engine writes it in arrays (engine/records.py), Tracker makes the
curves, the D-loops and the summary of the cell out of them.
"""

import json
import zipfile
from os.path import join

import numpy as np
from numpy.typing import NDArray

from sherpa.model.engine.records import Records
from sherpa.model.genome import Genome
from sherpa.model.kinetics import TimeGrid

# How many times each event happened in the cell
EVENTS = (
    "n_kon",       # association of a k-mer (k_on)
    "n_koff1",     # dissociation of a fragment (k_off1)
    "n_koff2",     # reversal of a D-loop (k_off2)
    "n_kclip",     # 3' flap clipped on an internal D-loop (k_clip)
    "n_kdloop",    # formation of a D-loop (k_dloop)
    "n_kext",      # elongation of a fragment by 1 nt or more
    "n_kdext",     # extension of a D-loop (k_dext); several per cell until k_stop
)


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
    """A finished cell: its curves and contacts at each dump, its D-loops, its summary.

    The engine counts in steps and writes the change of each curve at each step. Here the changes
    are added up, the cell is cropped where its search stopped, the times are put in seconds. The
    summary is computed at the precision of a step, then only the dumps are kept."""

    def __init__(self, cell_id: int, grid: TimeGrid, genome: Genome, dsb_bin_id: int,
                 donors: list[str], records: Records, counts, dloops) -> None:
        """records, counts, dloops: what bridge.simulate returns."""
        self.id = cell_id
        self.grid = grid
        self.donors = donors
        self.intra_bins_id = np.asarray(genome.intra_bins_idx, dtype=int)
        self.dsb_bin_id = dsb_bin_id
        # the step at which the search stopped, -1 if it never did
        self.t_stop = int(counts.t_stop) if counts.t_stop < grid.n_steps else -1

        self.bins_contacts_all = records.contacts               # [dump, bin]
        self.bins_contacts_dloops = records.contacts_dloops
        self.occupancy = records.occupancy                      # [dump, nt of the filament]
        self.mobility = records.mobility                        # [step] bin where the filament is
        self.curves = {                                         # [step] or [donor, step]
            "n_bp_total": records.bp, "n_bp_offtarget": records.bp_off,
            "n_bp_ontarget": records.bp_on, "n_fragments": records.n_fragments,
            "donor_n_bp_total": records.donor_bp, "donor_DLC": records.donor_dlc}
        self._add_up_curves()

        self.dloops = self._dloops_table(dloops, genome)        # {column: one value per D-loop}
        self.summary: dict[str, int | float | str] = {
            **{event: int(counts[event]) for event in EVENTS},
            "n_moves": int(np.count_nonzero(np.diff(self.mobility))),
            "t_1st_association": self._first(self.curves["n_bp_total"]),
            **self._dloops_summary(),
            **self._extensions_summary(),
            **{f"{d}_t_1st_association": self._first(self.curves["donor_n_bp_total"][i])
               for i, d in enumerate(donors)},
            **self._places_summary(),
        }

        self.curves = {name: grid.at_dumps(curve) for name, curve in self.curves.items()}
        self.mobility = grid.at_dumps(self.mobility, start=dsb_bin_id)

    # ------------------------------------------------------------------
    # The steps of __init__
    # ------------------------------------------------------------------
    def _add_up_curves(self) -> None:
        """From the change at each step to the value at each step. Nothing after the stop."""
        for name, change in self.curves.items():
            self.curves[name] = np.cumsum(change, axis=-1, dtype=np.uint16)
        if self.t_stop != -1:
            for curve in self.curves.values():
                curve[..., self.t_stop + 1:] = 0
            self.mobility = self.mobility[:self.t_stop + 1]

    def _dloops_table(self, rows: NDArray, genome: Genome) -> dict[str, NDArray]:
        """The D-loops, one array per column, times in seconds (-1: never happened).

        type     the name of the donor, "H" elsewhere
        period   how long it lasted: until its disruption or its extension, else until the
                 search stopped, else until the end of the cell"""
        seconds = self.grid.seconds
        place = {row: chr_strand for chr_strand, row in genome.seq_row.items()}
        chr_strand = np.array([place[row] for row in rows["seq"].tolist()], int).reshape(-1, 2)
        table = {
            "t_microhomology": seconds(rows["t_fragment"]),
            "t_creation": seconds(rows["t0"]),
            "t_disruption": seconds(rows["t_off"]),
            "t_dext": seconds(rows["t_dext"]),
            "t_clip": seconds(rows["t_clip"]),
            "size": rows["end"] - rows["start"] + 1,
            "n_mismatches": np.array(rows["n_mm"]),
            "tail_3p": np.array(rows["tail_3p"]),
            "chr": chr_strand[:, 0].astype(np.int32),
            "strand": chr_strand[:, 1].astype(np.int32),
            "bin": genome.bins_start[rows["bin"]].astype(np.int32),
            "type": np.array(["H", *self.donors], "U16")[rows["donor"] + 1],
        }
        end = seconds(self.t_stop if self.t_stop != -1 else self.grid.n_steps - 1)
        left = np.maximum(table["t_disruption"], table["t_dext"])
        table["period"] = np.where(left == -1, end, left).astype(left.dtype) - table["t_creation"]
        return table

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

    # ------------------------------------------------------------------
    # Out
    # ------------------------------------------------------------------
    def trajectories(self) -> dict[str, NDArray]:
        """The contacts and the curves of the cell. records/totals.py reads these keys."""
        out = {
            **nonzero("bins_contacts", self.bins_contacts_all),
            **nonzero("bins_contacts_dloops_only", self.bins_contacts_dloops),
            **{name: self.curves[name] for name in ("n_bp_total", "n_bp_offtarget",
                                                     "n_bp_ontarget", "n_fragments")},
            "mobility": self.mobility,
        }
        for i, d in enumerate(self.donors):
            out[f"{d}_n_bp_total"] = self.curves["donor_n_bp_total"][i]
            out[f"{d}_DLC"] = self.curves["donor_DLC"][i]
        return out

    def save(self, trajs_dir: str, stats_dir: str, filament_name: str) -> None:
        """The three files of the cell: curves, summary, D-loops."""
        savez_fast(join(trajs_dir, f"{filament_name}_track_traj_cell_{self.id}.npz"),
                   **self.trajectories())
        with open(join(stats_dir, f"{filament_name}_stats_cell_{self.id}.json"), "w",
                  encoding="utf-8") as fh:
            json.dump({"summary": self.summary}, fh, ensure_ascii=False)
        savez_fast(join(stats_dir, f"{filament_name}_dloops_cell_{self.id}.npz"), **self.dloops)
