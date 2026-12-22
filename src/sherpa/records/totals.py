"""What a simulation keeps of its cells: sums, and a few lists with one entry per cell.

    add      one more cell
    save     one file for all the cells added
    merge    add the cells of such a file

With -A and without -K, a worker adds up the cells of its batch and writes one file, instead of
three files per cell (run/orchestrator.py). records/aggregate.py merges the files of the batches,
or adds the files of the cells when these were kept: both ways give the same numbers.
"""

import json
import re
from os import listdir
from os.path import join

import numpy as np

from sherpa.model.tracker import savez_fast

# the columns of the D-loops that the aggregation reads (tracker.dloops_to_arrays has them all)
DLOOP_COLUMNS = ("size", "period", "chr", "bin", "type", "t_creation", "t_dext",
                 "t_microhomology", "time_to_dloop", "tail_3p", "t_clip")


def batch_path(folder: str, filament_name: str, first_cell: int) -> str:
    return join(folder, f"{filament_name}_batch_{first_cell}.npz")


def batch_files(folder: str) -> list[str]:
    """The files of the batches, in the order of their cells."""
    found = [(int(m.group(1)), name) for name in listdir(folder)
             if (m := re.search(r"_batch_(\d+)\.npz$", name))]
    return [join(folder, name) for _, name in sorted(found)]


def cells_of(path: str) -> list[int]:
    """The cells added up in the file of a batch."""
    with np.load(path) as batch:
        return batch["cells"].tolist()


class Totals:
    """The cells added so far. `n_cells` is the room for them, `n` how many there are."""

    def __init__(self, donors: list[str], n_cells: int, timepoints: int, n_snapshots: int,
                 n_bins: int, intra_bins: list[int]):
        self.donors = donors
        self.is_intra = np.isin(np.arange(n_bins), intra_bins)
        self.n = 0

        # sums over the cells
        self.curves = {name: np.zeros(timepoints, np.int64)
                       for name in ("n_bp_total", "n_bp_offtarget", *(f"{d}_n_bp_total" for d in donors))}
        self.contacts = np.zeros((n_snapshots, n_bins), np.uint32)
        self.contacts_dloops_only = np.zeros((n_snapshots, n_bins), np.uint32)

        # one row per cell
        self.cells = np.zeros(n_cells, np.int64)
        self.dlc = {d: np.zeros((n_cells, timepoints), np.uint16) for d in donors}
        self.nt = np.zeros((n_cells, n_snapshots), np.uint32)          # in contact, all bins
        self.nt_intra = np.zeros((n_cells, n_snapshots), np.uint32)    # on the broken chromosome
        self.summaries: list[dict] = []
        self.dloops: dict[str, list] = {key: [] for key in ("cell", *DLOOP_COLUMNS)}

    def add(self, cell: int, traj, summary: dict, dloops) -> None:
        """One more cell. traj, dloops: what tracker.trajectories and dloops_to_arrays return,
        or the npz they are saved in."""
        row = self.n
        for name, curve in self.curves.items():
            curve += traj[name]
        # the contacts that are not 0 (tracker.nonzero): no place comes twice
        at, nt = traj["bins_contacts_at"], traj["bins_contacts_nt"]
        self.contacts.ravel()[at] += nt
        self.contacts_dloops_only.ravel()[traj["bins_contacts_dloops_only_at"]] += \
            traj["bins_contacts_dloops_only_nt"]

        self.cells[row] = cell
        for d in self.donors:
            self.dlc[d][row] = traj[f"{d}_DLC"]
        n_snapshots, n_bins = self.contacts.shape
        snapshot, bin_ = np.divmod(at, n_bins)
        self.nt[row] = np.bincount(snapshot, nt, n_snapshots)
        self.nt_intra[row] = np.bincount(snapshot, nt * self.is_intra[bin_], n_snapshots)
        self.summaries.append(summary)
        self.dloops["cell"].append(np.full(len(dloops["size"]), cell, np.int32))
        for key in DLOOP_COLUMNS:
            self.dloops[key].append(dloops[key])
        self.n += 1

    def save(self, path: str) -> None:
        n = self.n
        savez_fast(
            path,
            cells=self.cells[:n], nt=self.nt[:n], nt_intra=self.nt_intra[:n],
            contacts=self.contacts, contacts_dloops_only=self.contacts_dloops_only,
            summaries=np.frombuffer(json.dumps(self.summaries).encode(), np.uint8),
            **self.curves,
            **{f"{d}_DLC": self.dlc[d][:n] for d in self.donors},
            **{f"dloops_{key}": np.concatenate(parts) for key, parts in self.dloops.items()},
        )

    def merge(self, batch) -> None:
        """Add the cells of a batch: `batch` is the npz written by save."""
        cells = batch["cells"]
        rows = slice(self.n, self.n + len(cells))
        for name, curve in self.curves.items():
            curve += batch[name]
        self.contacts += batch["contacts"]
        self.contacts_dloops_only += batch["contacts_dloops_only"]

        self.cells[rows] = cells
        for d in self.donors:
            self.dlc[d][rows] = batch[f"{d}_DLC"]
        self.nt[rows] = batch["nt"]
        self.nt_intra[rows] = batch["nt_intra"]
        self.summaries += json.loads(batch["summaries"].tobytes())
        for key, parts in self.dloops.items():
            parts.append(batch[f"dloops_{key}"])
        self.n = rows.stop
