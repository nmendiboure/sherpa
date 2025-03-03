""" Track class """

import numpy as np
from numpy.typing import NDArray
from numpy import float32, uint32, uint16, int16, uint8
import yaml


class SingleTrack(object):
    """SingleTrack class"""

    @classmethod
    def default(cls):
        """Default constructor"""
        return cls(
            cell_id=0,
            fil_name="",
            fil_size=2000,
            tp=10000,
            capture=10,
            bins=[],
            donors=[],
            dsb_bin_id=0,
            crosslink_density=250,
        )

    def __init__(
        self,
        cell_id: int,
        fil_name: str,
        fil_size: int,
        tp: int,
        capture: int,
        bins: list[str],
        donors: list[str],
        dsb_bin_id: int,
        crosslink_density: int,
    ) -> None:

        self.id: int = cell_id
        self.filament_name: str = fil_name
        self.filament_size: int = fil_size
        self.timepoints: int = tp
        self.capture_every: int = capture
        self.bins: list[str] = bins
        self.donors: list[str] = donors
        self.dsb_bin_id: int = dsb_bin_id
        self.crosslink_density: int = crosslink_density

        ### ACTIONS
        self.actions: dict[str, NDArray] = {
            "kon1": np.zeros(tp, dtype=uint8),
            "koff1": np.zeros(tp, dtype=uint8),
            "koff2": np.zeros(tp, dtype=uint8),
            "kext": np.zeros(tp, dtype=uint8),
            "dloop": np.zeros(tp, dtype=uint8),
            "attempts": np.zeros(tp, dtype=uint32),
            "mobility": np.ones(tp, dtype=uint16) * self.dsb_bin_id,
        }

        ### TRAJECTORIES
        self.trajectories: dict[str, NDArray] = {
            "n_bp_associated": np.zeros(tp, dtype=int16),
            "n_bp_heterologous": np.zeros(tp, dtype=int16),
            "n_bp_homologous": np.zeros(tp, dtype=int16),
            "n_fragments": np.zeros(tp, dtype=int16),
            "n_dloops": np.zeros(tp, dtype=int16),
            "n_heterologous_dloops": np.zeros(tp, dtype=int16),
            "n_homologous_dloops": np.zeros(tp, dtype=int16),
            "n_bp_dloops": np.zeros(tp, dtype=int16),
            "n_bp_heterologous_dloops": np.zeros(tp, dtype=int16),
            "n_bp_homologous_dloops": np.zeros(tp, dtype=int16),
        }

        for d in donors:
            self.trajectories[f"{d}_n_bp_associated"] = np.zeros(tp, dtype=int16)
            self.trajectories[f"{d}_n_dloops"] = np.zeros(tp, dtype=int16)
            self.trajectories[f"{d}_n_bp_dloops"] = np.zeros(tp, dtype=int16)
            self.trajectories[f"{d}_DLC"] = np.zeros(tp, dtype=float32)

        ### CONTACTS HEATMAPS
        self.bins_contacts: dict[str, NDArray] = {
            "all": np.zeros((tp // capture, len(bins)), dtype=uint16),
            "dloops": np.zeros((tp // capture, len(bins)), dtype=uint16),
        }

        ### RECOMBINATION
        self.t_recombination: int = -1
        self.recombination_donor: str = ""

        self.summary: dict[str, any] = {}

    def summarize(self) -> None:
        """Summarize the simulation records"""
        ### ACTIONS
        actions_summary: dict[str, any] = {
            "n_kon1": int(np.sum(self.actions["kon1"])),
            "n_koff1": int(np.sum(self.actions["koff1"])),
            "n_koff2": int(np.sum(self.actions["koff2"])),
            "n_dloops": int(np.sum(self.actions["dloop"])),
            "n_kext": int(np.sum(self.actions["kext"])),
            "n_attempts": int(np.sum(self.actions["attempts"])),
            "n_moves": len(np.where(np.diff(self.actions["mobility"]) != 0)[0]),
            "n_tp_proximal": len(
                np.where(self.actions["mobility"] == self.dsb_bin_id)[0]
            ),
            "n_tp_distal": len(
                np.where(self.actions["mobility"] != self.dsb_bin_id)[0]
            ),
        }

        final_trajectories: dict[str, any] = {}
        for k, v in self.trajectories.items():
            if self.t_recombination > -1:
                final_trajectories[k] = np.hstack(
                    [
                        np.cumsum(v[: self.t_recombination + 1]),
                        v[self.t_recombination + 1 :],
                    ]
                )
            else:
                final_trajectories[k] = np.cumsum(v)

        for d in self.donors:
            final_trajectories[f"{d}_DLC"] /= self.crosslink_density
            one_mask = np.where(final_trajectories[f"{d}_DLC"] > 1)[0]
            final_trajectories[f"{d}_DLC"][one_mask] = 1


        self.trajectories = final_trajectories

        ### TRAJECTORIES
        trajectories_summary: dict[str, any] = {}
        for d in self.donors:
            # donor-specific dloop stats
            ten_percent = np.where(
                self.trajectories[f"{d}_n_bp_associated"] >= 0.1 * self.filament_size
            )[0]
            ten_percent = int(ten_percent[0]) if ten_percent.any() else ""
            trajectories_summary[f"{d}_t_10percent_homology"] = ten_percent

            twenty_five_percent = np.where(
                self.trajectories[f"{d}_n_bp_associated"] >= 0.25 * self.filament_size
            )[0]
            twenty_five_percent = (
                int(twenty_five_percent[0]) if twenty_five_percent.any() else ""
            )
            trajectories_summary[f"{d}_t_25percent_homology"] = twenty_five_percent

            fifty_percent = np.where(
                self.trajectories[f"{d}_n_bp_associated"] >= 0.5 * self.filament_size
            )[0]
            fifty_percent = int(fifty_percent[0]) if fifty_percent.any() else ""
            trajectories_summary[f"{d}_t_50percent_homology"] = fifty_percent

            if self.trajectories[f"{d}_n_dloops"].any():
                dloops_idx = np.where(self.trajectories[f"{d}_n_dloops"] > 0)[0]
                avg_dloops_size = (
                    self.trajectories[f"{d}_n_bp_dloops"][dloops_idx]
                    / self.trajectories[f"{d}_n_dloops"][dloops_idx]
                )
                avg_dloops_size = float(np.mean(avg_dloops_size))

                trajectories_summary[f"{d}_avg_dloop_size"] = avg_dloops_size
                trajectories_summary[f"{d}_t_1st_dloop"] = int(dloops_idx[0])
                
            else:
                trajectories_summary[f"{d}_t_1st_dloop"] = ""
                trajectories_summary[f"{d}_avg_dloop_size"] = ""

        
        if self.trajectories["n_heterologous_dloops"].any():
            # general dloop stats
            heterologous_dloops_idx = np.where(
                self.trajectories["n_heterologous_dloops"] > 0
            )[0]
            avg_dloops_size = (
                self.trajectories["n_bp_heterologous_dloops"][heterologous_dloops_idx]
                / self.trajectories["n_heterologous_dloops"][heterologous_dloops_idx]
            )
            avg_dloops_size = float(np.mean(avg_dloops_size))
            trajectories_summary["avg_heterologous_dloop_size"] = avg_dloops_size
        else:
            trajectories_summary["avg_heterologous_dloop_size"] = ""

        if self.trajectories["n_homologous_dloops"].any():
            homologous_dloops_idx = np.where(
                self.trajectories["n_homologous_dloops"] > 0
            )[0]
            avg_dloops_size = (
                self.trajectories["n_bp_homologous_dloops"][homologous_dloops_idx]
                / self.trajectories["n_homologous_dloops"][homologous_dloops_idx]
            )
            avg_dloops_size = float(np.mean(avg_dloops_size))
            trajectories_summary["avg_homologous_dloop_size"] = avg_dloops_size
        else:
            trajectories_summary["avg_homologous_dloop_size"] = ""

        ### RECOMBINATION
        recombination_summary = {
            "t_recombination": (
                self.t_recombination if self.t_recombination != -1 else ""
            ),
            "recombination_donor": self.recombination_donor,
        }

        self.summary = {
            "actions": actions_summary,
            "trajectories": trajectories_summary,
            "recombination": recombination_summary,
        }

    def save_traj(self, path: str) -> None:
        """Save the trajectories"""

        # export matrices as npz file (compressed)
        args: dict[str, NDArray] = {k: v for k, v in self.actions.items()}
        args["bins_contacts"] = self.bins_contacts["all"]
        args["bins_contacts_dloops_only"] = self.bins_contacts["dloops"]

        args.update({k: v for k, v in self.trajectories.items()})
        np.savez_compressed(path, **args)

    def save_stat(self, path: str) -> None:
        """Save the summary statistics"""

        # export records as yaml file
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.summary, f, default_flow_style=False)


class Occupancy(object):
    """Occupancy class of the filament"""

    @classmethod
    def default(cls):
        """Default constructor"""
        return cls(n_tp=1, capture=1, flt_size=1, flt_name="")

    def __init__(self, n_tp: int, capture: int, flt_size: int, flt_name: str):
        self._n_timepoints: int = n_tp
        self._capture_every: int = capture
        self._filament_size: int = flt_size
        self._filament_name: str = flt_name

        self.mat: NDArray[uint8] = np.zeros((n_tp // capture, flt_size), dtype=uint8)

    def save(
        self, c_id: int, path: str, rad54mat: NDArray[uint8], rdh54mat: NDArray[uint8]
    ) -> None:
        """ " Save the occupancy matrix"""

        # save the occupancy matrix
        matrix = {
            "occupancy": self.mat,
            "rad54": rad54mat,
            "rdh54": rdh54mat,
            "filament_size": np.array([self._filament_size]),
            "filament_name": np.array([self._filament_name]),
            "cell_id": np.array([c_id]),
            "timepoints": np.array([self._n_timepoints]),
            "capture_every": np.array([self._capture_every]),
        }
        np.savez_compressed(path, **matrix)
