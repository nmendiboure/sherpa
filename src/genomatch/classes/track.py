import numpy as np
from numpy.typing import NDArray
from numpy import float64, uint64, uint32, uint16, uint8
from os.path import join
import yaml


class SingleTrack(object):
    
    def __init__(
            self,
            cell_id: int,
            fil_name: str,
            fil_size: int,
            tp: int,
            capture: int,
            bins: list[str],
            donors: list[str]
    ) -> None:

        self.id: int = cell_id
        self.filament_name: str = fil_name
        self.filament_size: int = fil_size
        self.timepoints: int = tp
        self.capture_every: int = capture
        self.bins: list[str] = bins
        self.donors: list[str] = donors

        ### ACTIONS
        self.actions: dict[str, NDArray] = {
            "kon1": np.zeros(tp, dtype=uint32),
            "koff1": np.zeros(tp, dtype=uint16),
            "koff2": np.zeros(tp, dtype=uint16),
            "kext": np.zeros(tp, dtype=uint16),
            "dloop": np.zeros(tp, dtype=uint16),
            "attempts": np.zeros(tp, dtype=uint16),
            "success": np.zeros(tp, dtype=uint16),
            "mobility": np.zeros(tp, dtype=uint8),
        }

        ### TRAJECTORIES
        self.trajectories: dict[str, NDArray] = {
            "n_bp_associated": np.zeros(tp, dtype=uint32),
            "n_bp_heterologous": np.zeros(tp, dtype=uint32),
            "n_bp_homologous": np.zeros(tp, dtype=uint32),
            "n_fragments": np.zeros(tp, dtype=uint32),
            "n_dloops": np.zeros(tp, dtype=uint16),
            "n_heterologous_dloops": np.zeros(tp, dtype=uint16),
            "n_homologous_dloops": np.zeros(tp, dtype=uint16),
            "n_bp_dloops": np.zeros(tp, dtype=uint16),
            "n_bp_heterologous_dloops": np.zeros(tp, dtype=uint16),
            "n_bp_homologous_dloops": np.zeros(tp, dtype=uint16),
        }

        for d in donors:
            self.trajectories[f"{d}_n_bp_associated"] = np.zeros(tp, dtype=uint32)
            self.trajectories[f"{d}_n_dloops"] = np.zeros(tp, dtype=uint16)
            self.trajectories[f"{d}_n_bp_dloops"] = np.zeros(tp, dtype=uint16)
            self.trajectories[f"{d}_DLC"] = np.zeros(tp, dtype=float64)

        ### CONTACTS HEATMAPS
        self.bins_contacts: dict[str, NDArray] = {
            "all": np.zeros((tp // capture, len(bins)), dtype=uint32),
            "dloops": np.zeros((tp // capture, len(bins)), dtype=uint32),
        }

        ### RECOMBINATION
        self.t_recombination: int = -1
        self.recombination_location: str = ""
        self.recombination_donor: str = ""

        self.summary: dict[str, any] = {}

    def update_traj_matrix(self, t) -> None:
        if t == 0:
            return

        for k, v in self.trajectories.items():
            v[t] = v[t - 1]


    def summarize(self) -> None:
        ### ACTIONS
        actions_summary: dict[str, any] = {
            "n_kon1": int(np.sum(self.actions["kon1"])),
            "n_koff1": int(np.sum(self.actions["koff1"])),
            "n_koff2": int(np.sum(self.actions["koff2"])),
            "n_dloops": int(np.sum(self.actions["dloop"])),
            "n_kext": int(np.sum(self.actions["kext"])),
            "n_attempts": int(np.sum(self.actions["attempts"])),
            "n_success": int(np.sum(self.actions["success"])),
            "n_proximal": int(len(np.where(self.actions["mobility"] == 1)[0])),
            "n_distal": int(len(np.where(self.actions["mobility"] == 2)[0])),
        }

        ### TRAJECTORIES
        trajectories_summary: dict[str, any] = {}
        for d in self.donors:
            ten_percent = np.where(self.trajectories[f"{d}_n_bp_associated"] >= 0.1 * self.filament_size)[0]
            ten_percent = int(ten_percent[0]) if ten_percent.any() else ""
            trajectories_summary[f"{d}_t_10percent_homology"] = ten_percent

            twenty_five_percent = np.where(self.trajectories[f"{d}_n_bp_associated"] >= 0.25 * self.filament_size)[0]
            twenty_five_percent = int(twenty_five_percent[0]) if twenty_five_percent.any() else ""
            trajectories_summary[f"{d}_t_25percent_homology"] = twenty_five_percent

            fifty_percent = np.where(self.trajectories[f"{d}_n_bp_associated"] >= 0.5 * self.filament_size)[0]
            fifty_percent = int(fifty_percent[0]) if fifty_percent.any() else ""
            trajectories_summary[f"{d}_t_50percent_homology"] = fifty_percent


        if self.trajectories["n_heterologous_dloops"].any():
            # general dloop stats
            heterologous_dloops_idx = np.where(self.trajectories["n_heterologous_dloops"] > 0)[0]
            avg_dloops_size = (self.trajectories["n_bp_heterologous_dloops"][heterologous_dloops_idx] /
                               self.trajectories["n_heterologous_dloops"][heterologous_dloops_idx])
            avg_dloops_size = float(np.mean(avg_dloops_size))
            trajectories_summary["avg_heterologous_dloop_size"] = avg_dloops_size
        else:
            trajectories_summary["avg_heterologous_dloop_size"] = ""

        if self.trajectories["n_homologous_dloops"].any():
            homologous_dloops_idx = np.where(self.trajectories["n_homologous_dloops"] > 0)[0]
            avg_dloops_size = (self.trajectories["n_bp_homologous_dloops"][homologous_dloops_idx] /
                               self.trajectories["n_homologous_dloops"][homologous_dloops_idx])
            avg_dloops_size = float(np.mean(avg_dloops_size))
            trajectories_summary["avg_homologous_dloop_size"] = avg_dloops_size
        else:
            trajectories_summary["avg_homologous_dloop_size"] = ""

        # donor-specific dloop stats
        for d in self.donors:
            if self.trajectories[f"{d}_n_dloops"].any():
                dloops_idx = np.where(self.trajectories[f"{d}_n_dloops"] > 0)[0]
                avg_dloops_size = self.trajectories[f"{d}_n_bp_dloops"][dloops_idx] / self.trajectories[f"{d}_n_dloops"][dloops_idx]
                avg_dloops_size = float(np.mean(avg_dloops_size))

                trajectories_summary[f"{d}_avg_dloop_size"] = avg_dloops_size
                trajectories_summary[f"{d}_t_1st_dloop"] = int(dloops_idx[0])

            else:
                trajectories_summary[f"{d}_t_1st_dloop"] = ""
                trajectories_summary[f"{d}_avg_dloop_size"] = ""

        ### RECOMBINATION
        recombination_summary = {
            "t_recombination": self.t_recombination if self.t_recombination != -1 else "",
            "recombination_location": self.recombination_location,
            "recombination_donor": self.recombination_donor,
        }

        self.summary = {
            "actions": actions_summary,
            "trajectories": trajectories_summary,
            "recombination": recombination_summary,
        }


    def save(self, out_dir: str) -> None:
        # export matrices as npz file (compressed)
        npz_path = join(out_dir, f"{self.filament_name}_track_traj_cell_{self.id}.npz")
        args: dict[str, NDArray] = {k: v for k, v in self.actions.items()}
        args.update({
            "cumu_kon1": np.cumsum(self.actions["kon1"]),
            "cumu_koff1": np.cumsum(self.actions["koff1"]),
            "cumu_koff2": np.cumsum(self.actions["koff2"]),
            "cumu_kext": np.cumsum(self.actions["kext"]),
            "cumu_dloop": np.cumsum(self.actions["dloop"]),
            "cumu_attempts": np.cumsum(self.actions["attempts"]),
            "cumu_success": np.cumsum(self.actions["success"]),
        })

        args["bins_contacts"] = self.bins_contacts["all"]
        args["bins_contacts_dloops_only"] = self.bins_contacts["dloops"]
        args.update({
            "filament_size": np.array([self.filament_size]),
            "filament_name": np.array([self.filament_name]),
            "cell_id": np.array([self.id]),
            "timepoints": np.array([self.timepoints]),
            "capture_every": np.array([self.capture_every]),
            "bins": np.array(self.bins),
            "donors": np.array(self.donors),
        })

        args.update({k: v for k, v in self.trajectories.items()})
        np.savez_compressed(npz_path, **args)

        # export records as yaml file
        yaml_path = join(out_dir, f"{self.filament_name}_track_stats_cell_{self.id}.yaml")
        with open(yaml_path, "w") as f:
            yaml.dump(self.summary, f, default_flow_style=False)



class Occupancy(object):
    @classmethod
    def default(cls):
        return cls(n_tp=1, capture=1, flt_size=1, flt_name="")

    def __init__(
            self,
            n_tp: int,
            capture: int,
            flt_size: int,
            flt_name: str
    ):
        self._n_timepoints: int = n_tp
        self._capture_every: int = capture
        self._filament_size: int = flt_size
        self._filament_name: str = flt_name

        self.mat: NDArray[uint64] = np.zeros((n_tp // capture, flt_size), dtype=uint64)

    def save(self, c_id: int, records_dir: str, rad54mat: NDArray[uint64], rdh54mat: NDArray[uint64]) -> None:
        # save the occupancy matrix
        npz_name: str = f"{self._filament_name}_occupancy_matrix_cell_{c_id}.npz"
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
        npz_path = join(records_dir, npz_name)
        np.savez_compressed(npz_path, **matrix)
