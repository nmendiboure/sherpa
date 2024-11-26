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

        self.trajectories: dict[str, NDArray] = {"n_associations": np.zeros(tp // capture, dtype=uint32),}
        for d in donors:
            self.trajectories[f"{d}_n_associations"] = np.zeros(tp // capture, dtype=uint32)
            self.trajectories[f"{d}_n_dloops"] = np.zeros(tp // capture, dtype=uint16)
            self.trajectories[f"{d}_s_dloops"] = np.zeros(tp // capture, dtype=uint16)
            self.trajectories[f"{d}_DLC"] = np.zeros(tp // capture, dtype=float64)

        self.bins_contacts: dict[str, NDArray] = {
            "all": np.zeros((tp // capture, len(bins)), dtype=uint32),
            "dloops": np.zeros((tp // capture, len(bins)), dtype=uint32),
        }

        self.t_recombination: int = -1
        self.recombination_location: str = ""
        self.recombination_donor: str = ""



    # def finalize_record(self) -> None:
    #     n_homologous_dloops = np.sum(np.sum(self.donors_dloops, axis=0))
    #     n_heterologous_dloops = self.record["n_dloops"] - n_homologous_dloops
    #
    #     avg_dloop_homologous_size = 0.
    #     avg_dloop_heterologous_size = 0.
    #
    #
    #     if n_homologous_count > 0:
    #         avg_homologous_size /= homologous_count
    #         self.record["dloops_homologous_average_size"] = round(float(avg_homologous_size), 3)
    #
    #     if heterologous_count > 0:
    #         avg_heterologous_size = avg_heterologous_size / heterologous_count
    #         self.record["dloops_heterologous_average_size"] = round(float(avg_heterologous_size), 3)


    # def save(self, out_dir: str) -> None:
    #     npz_path = join(out_dir, f"{self.filament_name}_track_traj_cell_{self.id}.npz")
    #     args = {
    #         "associations": self.asso,
    #         "dissociations": self.disso,
    #         "cumulative_associations": self.cumu_asso,
    #         "cumulative_dissociations": self.cumu_disso,
    #         "actions_attempts": self.actions_attempts,
    #         "actions_done": self.actions_done,
    #         "mobility": self.mobility,
    #         "donors_dloops": self.donors_dloops,
    #         "bins_contacts": self.bins_contacts,
    #         "bins_contacts_dloops_only": self.bins_contacts_dloops_only,
    #         "filament_size": np.array([self.filament_size]),
    #         "filament_name": np.array([self.filament_name]),
    #         "cell_id": np.array([self.id]),
    #         "timepoints": np.array([self.timepoints]),
    #         "capture_every": np.array([self.capture_every]),
    #         "bins": np.array(self.bins),
    #         "donors": np.array(self.donors),
    #     }
    #
    #     np.savez_compressed(npz_path, **args)
    #
    #     # export records as yaml file
    #     yaml_path = join(out_dir, f"{self.filament_name}_track_stats_cell_{self.id}.yaml")
    #     with open(yaml_path, "w") as f:
    #         yaml.dump(self.record, f, default_flow_style=False)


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
