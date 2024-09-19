import numpy as np
from numpy.typing import NDArray
from numpy import int64, float64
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

        self.associations: NDArray[int64] = np.zeros(tp // capture, dtype=int64)
        self.heterologies: NDArray[int64] = np.zeros(tp // capture, dtype=int64)
        self.homologies: NDArray[int64] = np.zeros(tp // capture, dtype=int64)
        self.donors_dloops: NDArray[int64] = np.zeros((len(donors), tp // capture), dtype=float64)
        
        self.bins_contacts: NDArray[int64] = np.zeros((tp // capture, len(bins)), dtype=int64)
        self.bins_contacts_dloops_only: NDArray[int64] = np.zeros((tp // capture, len(bins)), dtype=int64)

        # TODO : find a way to records dloop information as matrix

        self.record: dict[str, any] = {
            "associations_count": 0,
            "associations_homologous_count": 0,
            "10%_homologous_timepoint": -1,
            "25%_homologous_timepoint": -1,
            "50%_homologous_timepoint": -1,
            "dloops_count": 0,
            "dloops_homologous_count": 0,
            "1st_dloop_timepoint": -1,
            "1st_dloop_homologous_timepoint": -1,
            "dloops_heterologous_average_size": 0.,
            "dloops_homologous_average_size": 0.,
            "koff1_disruptions_count": 0,
            "koff2_disruptions_count": 0,
            "recombination_trigger_timepoint": -1,
            "recombination_location": "",
            "recombination_donor": "",
        }
        
    def avg_dloops_sizes(self) -> None:
        homologous_count = self.record["dloops_homologous_count"]
        heterologous_count = self.record["dloops_count"] - homologous_count
        avg_homologous_size = self.record["dloops_homologous_average_size"]
        avg_heterologous_size = self.record["dloops_heterologous_average_size"]
        if homologous_count > 0:
            avg_homologous_size /= homologous_count
            self.record["dloops_homologous_average_size"] = round(float(avg_homologous_size), 3)

        if heterologous_count > 0:
            avg_heterologous_size = avg_heterologous_size / heterologous_count
            self.record["dloops_heterologous_average_size"] = round(float(avg_heterologous_size), 3)

    def save(self, out_dir: str) -> None:
        npz_path = join(out_dir, f"{self.filament_name}_track_traj_cell_{self.id}.npz")
        args = {
            "associations": self.associations,
            "heterologies": self.heterologies,
            "homologies": self.homologies,
            "donors_dloops": self.donors_dloops,
            "bins_contacts": self.bins_contacts,
            "bins_contacts_dloops_only": self.bins_contacts_dloops_only,
            "filament_size": np.array([self.filament_size]),
            "filament_name": np.array([self.filament_name]),
            "cell_id": np.array([self.id]),
            "timepoints": np.array([self.timepoints]),
            "capture_every": np.array([self.capture_every]),
            "bins": np.array(self.bins),
            "donors": np.array(self.donors),
        }

        np.savez_compressed(npz_path, **args)

        # export records as yaml file
        yaml_path = join(out_dir, f"{self.filament_name}_track_stats_cell_{self.id}.yaml")
        with open(yaml_path, "w") as f:
            yaml.dump(self.record, f, default_flow_style=False)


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

        self.mat: NDArray[int64] = np.zeros((n_tp // capture, flt_size), dtype=int64)

    def save(self, c_id: int, records_dir: str, rad54mat: NDArray[int64], rdh54mat: NDArray[int64]) -> None:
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
