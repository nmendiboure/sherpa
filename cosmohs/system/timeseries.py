import numpy as np
from typing import List


class Timeseries(object):

    @classmethod
    def default(cls):
        return cls(n_tp=1, ts=1, n_cells=1, size=1, donors_names=[], bins_names=[])

    def __init__(self, n_tp: int, ts: int, n_cells: int, size: int, donors_names: List[str], bins_names: List[str]):
        self._n_timepoints: int = n_tp
        self._timestep_capture: int = ts
        self._n_cells: int = n_cells
        self._filament_size: int = size
        self._donors_names: List[str] = donors_names
        self._bins_names: List[str] = bins_names

        self._bindings_matrix: np.ndarray = np.zeros(
            (self._n_cells, self._n_timepoints // self._timestep_capture), dtype=int)
        self._heterologies_matrix: np.ndarray = np.zeros(
            (self._n_cells, self._n_timepoints // self._timestep_capture), dtype=int)
        self._homologies_matrix: np.ndarray = np.zeros(
            (self._n_cells, self._n_timepoints // self._timestep_capture), dtype=int)
        self._population_timeseries: np.ndarray = np.zeros(
            (len(self._donors_names), self._n_timepoints // self._timestep_capture), dtype=int)
        self._occupancy_states: np.ndarray = np.zeros(
            (self._n_timepoints // self._timestep_capture, self._filament_size), dtype=int)
        self._bins_contacts_all: np.ndarray = np.zeros(
            (len(self._bins_names), self._n_timepoints // self._timestep_capture), dtype=int)
        self._bins_contacts_dloops: np.ndarray = np.zeros(
            (len(self._bins_names), self._n_timepoints // self._timestep_capture), dtype=int)
        self._dloops_sizes: np.ndarray = np.zeros(
            (self._n_timepoints // self._timestep_capture, len(self._bins_names)), dtype=int)
        self._dloops_count: np.ndarray = np.zeros(
            (self._n_timepoints // self._timestep_capture, len(self._bins_names)), dtype=int)

    """
    #############################
    #### Properties getters #####
    #############################
    """

    @property
    def bindings(self) -> np.ndarray:
        return self._bindings_matrix

    @property
    def heterologies(self) -> np.ndarray:
        return self._heterologies_matrix

    @property
    def homologies(self) -> np.ndarray:
        return self._homologies_matrix

    @property
    def poptimeseries(self) -> np.ndarray:
        return self._population_timeseries

    @property
    def occupancy_state(self) -> np.ndarray:
        return self._occupancy_states

    @property
    def bins_contacts_all(self) -> np.ndarray:
        return self._bins_contacts_all

    @property
    def bins_contacts_dloops(self) -> np.ndarray:
        return self._bins_contacts_dloops

    @property
    def dloops_sizes(self) -> np.ndarray:
        return self._dloops_sizes

    @property
    def dloops_count(self) -> np.ndarray:
        return self._dloops_count
    
    """
    #############################
    #### Properties setters #####
    #############################
    """
    
    @bindings.setter
    def bindings(self, value: np.ndarray) -> None:
        self._bindings_matrix = value
        
    @heterologies.setter
    def heterologies(self, value: np.ndarray) -> None:
        self._heterologies_matrix = value
        
    @homologies.setter
    def homologies(self, value: np.ndarray) -> None:
        self._homologies_matrix = value
        
    @poptimeseries.setter
    def poptimeseries(self, value: np.ndarray) -> None:
        self._population_timeseries = value
        
    @occupancy_state.setter
    def occupancy_state(self, value: np.ndarray) -> None:
        self._occupancy_states = value
        
    @bins_contacts_all.setter
    def bins_contacts_all(self, value: np.ndarray) -> None:
        self._bins_contacts_all = value
        
    @bins_contacts_dloops.setter
    def bins_contacts_dloops(self, value: np.ndarray) -> None:
        self._bins_contacts_dloops = value
        
    @dloops_sizes.setter
    def dloops_sizes(self, value: np.ndarray) -> None:
        self._dloops_sizes = value
        
    @dloops_count.setter
    def dloops_count(self, value: np.ndarray) -> None:
        self._dloops_count = value

    """
    #############################
    ########## Methods ##########
    #############################
    """

    def reset_occupancy(self) -> None:
        self._occupancy_states = np.zeros(
            (self._n_timepoints // self._timestep_capture, self._filament_size), dtype=int)

    def save(self, attr: str, path: str, **kwargs) -> None:
        if not hasattr(self, attr):
            raise AttributeError(f"Timeseries object has no attribute {attr}")

        np.savez_compressed(path, getattr(self, attr), **kwargs)



