import numpy as np
import pandas as pd

from typing import List, Optional, Tuple


class Timeseries(object):

    @classmethod
    def default(cls):
        return cls(n_tp=1, ts=1, n_cells=1, size=1, donors_names=[], bins_names=[])

    def __init__(self, n_tp: int, ts: int, n_cells: int, size: int, donors_names: List[str], bins_names: List[str]):
        self.__n_timepoints: int = n_tp
        self.__timestep_capture: int = ts
        self.__n_cells: int = n_cells
        self.__filament_size: int = size
        self.__donors_names: List[str] = donors_names
        self.__bins_names: List[str] = bins_names

        self.__binding_matrix: np.ndarray = np.zeros(
            (self.__n_cells, self.__n_timepoints // self.__timestep_capture), dtype=int)
        self.__heterologies_matrix: np.ndarray = np.zeros(
            (self.__n_cells, self.__n_timepoints // self.__timestep_capture), dtype=int)
        self.__homologies_matrix: np.ndarray = np.zeros(
            (self.__n_cells, self.__n_timepoints // self.__timestep_capture), dtype=int)
        self.__population_timeseries: np.ndarray = np.zeros(
            (len(self.__donors_names), self.__n_timepoints // self.__timestep_capture), dtype=int)
        self.__occupancy_states: np.ndarray = np.zeros(
            (self.__n_timepoints // self.__timestep_capture, self.__filament_size), dtype=int)
        self.__bins_contacts_all: np.ndarray = np.zeros(
            (len(self.__bins_names), self.__n_timepoints // self.__timestep_capture), dtype=int)
        self.__bins_contacts_dloops: np.ndarray = np.zeros(
            (len(self.__bins_names), self.__n_timepoints // self.__timestep_capture), dtype=int)
        self.__dloop_sizes: np.ndarray = np.zeros(
            (self.__n_timepoints // self.__timestep_capture, len(self.__bins_names)), dtype=int)
        self.__dloop_count: np.ndarray = np.zeros(
            (self.__n_timepoints // self.__timestep_capture, len(self.__bins_names)), dtype=int)

    """
    #############################
    #### Properties getters #####
    #############################
    """

    @property
    def binding(self) -> np.ndarray:
        return self.__binding_matrix

    @property
    def heterologies(self) -> np.ndarray:
        return self.__heterologies_matrix

    @property
    def homologies(self) -> np.ndarray:
        return self.__homologies_matrix

    @property
    def poptimeseries(self) -> np.ndarray:
        return self.__population_timeseries

    @property
    def occupancy_state(self) -> np.ndarray:
        return self.__occupancy_states

    @property
    def bins_contacts_all(self) -> np.ndarray:
        return self.__bins_contacts_all

    @property
    def bins_contacts_dloops(self) -> np.ndarray:
        return self.__bins_contacts_dloops

    @property
    def dloop_sizes(self) -> np.ndarray:
        return self.__dloop_sizes

    @property
    def dloop_count(self) -> np.ndarray:
        return self.__dloop_count

    """
    #############################
    ########## Methods ##########
    #############################
    """

    def reset_occupancy(self) -> None:
        self.__occupancy_states = np.zeros(
            (self.__n_timepoints // self.__timestep_capture, self.__filament_size), dtype=int)

