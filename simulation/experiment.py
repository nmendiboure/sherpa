from dataclasses import dataclass
from typing import Tuple
import numpy as np
import pandas as pd
from typing import List


@dataclass
class Protocol(object):
    """
    This allows to initialize a simulation specific protocol. A protocol will contain
    all the parameters that a simulation needs to run properly.
    """

    #   seed : int, fix the seed for random draw, very useful for debug mode. Set as None if no seed
    #   num_time_step : int, number of timestep / iteration the simulation will go through.
    #   nb_cells : int, number of cell replicates (to generation a population)
    #   kon : float, probability of association for a micro-homology
    #   koff1 : float, probability of dissociation for a bound fragment
    #   koff2 : float, probability of disruption for a dloop / macro homology / zipped - fragment
    #          (actually all three represent the same thing)
    #   ke1 : float, probability of starting extension upon at a terminal dloop
    #   ke2 : float, probability of starting extension upon at an internal dloop
    #   nb_rad54 : int, number of rad54 to place on the filament
    #   nb_rdh54 : int, number of rdh54 to place on the filament
    #   mismatches : tuple(int, int), [0] number of maximum allowed mismatches per elongation / tethering
    #                                 [1] number of consecutive mismatches allowed per elongation / tethering
    #   crosslink_density : int, number of needed nucleotides to see dloops being formed

    seed: float | int | None
    num_time_step: int
    nb_cells: int
    kon: float | int
    koff1: float | int
    koff2: float | int
    ke1: float | int
    ke2: float | int
    nb_rad54: int
    nb_rdh54: int
    mismatches: Tuple[int, int]
    crosslink_density: int = 500


class Batch(object):
    """
    A batch contains multiple simulation protocols
    """
    def __init__(self, protocols: List[Protocol],
                 seed: int,
                 timepoints: int,
                 nb_cells: int,
                 crosslink_density: int):
        self.protocols: protocols
        self.seed = seed
        self.num_time_step = timepoints
        self.nb_cells = nb_cells
        self.crosslink_density = crosslink_density


@dataclass
class PopTimeSeries(object):
    """
    Population timeseries where cells individual trajectories are being aggregated in order to be compared with
    experimental data.
    """

    #   timepoints : int, number of timepoints in the simulation
    #   lengths : list, contains length of filaments
    #   prob_detect : int, probability to detect homology or dloop according to a given crosslink density
    timepoints: int
    lengths: list[str | int | float]
    prob_detect:  dict[str, list[float] | np.ndarray]

    def initialisation(self):
        for uid in self.lengths:
            self.prob_detect[uid] = np.zeros(self.timepoints)

    def to_pandas(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {'timepoint': np.tile(np.arange(self.timepoints, dtype=int), len(self.lengths)),
             'length': np.repeat(self.lengths, self.timepoints),
             'prob_detect': np.concatenate([self.prob_detect[f] for f in self.lengths])}
        )
        return df


class FilamentContactBins(object):
    def __init__(self,
                 timepoints: int,
                 bins: list | np.ndarray,
                 lengths: list | np.ndarray):
        self.timepoints = timepoints
        self.bins = bins
        self.lengths = lengths
        self.contacts: dict[str, np.ndarray] = {}

    def initialisation(self):
        for uid in self.lengths:
            self.contacts[uid] = np.zeros([self.timepoints, len(self.bins)], dtype=float)

    def to_pandas(self, fragment_uid) -> pd.DataFrame:
        df1 = pd.DataFrame(self.contacts[fragment_uid], columns=self.bins)
        return df1


class DloopContactBins(object):
    def __init__(self,
                 timepoints: int,
                 bins: list | np.ndarray,
                 lengths: list | np.ndarray,
                 cells: int):
        self.timepoints = timepoints
        self.bins = bins
        self.cells = cells
        self.lengths = lengths
        self.dloop_counter: dict[str, np.ndarray] = {}
        self.dloop_size: dict[str, dict[str, list]] = {}
        self.contacts: dict[str, np.ndarray] = {}

    def initialisation(self):
        for uid in self.lengths:
            self.dloop_counter[uid] = np.zeros((self.cells, len(self.bins)), dtype=int)
            self.dloop_size[uid] = {b: [] for b in self.bins}
            self.contacts[uid] = np.zeros([self.timepoints, len(self.bins)], dtype=float)

    def sum_bins_contacts(self, fragment_uid):
        dloop_per_bin = {}
        for ii_b, b in enumerate(self.bins):
            count = self.dloop_counter[fragment_uid][:, ii_b].sum()
            dloop_per_bin[b] = count
        df = pd.DataFrame(dloop_per_bin.items(), columns=['bins', 'contacts'])
        df['chromosomes'] = [this_bin.split('_')[0] for this_bin in df['bins']]
        return df

    def get_average_dloop_size_per_bin(self, fragment_uid):
        average_dloop_size_per_bin = {}
        for ii_b, b in enumerate(self.bins):
            if len(self.dloop_size[fragment_uid][b]) > 0:
                average_dloop_size_per_bin[b] = np.average(self.dloop_size[fragment_uid][b])
        df = pd.DataFrame(average_dloop_size_per_bin.items(), columns=['bins', 'average_size'])
        df['chromosomes'] = [this_bin.split('_')[0] for this_bin in df['bins']]
        return df

    def contacts_bins_to_pandas(self, fragment_uid):
        df1 = pd.DataFrame(self.contacts[fragment_uid], columns=self.bins)
        return df1


@dataclass
class BindingTimeSeries(object):
    timepoints: int
    lengths: list[str | int | float]
    bound: dict[str, list[float] | np.ndarray]
    heterologies: dict[str, list[float] | np.ndarray]
    homologies: dict[str, list[float] | np.ndarray]

    def to_pandas(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {'timepoint': np.tile(np.arange(self.timepoints, dtype=int), len(self.lengths)),
             'length': np.repeat(self.lengths, self.timepoints),
             'bound': np.concatenate([self.bound[f] for f in self.lengths]),
             'heterologies': np.concatenate([self.heterologies[f] for f in self.lengths]),
             'homologies': np.concatenate([self.homologies[f] for f in self.lengths])}
        )
        return df


if __name__ == '__main__':
    print('Well done')
