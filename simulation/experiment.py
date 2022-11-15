from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Protocol(object):
    """
    This allows to initialize a simulation specific protocol. A protocol will contain
    all the parameters that a simulation needs to run properly.
    """

    #   progressbar : bool, the choice to display or not a progressbar while the script is running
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
    #   mismatches : int, number of maximum allowed mismatches per elongation / tethering
    #   crosslink_density : int, number of needed nucleotides to see dloops being formed

    progressbar: bool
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
    mismatches: int | float
    crosslink_density: int = 500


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

    def to_pandas(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {'timepoint': np.tile(np.arange(self.timepoints, dtype=int), len(self.lengths)),
             'length': np.repeat(self.lengths, self.timepoints),
             'prob_detect': np.concatenate([self.prob_detect[f] for f in self.lengths])}
        )
        return df


@dataclass
class ContactBins(object):
    timepoints: int
    bins: list | np.ndarray
    lengths: list[str | int | float]
    contacts: dict[str, np.ndarray]

    def to_pandas(self, fragment_uid) -> pd.DataFrame:
        df = pd.DataFrame(self.contacts[fragment_uid], columns=self.bins)
        return df


class DLoopCapture(object):
    def __init__(self,
                 timepoints: int,
                 cells: int,
                 bins: list | np.ndarray):

        self.timepoints: int = timepoints
        self.cells: int = cells
        self.bins: list | np.ndarray = bins
        self.bins_counter_cells: np.ndarray = np.zeros((len(self.bins), self.cells), dtype=int)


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
