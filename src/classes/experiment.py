from dataclasses import dataclass
import numpy as np
import pandas as pd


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
    prob_detect: dict[str, list[float] | np.ndarray]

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
    mybatch = Batch()
    mybatch.set_from_file('../../../data/protocols/single_protocol.csv')

    print('Well done')
