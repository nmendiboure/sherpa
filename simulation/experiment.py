from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Protocol(object):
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
    crosslink_density = 500


@dataclass
class PopTimeSeries(object):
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
