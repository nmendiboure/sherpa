from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd


@dataclass
class Protocol(object):
    mode: str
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
    tethering: Optional[int] = 4
    sw: Optional[int] = 200
    crosslink_density = 500


@dataclass
class SummaryStats(object):
    first_time: dict[str, list[float] | np.ndarray]
    twoh_time: dict[str, list[float] | np.ndarray]


@dataclass
class PopTimeSeries(object):
    timepoints: int
    lengths: list[str | int | float]
    prob_detect_all:  dict[str, list[float] | np.ndarray]
    prob_detect_zip:  dict[str, list[float] | np.ndarray]

    def to_pandas(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {'timepoint': np.tile(np.arange(self.timepoints, dtype=int), len(self.lengths)),
             'length': np.repeat(self.lengths, self.timepoints),
             'prob_detect_all': np.concatenate([self.prob_detect_all[f] for f in self.lengths]),
             'prob_detect_zip': np.concatenate([self.prob_detect_zip[f] for f in self.lengths])}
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


@dataclass
class BindingTimeSeries(object):
    timepoints: int
    lengths: list[str | int | float]
    bound: dict[str, list[float] | np.ndarray]
    heterologies: dict[str, list[float] | np.ndarray]

    def to_pandas(self) -> pd.DataFrame:
        df = pd.DataFrame(
            {'timepoint': np.tile(np.arange(self.timepoints, dtype=int), len(self.lengths)),
             'length': np.repeat(self.lengths, self.timepoints),
             'bound': np.concatenate([self.bound[f] for f in self.lengths]),
             'heterologies': np.concatenate([self.heterologies[f] for f in self.lengths])}
        )

        return df


@dataclass
class Occupancies(object):
    bp: np.ndarray
    bound: np.ndarray
    id: np.ndarray
    invaded: np.ndarray


if __name__ == '__main__':
    print('Well done')
