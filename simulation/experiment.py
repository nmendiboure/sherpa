from typing import Union, Any
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Protocol(object):
    mode: str
    progressbar: bool
    seed: Any
    num_time_step: int
    nb_cells: int
    tethering: int
    sw: int
    kon: Union[float, int]
    koff1: Union[float, int]
    koff2: Union[float, int]
    ke1: Union[float, int]
    ke2: Union[float, int]
    nb_rad54: int
    nb_rdh54: int
    crosslink_density = 500


@dataclass
class SummaryStats(object):
    first_time: dict[str, Union[list[float], np.ndarray]]
    twoh_time: dict[str, Union[list[float], np.ndarray]]


@dataclass
class PopTimeSeries(object):
    timepoints: int
    lengths: list[Union[str, int, float]]
    prob_detect_all: dict[str, Union[list[float], np.ndarray]]
    prob_detect_zip: dict[str, Union[list[float], np.ndarray]]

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
    bins: Union[list, np.ndarray]
    lengths: list[Union[str, int, float]]
    contacts: dict[str, np.ndarray]

    def to_pandas(self, fragment_uid) -> pd.DataFrame:
        df = pd.DataFrame(self.contacts[fragment_uid], columns=self.bins)
        return df


@dataclass
class BindingTimeSeries(object):
    timepoints: int
    lengths: list[Union[str, int, float]]
    bound: dict[str, Union[list[float], np.ndarray]]
    heterologies: dict[str, Union[list[float], np.ndarray]]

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
