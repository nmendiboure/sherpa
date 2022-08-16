from typing import Optional, Union
from dataclasses import dataclass

import numpy as np
import pandas as pd


class Protocol(object):

    def __init__(self,
                 num_time_step: int,
                 nb_cells: int,
                 tethering: int,
                 search_window: int,
                 kon: float,
                 koff1: float,
                 koff2: Optional[float],
                 ke1: Optional[float],
                 ke2: Optional[float],
                 nb_rad54: Optional[int],
                 nb_rdh54: Optional[int]):
        """
        Constructor init method
        """
        self.num_time_step = num_time_step
        self.nb_cells = nb_cells
        self.tethering = tethering
        self.sw = search_window
        self.kon = kon
        self.koff1 = koff1
        self.koff2 = koff2
        self.ke1 = ke1
        self.ke2 = ke2
        self.nb_rad54 = nb_rad54
        self.nb_rdh54 = nb_rdh54
        self.crosslink_density = 500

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
             'prob_detect_zip': np.concatenate([self.prob_detect_zip[f] for f in self.lengths])})

        return df


@dataclass
class ContactBins(object):
    timepoints: int
    lengths: list[Union[str, int, float]]
    contacts: dict[str, np.ndarray]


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
             'heterologies': np.concatenate([self.heterologies[f] for f in self.lengths])})

        return df


@dataclass
class Occupancies(object):
    bp: Union[list[float], np.ndarray]
    bound: Union[list[float], np.ndarray]
    id: Union[list[float], np.ndarray]
    invaded: Union[list[float], np.ndarray]


if __name__ == '__main__':
    _init = np.zeros([10])
    pop_time_series = PopTimeSeries(prob_detect_all=
                                    {'L500': np.zeros([10]), 'L1000': np.zeros([10]), 'L2000': np.zeros([10])},
                                    prob_detect_zip=
                                    {'L500': np.zeros([10]), 'L1000': np.zeros([10]), 'L2000': np.zeros([10])})

    print('Well done')
