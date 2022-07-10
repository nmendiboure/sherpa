from typing import Optional, Union
from dataclasses import dataclass

import numpy as np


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
class PopTimeSeries(object):
    prob_detect_all: dict[str, Union[list[float], np.ndarray]]
    prob_detect_zip: dict[str, Union[list[float], np.ndarray]]

@dataclass
class SummaryStats(object):
    first_time: dict[str, Union[list[float], np.ndarray]]
    twoh_time: dict[str, Union[list[float], np.ndarray]]


@dataclass
class BindingTimeSeries(object):
    bound: dict[str, Union[list[float], np.ndarray]]
    heterologies: dict[str, Union[list[float], np.ndarray]]


@dataclass
class Occupancies(object):
    bp: Union[list[float], np.ndarray]
    bound: Union[list[float], np.ndarray]
    id: Union[list[float], np.ndarray]
    invaded: Union[list[float], np.ndarray]


if __name__ == '__main__':
    _init = np.zeros([10])
    pop_time_series = PopTimeSeries({'L500': np.zeros([10]), 'L1000': np.zeros([10]), 'L2000': np.zeros([10])})

    print('Well done')
