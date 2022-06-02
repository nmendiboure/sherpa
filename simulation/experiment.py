from typing import Optional, Any, Union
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
class ProbDetect(object):
    fragment_id: str
    prob: np.ndarray


@dataclass
class PopTimeSeries(object):
    probs_detect: list[ProbDetect]

    def __setstate__(self, state):
        self.__dict__ = state

    def __getattr__(self, item) -> Union[np.ndarray, list[float]]:
        for p in self.probs_detect:
            if item == p.fragment_id:
                return p.prob

        raise AttributeError(f"No fragment with id '{item}'")

    def __dir__(self) -> list[str]:
        return dir(Record) + self.prob_detect_ids

    @property
    def prob_detect_ids(self) -> list[str]:
        return [p.fragment_id for p in self.probs_detect]


@dataclass
class SummaryStats(object):
    first_time = {}
    twoh_time = {}


@dataclass
class BindingTimeSeries(object):
    bound = {}
    heterologies = {}


@dataclass
class Occupancies(object):
    bp = {}
    bound = {}
    id = {}


@dataclass
class Record(object):
    record_set: list[Any]


if __name__ == '__main__':

    _init = np.zeros([10])
    pop_time_series = PopTimeSeries([ProbDetect('L500', np.zeros([10])),
                                     ProbDetect('L1000', np.zeros([10])),
                                     ProbDetect('L2000', np.zeros([10]))])


    print('Well done')
