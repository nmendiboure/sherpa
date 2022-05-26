from typing import Optional
from dataclasses import dataclass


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
    prob_detect = {}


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

