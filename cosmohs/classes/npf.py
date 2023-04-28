import numpy as np
import random
from typing import Dict

from cosmohs.cython.utils import cy_varange
from classes.filament import Filament
from classes.fragment import Fragment
from classes.dloop import Dloop


class OccupanciesNPF(object):
    """
    Class representing RAD51, RAD54 and RDH54 protein occupancy and microhomology binding on a DNA filament.

    Attributes
    ----------
    fragments : Dict[int, Fragment]
        Dictionary containing Fragment objects with their unique identifiers as keys.
    dloops : Dict[int, Dloop]
        Dictionary containing Dloop objects with their unique identifiers as keys.
    rad54_uid : Dict[int, str]
        Dictionary with protein positions as keys and their types (RAD51, RAD54 or RDH54) as values.
    rad54_positions : np.ndarray
        Numpy array of protein positions on the filament.
    nb_rad54 : int
        Number of RAD54 proteins to place on the filament.
    nb_rdh54 : int
        Number of RDH54 proteins to place on the filament.
    rad54_footprint : int
        Footprint size of the proteins on the filament.
    rad54_tolerance : int
        Tolerance for protein positioning, ensuring they don't overlap.
    """
    def __init__(
            self,
            nb_rad54: int = 0,
            nb_rdh54: int = 0,
            rad54_footprint: int = 0,
            rad54_tolerance: int = 0):

        self.fragments: Dict[int: Fragment] = {}

        self.dloops: Dict[int: Dloop] = {}
        self.nb_rad54 = nb_rad54
        self.nb_rdh54 = nb_rdh54
        self.rad54_uid: Dict[int: str] = {}
        self.rad54_positions: np.ndarray = np.array([], dtype=int)
        if rad54_footprint == 0:
            rad54_footprint = 1
        self.rad54_footprint = rad54_footprint
        if rad54_footprint <= rad54_tolerance:
            rad54_tolerance = 1
        self.rad54_tolerance = rad54_tolerance
