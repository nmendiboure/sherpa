import random

import numpy as np
from typing import Dict

from cosmohs.cython.utils import cy_varange
from classes.dloop import Dloop


class OccupancyRAD54(object):
    """
    Class representing RAD54 and RDH54 protein occupancy on a DNA filament.

    Attributes
    ----------
    nb_rad54 : int
        Number of RAD54 proteins to place on the filament.
    nb_rdh54 : int
        Number of RDH54 proteins to place on the filament.
    footprint : int
        Footprint size of the proteins on the filament.
    tolerance : int
        Tolerance for protein positioning, ensuring they don't overlap.
    uid : Dict[int, str]
        Dictionary with protein positions as keys and their types (RAD54 or RDH54) as values.
    positions : np.ndarray
        Numpy array of protein positions on the filament.
    occupancies : set
        A set of filament positions with protein occupancy.
    dloops : Dict[int, Dloop]
        Dictionary containing Dloop objects with their unique identifiers as keys.
    """
    def __init__(
            self,
            nb_rad54: int,
            nb_rdh54: int,
            footprint: int,
            tolerance: int):

        self.nb_rad54 = nb_rad54
        self.nb_rdh54 = nb_rdh54
        if footprint == 0:
            footprint = 1
        self.footprint = footprint
        if footprint <= tolerance:
            tolerance = 1
        self.tolerance = tolerance
        self.uid: Dict[int: str] = {}
        self.positions: np.ndarray = np.array([], dtype=int)
        self.occupancies: set = set()
        self.dloops: Dict[int: Dloop] = {}

    def deepcopy(self):
        """
        Create a deep copy of the OccupancyRAD54 object.

        Returns
        -------
        OccupancyRAD54
            A deep copy of the OccupancyRAD54 object.
        """
        copy_object = OccupancyRAD54(
            nb_rad54=self.nb_rad54,
            nb_rdh54=self.nb_rdh54,
            footprint=self.footprint,
            tolerance=self.tolerance)

        copy_object.uid = {k: v for k, v in self.uid.items()}
        copy_object.positions = np.array(self.positions, copy=True)
        copy_object.occupancies = self.occupancies.copy()
        copy_object.dloops = {}
        for uid, dlp in self.dloops.items():
            copy_object.dloops[uid] = dlp.deepcopy()
        return copy_object

    def placement(
            self,
            sequence_length: int,
            endpoint: bool = True
    ):
        """
        Randomly place RAD54 and RDH54 proteins on the filament.

        Parameters
        ----------
        sequence_length : int
            Length of the filament's sequence.
        endpoint : bool, optional
            Whether to force placement of a RAD54 at the 3' end of the filament (default is True).
        """

        indices = np.arange(sequence_length)
        positions = set()
        to_place = self.nb_rad54 + self.nb_rdh54

        if endpoint:
            positions.update(list(range(sequence_length - self.footprint, sequence_length)))
            to_place -= 1

        while to_place > 0:
            start_index = random.randint(0, len(indices) - self.footprint)
            end_index = start_index + self.footprint
            if any(start_index <= pos < end_index for pos in positions):
                continue
            positions.update(list(range(start_index, end_index)))
            to_place -= 1

        positions = sorted(positions)
        positions_lists = [positions[i:i + self.footprint] for i in range(0, len(positions), self.footprint)]

        if endpoint:
            proteins_type = ['RAD54'] * (self.nb_rad54-1) + ['RDH54'] * self.nb_rdh54
            random.shuffle(proteins_type)
            proteins_type.append('RAD54')
        else:
            proteins_type = ['RAD54']*self.nb_rad54 + ['RDH54']*self.nb_rdh54
            random.shuffle(proteins_type)

        self.positions = np.array(positions_lists)
        self.uid = {pos[-1]: prot for (pos, prot) in zip(positions_lists, proteins_type)}

    def find_occupancies(self, microhomology_size: int):
        """
        Identify the occupied positions on the filament.

        Parameters
        ----------
        microhomology_size : int
            Microhomology size threshold.
        """
        n = microhomology_size - 1
        self.occupancies = set(cy_varange(self.positions.ravel(), n))

    def count_invaded_nts(self):
        """
        Count the number of invaded nucleotides.

        Returns
        -------
        int
            The total number of invaded nucleotides.
        """
        counter = 0
        for dloop in self.dloops.values():
            counter += dloop.size
        return counter

    def get_invaded_nts(self):
        """
        Get the positions of invaded nucleotides.

        Returns
        -------
        list
            A list containing the positions of invaded nucleotides.
        """
        invaded_pos = []
        if len(self.dloops) == 0:
            return invaded_pos
        for dloop in self.dloops.values():
            invaded_pos.append(np.arange(dloop.span[0], dloop.span[1] + 1))
        invaded_pos = np.concatenate(invaded_pos)
        return invaded_pos
