import random
import numpy as np
from typing import Dict

from utils.tools import varange
from classes.dloop import Dloop


class OccupancyRAD54(object):
    """
    Class representing RAD54 protein occupancy on a DNA filament.

    Attributes
    ----------
    nb_rad54 : int
        Number of RAD54 proteins to place on the filament.
    footprint : int
        Footprint size of the proteins on the filament.
    tolerance : int
        Tolerance of mismatches allowed inside a rad54.
        Generally, in the form of 1 mismatch allowed avery n nts
    positions : np.ndarray
        Numpy array of protein positions on the filament.
    occupancies : set
        A set of filament positions where microhomology cannot bound because of the position of RAD54.
    dloops : Dict[int, Dloop]
        Dictionary containing Dloop objects with their unique identifiers as keys.
    """
    def __init__(
            self,
            nb_rad54: int,
            footprint: int,
            tolerance: int
    ):

        self.nb_rad54 = nb_rad54
        if footprint == 0:
            footprint = 1
        self.footprint = footprint
        if footprint <= tolerance:
            tolerance = 1
        self.tolerance = tolerance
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
            footprint=self.footprint,
            tolerance=self.tolerance)

        copy_object.positions = np.array(self.positions, copy=True)
        copy_object.occupancies = self.occupancies.copy()
        copy_object.dloops = {}
        for uid, dlp in self.dloops.items():
            copy_object.dloops[uid] = dlp.deepcopy()
        return copy_object

    def placement(self, sequence_length: int, microhomology_size: int):
        """
        Randomly place RAD54 proteins on the filament.

        Parameters
        ----------
        sequence_length : int
            Length of the filament's sequence.
        microhomology_size : int
            Microhomology size.
        """

        positions = np.zeros((self.nb_rad54, self.footprint), dtype=int)
        current_rad54 = 0  # -1 to account for forced RAD54 placement
        occupied_positions = set()

        # Force placement of a RAD54 at the 3' end of the filament
        rad54_positions = np.arange(sequence_length - self.footprint, sequence_length)
        positions[current_rad54] = rad54_positions
        occupied_positions.update(rad54_positions)
        current_rad54 += 1

        while current_rad54 < self.nb_rad54:
            start_index = random.randint(0, sequence_length - self.footprint)
            end_index = start_index + self.footprint
            new_positions = np.arange(start_index, end_index)
            if not occupied_positions.intersection(new_positions):
                positions[current_rad54] = new_positions
                occupied_positions.update(new_positions)
                current_rad54 += 1

        self.positions = positions[np.argsort(positions[:, 0])]
        self.occupancies = set(varange(positions.ravel(), microhomology_size - 1))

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
