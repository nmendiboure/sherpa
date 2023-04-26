import numpy as np
from typing import Dict

from cosmohs.cython.utils import cy_varange

from classes.filament import Filament
from classes.fragment import Fragment


class OccupancyRAD51(object):
    """
    Class representing RAD51 protein occupancy and microhomology binding on a DNA filament.

    Attributes
    ----------
    fragments : Dict[int, Fragment]
        Dictionary containing Fragment objects with their unique identifiers as keys.
    """
    def __init__(self):
        self.fragments: Dict[int: Fragment] = {}

    def deepcopy(self):
        """
        Create a deep copy of the OccupancyRAD51 object.

        Returns
        -------
        OccupancyRAD51
            A deep copy of the OccupancyRAD51 object.
        """
        copy_object = OccupancyRAD51()
        copy_object.fragments = {}
        for uid, fragment in self.fragments.items():
            copy_object.fragments[uid] = fragment.deepcopy()
        return copy_object

    def find_occupancies(
            self,
            filament: Filament,
            rad54_occupancies: set,
            microhomology_size: int = 8
    ) -> set:
        """
        Identify the free sites on the filament for microhomology binding.

        Parameters
        ----------
        filament : Filament
            The current invading filament, e.g. LY.
        rad54_occupancies : set
            A Set containing positions of RAD54 and RDH54 proteins placed on the filament.
        microhomology_size : int, optional
            The size of microhomologies (default is 8).

        Returns
        -------
        set
            Set of indices for free sites on the filament, not already bound to something.
        """

        #   start + n = end
        n = microhomology_size - 1
        #   Minimum space between two MHs
        s = 3
        #   Get all possible sites of microhomology
        indices = set(np.arange(filament.length - n))
        rm = set()

        #   Get al occupied sites, in the for of list[fragment_positions]
        #   For each fragment positions, take into account the n positions before the first one
        #   For each fragment positions, take into account the n positions after the last one
        occupied_pos = set()
        first_fragments_pos: np.ndarray[np.int_t] = np.empty(len(self.fragments), dtype=int)
        last_fragments_pos: np.ndarray = np.empty(len(self.fragments), dtype=int)
        for i, fragment in enumerate(self.fragments.values()):
            positions = fragment.positions
            occupied_pos.update(positions)
            first_fragments_pos[i] = positions[0]
            last_fragments_pos[i] = positions[-1]

        #   Compute all the position either already occupied either that can not be occupied because to close to a
        #   microhomology (risk of overlapping)
        if len(occupied_pos) > 0:
            rm1 = occupied_pos
            rm2 = set(cy_varange(first_fragments_pos, n + s))
            rm3 = set(cy_varange(last_fragments_pos, n + s))
            rm.update(rm1)
            rm.update(rm2)
            rm.update(rm3)

        rm4 = rad54_occupancies
        rm.update(rm4)
        new_indices = indices - rm
        return new_indices

    def get_contact_bins(self):
        """
        Count the number of contacts for each donor bin.

        Returns
        -------
        dict
            Dictionary containing donor bins as keys and the number of contacts as values.
        """
        bins = {}
        for fragment in self.fragments.values():
            if fragment.donor_bin not in bins:
                bins[fragment.donor_bin] = 1
            else:
                bins[fragment.donor_bin] += 1
        return bins

    def get_binding_stats(
            self,
            expected_donor_pos: list | np.ndarray,
            expected_donor_bins: list | np.ndarray
    ):
        """
        Calculate the number of bound, heterologous, and homologous nucleotides.

        Parameters
        ----------
        expected_donor_pos : list | np.ndarray
            List or numpy array of expected donor positions.
        expected_donor_bins : list | np.ndarray
            List or numpy array of expected donor bins.

        Returns
        -------
        tuple
            A tuple containing the number of bound, heterologous, and homologous nucleotides.
        """
        bounds = 0
        homologies = 0
        for fragment in self.fragments.values():
            bounds += fragment.size
            if fragment.donor_bin in expected_donor_bins:
                if fragment.donor_locations[0] in expected_donor_pos:
                    homologies += fragment.size
        heterologies = bounds - homologies
        return bounds, heterologies, homologies
