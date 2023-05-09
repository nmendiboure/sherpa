import numpy as np
import random
from typing import Dict

from utils.tools import varange
from classes.fragment import Fragment
from classes.dloop import Dloop
from classes.donor import Donor
from system.global_vars import GlobalVars
from system.experiment import FilamentRecordStats


class OccupancyNPF(object):
    """
    _____________________________
    NPF : Nucleo Protein Filament
    _____________________________

    Class representing RAD51, RAD54 protein occupancy and microhomology binding on a DNA filament.

    Attributes
    ----------
    fragments : Dict[int, Fragment]
        Dictionary containing Fragment objects with their unique identifiers as keys.
    dloops : Dict[int, Dloop]
        Dictionary containing Dloop objects with their unique identifiers as keys.
    length: int
        length of the filament (in bp)
    nb_rad54 : int
        Number of RAD54 proteins to place on the filament.
    nb_rdh54 : int
        Number of RDH54 proteins to place on the filament.
    rad54_positions : np.ndarray
        Numpy array of RAD54 protein positions on the filament.
    rad54_positions : np.ndarray
        Numpy array of RDH54 protein positions on the filament.
    rad54_rdh54_positions: np.ndarray
        Numpy array of RAD54 and RDH54 protein positions on the filament, in ascending order.
    forbidden_sites: set
        contains positions of newly placed rad54, and around them
        where microhomologies cannot bound (it prevents from overlapping).
    rad54_footprint : int
        Footprint size of the proteins on the filament.
    rad54_tolerance : int
        Tolerance of mismatches allowed inside a rad54.
        Generally, in the form of 1 mismatch allowed avery n nts
    """
    def __init__(
            self,
            length: int,
            micro_size: int,
            nb_rad54: int,
            nb_rdh54: int,
            rad54_footprint: int = 0,
            rad54_tolerance: int = 0
    ):

        self.fragments: Dict[int: Fragment] = {}
        self.dloops: Dict[int: Dloop] = {}
        self.length: int = length
        self.microhomology_size: int = micro_size
        self.occupancy_state: np.ndarray = np.zeros(length, dtype=int)
        self.records: FilamentRecordStats = FilamentRecordStats()
        self.nb_rad54: int = nb_rad54
        self.nb_rdh54: int = nb_rdh54
        self.rad54_rdh54_positions: np.ndarray = np.array([], dtype=int)
        self.rad54_positions: np.ndarray = np.array([], dtype=int)
        self.rdh54_positions: np.ndarray = np.array([], dtype=int)
        self.forbidden_sites: set = set()
        if rad54_footprint == 0:
            rad54_footprint = 1
        self.rad54_footprint = rad54_footprint
        if rad54_footprint <= rad54_tolerance:
            rad54_tolerance = 1
        self.rad54_tolerance = rad54_tolerance

        self.global_vars = GlobalVars()

    def deepcopy(self):
        """
        Create a deep copy of the OccupancyNPF object.

        Returns
        -------
        OccupancyRAD54
            A deep copy of the OccupancyNPF object.
        """
        copy_object = OccupancyNPF(
            length=self.length,
            micro_size=self.microhomology_size,
            nb_rad54=self.nb_rad54,
            nb_rdh54=self.nb_rdh54,
            rad54_footprint=self.rad54_footprint,
            rad54_tolerance=self.rad54_tolerance
        )

        copy_object.fragments = {}
        copy_object.dloops = {}
        for uid, fragment in self.fragments.items():
            copy_object.fragments[uid] = fragment.deepcopy()
        for uid, dlp in self.dloops.items():
            copy_object.dloops[uid] = dlp.deepcopy()
        copy_object.rad54_rdh54_positions = np.array(self.rad54_rdh54_positions, copy=True)
        copy_object.rad54_positions = np.array(self.rad54_positions, copy=True)
        copy_object.rdh54_positions = np.array(self.rdh54_positions, copy=True)
        copy_object.forbidden_sites = self.forbidden_sites.copy()
        return copy_object

    """
    ########################
    RAD51 related functions
    ########################
    """

    def find_open_sites(self) -> set:

        """
        Identify the free sites on the filament for microhomology binding.
        Returns
        -------
        set
            Set of indices for free sites on the filament, not already bound to something.
        """

        #   start + n = end
        n = self.microhomology_size - 1
        #   Minimum space between two MHs
        s = 3
        #   Get all possible sites of microhomology
        indices = set(np.arange(self.length - n))
        rm = set()

        #   Get al occupied sites, in the for of list[fragment_positions]
        #   For each fragment positions, take into account the n positions before the first one
        #   For each fragment positions, take into account the n positions after the last one
        occupied_pos = set()
        first_fragments_pos: np.ndarray = np.empty(len(self.fragments), dtype=int)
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
            rm2 = set(varange(first_fragments_pos, n + s))
            rm3 = set(varange(last_fragments_pos, n + s))
            rm.update(rm1)
            rm.update(rm2)
            rm.update(rm3)

        rm4 = self.forbidden_sites
        rm.update(rm4)
        new_indices = indices - rm
        return new_indices

    def get_binding_states(self, donor: Donor):
        """
        Count the number of contacts in every genome bins.
        Calculate the number of bound, heterologous, and homologous nucleotides.
        Get the state of the filament for each nucleotide to see the dynamic along timepoints:
            0 : free site
            1 : heterologous but not invaded (no dloop at this point)
            2 : homologous but not invade
            3 : heterologous and invaded
            4 : homologous and invaded

        Returns
        -------
        Tuple
            bound : int,
            heterologous : int,
            homologous : int,
            bins_contacts : Dict
        """
        self.occupancy_state = np.zeros(self.length, dtype=np.int8)
        occupancy_mapping = {(False, False): 1, (True, False): 2, (False, True): 3, (True, True): 4}

        bins_contacts = {}
        for fragment in self.fragments.values():
            if fragment.donor_bin not in bins_contacts:
                bins_contacts[fragment.donor_bin] = 1
            else:
                bins_contacts[fragment.donor_bin] += 1
            is_homologous = (fragment.donor_chr == donor.chr
                             and fragment.donor_strand == donor.strand
                             and fragment.donor_bin in donor.bins
                             and fragment.donor_positions[0] in donor.positions)

            is_invaded = fragment.invaded == "yes"
            occupancy_key = (is_homologous, is_invaded)
            self.occupancy_state[list(fragment.positions)] = occupancy_mapping[occupancy_key]

        bounds = np.count_nonzero(self.occupancy_state)
        heterologies = np.count_nonzero(np.logical_or(self.occupancy_state == 1, self.occupancy_state == 3))
        homologies = np.count_nonzero(np.logical_or(self.occupancy_state == 2, self.occupancy_state == 4))

        #   Look at the homology percentage on the filament
        homology_percentage = (homologies / self.length) * 100
        if homology_percentage >= 10:
            if self.records.ten_percents_homologous_time == -1:
                self.records.ten_percents_homologous_time = self.global_vars.timepoint
            if homology_percentage >= 25 and self.records.twentyfive_percents_homologous_time == -1:
                self.records.twentyfive_percents_homologous_time = self.global_vars.timepoint

        return bounds, heterologies, homologies, bins_contacts

    """
    ########################
    RAD54 related functions
    ########################
    """
    def place_rad54_rdh54(self):
        """
        Randomly place RAD54 and RDH54 proteins on the filament.
        """

        to_place = self.nb_rad54+self.nb_rdh54
        positions = np.zeros((to_place, self.rad54_footprint), dtype=int)
        current_prot_id = 0
        occupied_positions = set()

        # Force placement of a RAD54 at the 3' end of the filament
        current_prot_positions = np.arange(self.length - self.rad54_footprint, self.length)
        positions[current_prot_id] = current_prot_positions
        occupied_positions.update(current_prot_positions)
        current_prot_id += 1

        while current_prot_id < to_place:
            start_index = random.randint(0, self.length - self.rad54_footprint)
            end_index = start_index + self.rad54_footprint
            new_positions = np.arange(start_index, end_index)
            if not occupied_positions.intersection(new_positions):
                positions[current_prot_id] = new_positions
                occupied_positions.update(new_positions)
                current_prot_id += 1

        positions = positions[np.argsort(positions[:, 0])]
        chosen_rdh54 = np.random.choice(range(to_place-1), size=self.nb_rdh54, replace=False)
        rdh54_positions = positions[chosen_rdh54, :]
        rdh54_positions = rdh54_positions[np.argsort(rdh54_positions[:, 0])]
        rad54_positions = np.delete(positions, chosen_rdh54, axis=0)

        self.rad54_rdh54_positions = positions
        self.rad54_positions = rad54_positions
        self.rdh54_positions = rdh54_positions

        self.forbidden_sites = set(varange(positions.ravel(), self.microhomology_size-1))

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
