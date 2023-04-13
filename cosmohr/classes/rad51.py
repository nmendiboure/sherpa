import numpy as np
from typing import Dict

from utils.tools import varange

from classes.filament import Filament
from classes.fragment import Fragment


class OccupancyRAD51(object):
    def __init__(self):
        #   state : 'bound' or 'unbound', if there are or not microhomologies bound to the filament
        #   positions : range of position (0, len(filament)
        #   fragment : list of Fragment object
        #       fragment are either newly bound microhomology, zipped dloop, or microhomology that have been extended
        #       a little more
        #   bound_status : is the position x bound to something in the genome, 'yes' or 'no' generally
        #   bound_uid : uid of the fragment or mh bound at the positions x
        #   bound_type : is the filament bound to a homology or a heterology for the position x
        #   invasion_status : is the positions x part of dloop or zipped fragment, 'yes' or 'no' generally
        #   donor_bin : bin of the donor bound to the position x
        #   donor_type : is the donor bound to the position x a dispersed one, partial or potential (cf tethering)

        self.fragments: Dict[int: Fragment] = {}

    def deepcopy(self):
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
    ) -> np.array:
        """
        :param filament: Filament object, current invading filament, example : LY
        :param rad54_occupancies: list, positions of rad54 and rdh54 placed on the filament
        :param microhomology_size: int, size of microhomologies
        :return: np.ndarray, indices of free site, not already bound to something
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
        #   TODO : problem with np.empty , random values inside array
        first_fragments_pos = np.empty(len(self.fragments), dtype=int)
        last_fragments_pos = np.empty(len(self.fragments), dtype=int)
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

        rm4 = rad54_occupancies
        rm.update(rm4)
        new_indices = indices - rm
        return np.array(list(new_indices), dtype=int)

    def get_contact_bins(self):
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
        bounds = 0
        homologies = 0
        for fragment in self.fragments.values():
            bounds += fragment.size
            if fragment.donor_bin in expected_donor_bins:
                if fragment.donor_locations[0] in expected_donor_pos:
                    homologies += fragment.size
        heterologies = bounds - homologies
        return bounds, heterologies, homologies
