import numpy as np
from typing import Dict, List

import utils.tools as tools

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
            rad54_and_rdh: List[int],
            microhomology_size: int = 8
    ) -> np.array:
        """
        :param filament: Filament object, current invading filament, example : LY
        :param rad54_and_rdh: list, positions of rad54 and rdh54 placed on the filament
        :param microhomology_size: int, size of microhomologies
        :return: np.ndarray, indices of free site, not already bound to something
        """

        #   start + n = end
        n = microhomology_size - 1
        #   Minimum space between two MHs
        s = 3
        #   Get all possible sites of microhomology
        indices = np.arange(filament.length - n)
        #   Get al occupied sites, in the for of list[fragment_positions]
        #   For each fragment positions, take into account the n positions before the first one
        #   For each fragment positions, take into account the n positions after the last one
        occupied_pos, first_fragments_pos, last_fragments_pos = \
            self.get_all_fragments_positions(length=len(indices))

        #   Compute all the position either already occupied either that can not be occupied because to close to a
        #   microhomology (risk of overlapping)
        if len(occupied_pos) > 0:
            rm1 = occupied_pos
            rm2 = tools.varange(first_fragments_pos, n + s)
            rm3 = tools.varange(last_fragments_pos, n + s)
        else:
            rm1, rm2, rm3 = [np.array([], dtype=int) for _ in range(3)]

        rm4 = tools.varange(np.asarray(rad54_and_rdh), n)

        #   Remove duplication, sort and keep only positive indices
        rm = np.unique(np.concatenate([rm1, rm2, rm3, rm4], dtype=int))
        rm = rm[np.where((rm >= 0) & (rm < len(indices)))[0]]

        if len(rm) == len(indices):
            return np.array([], dtype=int)
        else:
            #   only keep what is not already occupied
            new_indices = np.delete(indices, rm)
        return new_indices

    def get_all_fragments_positions(self, length: int):
        """
        :return: a list of all fragment positions
        """
        pos = np.repeat(-1, length)
        first_pos = np.repeat(-1, length)
        last_pos = np.repeat(-1, length)
        idx = 0
        for fragment in self.fragments.values():
            pos[idx:idx + fragment.size] = fragment.positions
            first_pos[idx] = fragment.positions[0]
            last_pos[idx] = fragment.positions[-1]
            idx += fragment.size

        pos = pos[pos >= 0]
        first_pos = first_pos[first_pos >= 0]
        last_pos = last_pos[last_pos >= 0]
        return pos, first_pos, last_pos

    def get_all_fragments_uids(self):
        """
        :return: list containing all fragments unique identifier (uid)
        """
        return list(self.fragments.keys())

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
