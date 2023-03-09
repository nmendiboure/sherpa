import random

import numpy as np
from typing import Dict, List

import utils.tools as tools

from classes.filament import Filament
from classes.fragment import Fragment
from classes.dloop import Dloop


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
            microhomology_size: int = 8) -> np.array:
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
            expected_donor_bins: list | np.ndarray):
        bounds = 0
        homologies = 0
        for fragment in self.fragments.values():
            bounds += fragment.size
            if fragment.donor_bin in expected_donor_bins:
                if fragment.donor_locations[0] in expected_donor_pos:
                    homologies += fragment.size
        heterologies = bounds - homologies
        return bounds, heterologies, homologies


class OccupancyRAD54(object):
    def __init__(
            self,
            nb_rad54: int,
            nb_rdh54: int,
            rad54_footprint: int):

        #   nb_rad54 : number of rad54 to place on the filament
        #   nb_rdh54 : number of rdh54 to place on the filament
        #   positions : dict containing as key all the position of proteins,
        #       and as values if there are either rad54 or rdh54
        #   dloop : list of Dloop objects, containing all formed dloop information
        self.nb_rad54 = nb_rad54
        self.nb_rdh54 = nb_rdh54
        self.rad54_footprint = rad54_footprint
        self.uid: Dict[int: str] = {}
        self.positions: np.ndarray = np.array([], dtype=int)
        self.dloops: Dict[int: Dloop] = {}

    def deepcopy(self):
        copy_object = OccupancyRAD54(
            nb_rad54=self.nb_rad54,
            nb_rdh54=self.nb_rdh54,
            rad54_footprint=self.rad54_footprint)

        copy_object.uid = {k: v for k, v in self.uid.items()}
        copy_object.positions = np.array(self.positions, copy=True)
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
        :param sequence_length: int, len of the filament's sequence
        :param endpoint: bool, if you want to force the placement a rad54 at the end of the filament (in 3')
        """

        indices = np.arange(sequence_length)
        footprint = self.rad54_footprint

        positions = set()
        to_place = self.nb_rad54 + self.nb_rdh54

        if endpoint:
            positions.update(list(range(sequence_length - footprint, sequence_length)))
            to_place -= 1

        while to_place > 0:
            start_index = random.randint(0, len(indices) - footprint)
            end_index = start_index + footprint
            if any(start_index <= pos < end_index for pos in positions):
                continue
            positions.update(list(range(start_index, end_index)))
            to_place -= 1

        positions = sorted(positions)
        positions_lists = [positions[i:i + footprint] for i in range(0, len(positions), footprint)]

        if endpoint:
            proteins_type = ['RAD54'] * (self.nb_rad54-1) + ['RDH54'] * self.nb_rdh54
            random.shuffle(proteins_type)
            proteins_type.append('RAD54')
        else:
            proteins_type = ['RAD54']*self.nb_rad54 + ['RDH54']*self.nb_rdh54
            random.shuffle(proteins_type)

        self.positions = np.array(positions_lists)
        self.uid = {pos[0]: prot for (pos, prot) in zip(positions_lists, proteins_type)}

    def count_invaded_nts(self):
        counter = 0
        for dloop in self.dloops.values():
            counter += dloop.size
        return counter

    def get_invaded_nts(self):
        invaded_pos = []
        if len(self.dloops) == 0:
            return invaded_pos
        for dloop in self.dloops.values():
            invaded_pos.append(np.arange(dloop.span[0], dloop.span[1] + 1))
        invaded_pos = np.concatenate(invaded_pos)
        return invaded_pos
