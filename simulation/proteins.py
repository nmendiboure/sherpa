import numpy as np
from typing import Dict, List

from simulation.genome import Filament, Fragment, Dloop
from utils.tools import varange


class RAD51(object):
    def __init__(self,
                 filament: Filament,
                 state='unbound'):
        """
        Constructor init method
        """
        self.state = state
        self.positions = np.arange(filament.length)
        self.fragments: Dict[int: Fragment] = {}
        self.bound_status = np.array(np.repeat('no', len(self.positions)), dtype='<U6')
        self.bound_type = np.array(np.repeat('null', len(self.positions)), dtype='<U12')
        self.bound_uid = np.array(np.repeat(-1, len(self.positions)), dtype=int)
        self.invasion_status = np.array(np.repeat('no', len(self.positions)), dtype='<U6')
        self.donor_bin = np.array(np.repeat('null', len(self.positions)), dtype='<U22')
        self.donor_type = np.array(np.repeat('null', len(self.positions)), dtype='<U12')

    def find_occupancies(self,
                         filament: Filament,
                         rad54_and_rdh: List[int]) -> np.array:
        indices = np.arange(filament.length - 7)
        if self.state == "unbound":
            return indices

        occupied_pos = self.get_all_fragments_positions()
        first_fragments_pos = np.array([], dtype=int)
        last_fragments_pos = np.array([], dtype=int)
        for p in occupied_pos:
            if len(p) > 1:
                first_fragments_pos = np.append(first_fragments_pos, p[0])
                last_fragments_pos = np.append(last_fragments_pos, p[-1])
            else:
                first_fragments_pos = np.append(first_fragments_pos, p)

        rm1 = np.concatenate(occupied_pos)
        rm2 = varange(first_fragments_pos, 7)
        rm3 = varange(last_fragments_pos, 7)
        rm4 = varange(np.asarray(rad54_and_rdh), 7)

        rm = np.unique(np.concatenate([rm1, rm2, rm3, rm4], dtype=int))
        rm = rm[np.where((rm >= 0) & (rm < len(indices)))[0]]

        if len(rm) == len(indices):
            return np.array([], dtype=int)
        else:
            new_indices = np.delete(indices, rm)
        return new_indices

    def get_all_fragments_positions(self):
        pos = []
        for fragment in self.fragments.values():
            pos.append(fragment.positions)
        return pos

    def get_all_fragments_uids(self):
        return list(self.fragments.keys())


class RAD54(object):
    def __init__(self, nb_rad54: int, nb_rdh54: int):

        self.nb_rad54 = nb_rad54
        self.nb_rdh54 = nb_rdh54
        self.positions: Dict[int: str] = {}
        self.dloops: Dict[int: Dloop] = {}

    def placement(self,
                  sequence_length: int,
                  endpoint: bool = True):
        positions = []
        proteins = []
        available_rad54 = self.nb_rad54
        if endpoint:
            available_rad54 -= 1
            positions.append(sequence_length - 1)
            proteins.append('RAD54')

        available_rdh54 = self.nb_rdh54

        to_place = available_rad54 + available_rdh54
        while to_place > 0:
            new_location = int(np.random.uniform(0, sequence_length))
            if new_location in positions:
                continue
            else:
                positions.append(new_location)
                to_place -= 1

        proteins = np.append(proteins,
                             np.random.permutation(np.concatenate([np.repeat('RAD54', available_rad54),
                                                                   np.repeat('RDH54', available_rdh54)])))

        positions.sort(reverse=True)
        for (pos, prot) in zip(positions, proteins):
            self.positions[pos] = prot
