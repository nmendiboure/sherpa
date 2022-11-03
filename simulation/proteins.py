import numpy as np
from typing import Dict

from simulation.genome import Filament, Fragment
from utils.tools import varange, find_nearest


class RAD51(object):
    def __init__(self,
                 filament: Filament,
                 state='unbound'):
        """
        Constructor init method
        """
        self.state = state
        self.positions = np.arange(filament.length)
        self.microhomologies = np.array([], dtype=int)
        self.extendable = np.array([], dtype=int)
        self.fragments: Dict[int: Fragment] = {}
        self.bound_status = np.array(np.repeat('no', len(self.positions)), dtype='<U6')
        self.bound_type = np.array(np.repeat('heterology', len(self.positions)), dtype='<U12')
        self.bound_uid = np.array(np.repeat(-1, len(self.positions)), dtype=int)
        self.invasion_status = np.array(np.repeat('no', len(self.positions)), dtype='<U6')
        self.donor_bin = np.array(np.repeat('null', len(self.positions)), dtype='<U22')
        self.donor_type = np.array(np.repeat('null', len(self.positions)), dtype='<U12')

    def find_occupancies(self, filament: Filament) -> np.array:
        indices = np.arange(filament.length - 7)
        if self.state == "unbound":
            return indices

        occupied_pos = self.get_all_fragments_positions()
        first_fragments_pos = np.array([], dtype=int)
        for p in occupied_pos:
            if len(p) > 1:
                first_fragments_pos = np.append(first_fragments_pos, p[0])
            else:
                first_fragments_pos = np.append(first_fragments_pos, p)
        rm = varange(first_fragments_pos, 7)
        rm = np.unique(np.concatenate([rm, np.concatenate(occupied_pos)], dtype=int))
        rm = rm[np.where((rm >= 0) & (rm < len(indices)))[0]]

        if len(rm) == len(indices):
            return np.array([], dtype=int)
        else:
            new_indices = np.delete(indices, rm)
        return new_indices

    def fragment_disruption(self, koff1: float):
        def compute_koff1(koff: float, x: int) -> float:
            match x:
                case y if y in range(0, 8):
                    return 1
                case 8:
                    return koff
                case y if y in range(9, 11):
                    return koff / 2
                case y if y in range(11, 24):
                    return koff / 4
                case y if y in range(24, 40):
                    return koff / 8
                case y if y in range(40, 60):
                    return koff / 16
                case y if y in range(60, 80):
                    return koff / 100
                case _:
                    return koff / 1000

        to_remove = []
        for fragment in self.fragments.values():
            if fragment.invaded == 'yes':
                continue
            this_fragment_uid = fragment.uid
            this_fragment_koff1 = compute_koff1(koff=koff1, x=fragment.size)

            yy = np.random.choice([True, False], size=1,  replace=True,
                                  p=[this_fragment_koff1, 1 - this_fragment_koff1])[0]

            if yy:
                to_remove.append(this_fragment_uid)

        if len(to_remove) > 0:
            for uid in to_remove:
                positions = self.fragments[uid].positions
                self.microhomologies = np.delete(self.microhomologies, np.where(self.microhomologies == uid)[0])
                self.extendable = np.delete(self.extendable, np.where(self.extendable == uid)[0])
                self.bound_status[positions] = 'no'
                self.bound_type[positions] = 'heterology'
                self.bound_uid[positions] = -1
                self.donor_bin[positions] = 'null'
                self.donor_type[positions] = 'null'
                del self.fragments[uid]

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
        self.positions = {}
        self.span = {'5to3': [], '3to5': []}
        self.invasion_status = np.zeros([], dtype=int)
        self.invasion_size = np.zeros([], dtype=int)

    def placement(self,
                  sequence_length: int,
                  space: int = 16,
                  endpoint: bool = True):
        available_rad54 = self.nb_rad54
        available_rdh54 = self.nb_rdh54
        if endpoint:
            self.positions[sequence_length-1] = 'RAD54'
            available_rad54 -= 1

        positions = []
        to_place = available_rad54 + available_rdh54
        while to_place > 0:
            new_location = int(np.random.uniform(0, sequence_length))
            if len(positions) > 0:
                closest_protein_low = find_nearest(array=positions,
                                                   key=new_location,
                                                   mode='lower')
                closest_protein_up = find_nearest(array=positions,
                                                  key=new_location,
                                                  mode='upper',
                                                  maxi=sequence_length-1)

                if new_location in positions:
                    continue
                elif new_location - closest_protein_low <= space:
                    continue
                elif closest_protein_up - new_location <= space:
                    continue

            positions.append(new_location)
            to_place -= 1

        proteins = np.random.permutation(np.concatenate([np.repeat('RAD54', available_rad54),
                                                         np.repeat('RDH54', available_rdh54)]))
        positions.sort(reverse=False)
        for (pos, prot) in zip(positions, proteins):
            self.positions[pos] = prot

        for ii53 in range(len(positions)-1):
            pos1 = positions[ii53]
            if self.positions[pos1] == 'RDH54':
                continue
            pos2 = positions[ii53+1]
            self.span['5to3'].append((pos1, pos2))

        positions.sort(reverse=True)
        for ii35 in range(len(positions)-1):
            pos1 = positions[ii35]
            if self.positions[pos1] == 'RDH54':
                continue
            pos2 = positions[ii35+1]
            self.span['3to5'].append((pos1, pos2))
