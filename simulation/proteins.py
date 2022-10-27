import numpy as np
from collections import Counter

from simulation.genome import Filament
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
        self.microhomologies_positions = np.array([], dtype=int)
        self.bound_status = np.array(np.repeat('no', len(self.positions)), dtype='<U6')
        self.bound_type = np.array(np.repeat('heterology', len(self.positions)), dtype='<U12')
        self.bound_uid = np.array(np.repeat(-1, len(self.positions)), dtype=int)
        self.invasion_status = np.array(np.repeat('no', len(self.positions)), dtype='<U6')
        self.donor_type = np.array(np.repeat('dispersed', len(self.positions)), dtype='<U12')
        self.donor_location = np.array(np.repeat('null', len(self.positions)), dtype='<U16')
        self.donor_bin = np.array(np.repeat('null', len(self.positions)), dtype='<U22')

    def find_occupancies(self, filament: Filament) -> np.array:
        indices = np.arange(filament.length - 7)
        if self.state == "unbound":
            return indices
        first_pos, pos2rm = self.get_fragments_positions()
        rm = np.array([], dtype=int)
        if len(first_pos) > 0:
            rm = varange(first_pos, 7)
        rm = np.concatenate([rm, pos2rm])
        # NOTABENE: pd.unique is faster than np.unique because it doesnt sort
        rm = rm[np.where((rm >= 0) & (rm < len(indices)))[0]]
        new_indices = np.delete(indices, np.unique(rm))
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
                case y if y in range(11, 20):
                    return koff / 4
                case y if y in range(20, 40):
                    return koff / 8
                case y if y in range(40, 80):
                    return koff / 16
                case _:
                    return koff / 100

        bounds_per_fragment = {k: v for k, v in Counter(self.bound_uid).items() if k != -1}
        to_remove = []
        for uid, bounds in bounds_per_fragment.items():
            current_koff1 = compute_koff1(koff=koff1, x=bounds)
            to_remove.append(np.random.choice([True, False], size=1,  replace=True,
                                              p=[current_koff1, 1 - current_koff1])[0])

        fragments_to_remove = np.asarray(list(bounds_per_fragment.keys()))[to_remove]
        for fragment in fragments_to_remove:
            positions = np.where(self.bound_uid == fragment)[0]
            self.microhomologies_positions = np.delete(self.microhomologies_positions,
                                                       np.where(self.microhomologies_positions == fragment)[0])
            self.bound_status[positions] = 'no'
            self.bound_type[positions] = 'heterology'
            self.bound_uid[positions] = -1
            self.invasion_status[positions] = 'no'
            self.donor_type[positions] = 'dispersed'
            self.donor_location[positions] = 'null'
            self.donor_bin[positions] = 'null'

    def get_fragments_positions(self):
        first_pos = []
        pos = []
        for uid in np.unique(self.bound_uid):
            first_pos.append(np.where(self.bound_uid == uid)[0][0])
            pos.append(np.where(self.bound_uid == uid)[0])
        return np.asarray(first_pos), np.concatenate(pos)


class RAD54(object):
    def __init__(self, nb_prot: int):

        self.nb_prot = nb_prot
        self.positions = np.array([], dtype=int)
        self.invasion_status = np.zeros(nb_prot, dtype=int)
        self.invasion_size = np.zeros(nb_prot, dtype=int)

    def placement(self, sequence_length: int):
        available_rad54 = self.nb_prot
        self.positions = np.append(self.positions, sequence_length-1)
        available_rad54 -= 1

        while available_rad54 > 0:
            new_location = 0
            while new_location == 0 or new_location in self.positions:
                new_location = int(np.random.uniform(0, sequence_length))
            self.positions = np.append(self.positions, new_location)
            available_rad54 -= 1

        self.positions = np.sort(self.positions)


class RDH54(object):
    def __init__(self, nb_prot: int):

        self.nb_prot = nb_prot
        self.positions = np.array([], dtype=int)

    def placement(self, positions_rad54: list[int], sequence_length: int):
        available_rdh54 = self.nb_prot

        while available_rdh54 > 0:
            new_location = 0
            while new_location == 0 or new_location in positions_rad54 or new_location in self.positions:
                new_location = int(np.random.uniform(0, sequence_length))
            self.positions = np.append(self.positions, new_location)
            available_rdh54 -= 1

        self.positions = np.sort(self.positions)
