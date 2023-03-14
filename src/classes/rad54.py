import random

import numpy as np
from typing import Dict

import utils.tools as tools

from classes.filament import Filament
from classes.dloop import Dloop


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
        self.uid = {pos[-1]: prot for (pos, prot) in zip(positions_lists, proteins_type)}

    def find_occupancies(self, filament: Filament, microhomology_size: int):
        n = microhomology_size - 1
        indices = set(np.arange(filament.length - n))
        rm = set(tools.varange(self.positions.ravel(), n))
        new_indices = np.array(list(indices-rm), dtype=int)
        return new_indices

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