import numpy as np


class RAD51(object):

    def __init__(self,
                 nb_prot: int = 1000,
                 bound: str = 'unbound',
                 strand: str = 'negative',
                 donor_invasion: np.ndarray = np.array([], dtype='<U12'),
                 lys2_microhomology: np.ndarray = np.array([], dtype=int)):
        """
        Constructor init method
        """
        self.nb_prot = nb_prot
        self.state = bound
        self.strand = strand
        self.donor_invasion = donor_invasion
        self.lys2_microhomology = lys2_microhomology


class RAD54(object):
    def __init__(self, nb_prot: int):

        self.nb_prot = nb_prot
        self.positions = []
        self.zipping_status = np.zeros(nb_prot, dtype=int)
        self.zipping_size = np.zeros(nb_prot, dtype=int)

    def placement(self, sequence_length: int):
        available_rad54 = self.nb_prot
        self.positions = [sequence_length]
        available_rad54 -= 1

        while available_rad54 > 0:
            new_location = 0
            while new_location == 0 or new_location in self.positions:
                new_location = int(np.random.uniform(0, sequence_length))
            self.positions.append(new_location)
            available_rad54 -= 1

        self.positions = sorted(self.positions)


class RDH54(object):
    def __init__(self, nb_prot: int):

        self.nb_prot = nb_prot
        self.positions = []

    def placement(self, positions_rad54: list[int], sequence_length: int):
        available_rdh54 = self.nb_prot
        self.positions = []

        while available_rdh54 > 0:
            new_location = 0
            while new_location == 0 or new_location in positions_rad54 or new_location in self.positions:
                new_location = int(np.random.uniform(0, sequence_length))
            self.positions.append(new_location)
            available_rdh54 -= 1

        self.positions = sorted(self.positions)
