import numpy as np


class RAD51(object):
    def __init__(self,
                 nb_prot: int = 1000,
                 bound: str = 'unbound',
                 strand: str = 'negative',
                 donor_type: np.ndarray = np.array([], dtype='<U12'),
                 donor_location: np.ndarray = np.array([], dtype='<U16'),
                 mh_positions: np.ndarray = np.array([], dtype=int),
                 genome_bins: np.ndarray = np.array([], dtype='<U22')):
        """
        Constructor init method
        """
        self.nb_prot = nb_prot
        self.state = bound
        self.strand = strand
        self.donor_type = donor_type
        self.donor_location = donor_location
        self.mh_positions = mh_positions
        self.genome_bins = genome_bins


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
