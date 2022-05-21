import numpy as np


class RAD51(object):
    nb_prot = 1000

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

    def __str__(self):
        """
        Constructor string method
        """