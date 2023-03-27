import numpy as np
import random

from typing import List

import classes.protocol as protocol
import classes.filament as filament
import classes.genome as genome
import classes.donor as donor

import preprocess.hic_contacts_map as hic


class Simu(object):
    def __init__(self):
        self.protocol: protocol.SimuProtocol = protocol.SimuProtocol()
        self.filaments: List[filament.Filament] = []
        self.genome: genome.Genome = genome.Genome(name='', read_format='')
        self.donor: donor.Donor = donor.Donor(name='', positions=[], bins=[])
        self.contacts_bins: dict = {}

    def set_seed(self):
        #   Choose a random seed, if None, the randoms process with changes at each running time
        #   If the seed is fixed, every running try will be the same (very useful for debugging)
        np.random.seed(self.protocol.seed)
        random.seed(self.protocol.seed)

    def make_contact_bins(
            self,
            bin_size: int,
            path_to_hic_map: str,
            path_to_micro_occurrence_per_bin: str
    ):

        pass

    def init(self):
        pass


