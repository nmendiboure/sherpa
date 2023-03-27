import numpy as np
import random

from typing import List
from .protocol import SimuProtocol
from .filament import Filament
from .genome import Genome
from .donor import Donor

import preprocess.hic_contacts_map as hic


class Simu(object):
    def __init__(self):
        self.protocol: SimuProtocol = SimuProtocol()
        self.filaments: List[Filament] = []
        self.genome: Genome = Genome(name='', read_format='')
        self.donor: Donor = Donor(name='', positions=[], bins=[])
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


