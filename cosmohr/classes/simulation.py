import numpy as np
import random

from typing import List

from classes.genome import Genome
from classes.filament import Filament
from classes.donor import Donor
from classes.protocol import SimuProtocol
import preprocess.hic_contacts_map as hic


class Simu(object):

    def __init__(self):
        self.protocol: SimuProtocol = SimuProtocol()
        self.filaments: List[Filament] = []
        self.genome: Genome = Genome(name='', read_format='')
        self.donors: List[Donor] = []
        self.contacts_bins: dict = {}

    def set_seed(self):
        #   Choose a random seed, if None, the randoms process with changes at each running time
        #   If the seed is fixed, every running try will be the same (very useful for debugging)
        np.random.seed(self.protocol.seed)
        random.seed(self.protocol.seed)

    def add_donor(self, new_donor: Donor):
        self.donors.append(new_donor)

    def add_filament(self, new_filament: Filament):
        self.filaments.append(new_filament)

    def make_contact_bins(
            self,
            path_to_hic_map: str,
            path_to_micro_occurrence_per_bin: str
    ):
        #   Load contact matrix which has also been preprocessed.
        #   It is a concatenation of 1) Hi-C contact matrix between DSB break site and other bins in the genome
        #   and 2) the number of occurrence for each microhomologies of the filament
        #   in the genome wide (generally segment of 8 nts)
        contact_bin_matrix, bins_to_idx = hic.contacts_bins_format(
            hic_contacts=path_to_hic_map,
            mh_bins_occurrences=path_to_micro_occurrence_per_bin)

        #   bins_to_idx : for instance 'chr1_0_10000' -> 0, 'chr1_10000_1_20000' -> 1 etc ..
        #   idx_to_bins : bins_to_idx but keys become values and values become keys
        idx_to_bins = {v: k for k, v in bins_to_idx.items()}

        self.contacts_bins['matrix'] = contact_bin_matrix
        self.contacts_bins['bins_to_idx'] = bins_to_idx
        self.contacts_bins['idx_to_bins'] = idx_to_bins

    def init(self):
        self.set_seed()

        pass


