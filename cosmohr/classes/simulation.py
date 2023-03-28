import os
import shutil
import random
import numpy as np
from typing import List
from datetime import datetime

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
        self.dirs: dict = {}

    def set_seed(self):
        #   Choose a random seed, if None, the randoms process with changes at each running time
        #   If the seed is fixed, every running try will be the same (very useful for debugging)
        np.random.seed(self.protocol.seed)
        random.seed(self.protocol.seed)

    def add_donor(self, new_donor: Donor):
        self.donors.append(new_donor)

    def add_filament(self, new_filament: Filament):
        self.filaments.append(new_filament)

    def make_logfile(self):
        log_path = os.path.join(self.dirs['simu'], "log.txt")
        log = open(log_path, "w")
        log.write('SIMULATION PARAMETERS LOGFILE \n\n')
        log.write('kon : ' + str(self.protocol.kon) + '\n')
        log.write('koff1 : ' + str(self.protocol.koff1) + '\n')
        log.write('koff2 : ' + str(self.protocol.koff2) + '\n')
        log.write('ke1 : ' + str(self.protocol.ke1) + '\n')
        log.write('ke2 : ' + str(self.protocol.ke2) + '\n')
        log.write('nb RAD54 : ' + str(self.protocol.nb_rad54) + '\n')
        log.write('nb RDH54 : ' + str(self.protocol.nb_rdh54) + '\n')
        log.write('allowed max mismatches : ' + str(self.protocol.threshold_mismatches) + '\n')
        log.write('allowed consecutive mismatches : ' + str(self.protocol.consecutive_mismatches) + '\n')
        log.close()

    def build_dirs(self):
        #   Construct all the needed directories to stored data and results
        #   By default the name / id of the simulation is the concatenation
        #   of its main parameters values
        now = datetime.now()
        dt_string = now.strftime("%H:%M:%S")
        simu_id = 'simu--' + dt_string

        self.dirs['simu'] = os.path.join(self.dirs['batch'], simu_id)
        self.dirs['timeseries'] = os.path.join(self.dirs['simu'], 'timeseries')
        self.dirs['plots'] = os.path.join(self.dirs['simu'], 'plots')

        if not os.path.exists(self.dirs['simu']):
            os.makedirs(self.dirs['simu'])
        else:
            shutil.rmtree(self.dirs['simu'])
            os.makedirs(self.dirs['simu'])
        os.makedirs(self.dirs['timeseries'])
        os.makedirs(self.dirs['plots'])
        self.make_logfile()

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


