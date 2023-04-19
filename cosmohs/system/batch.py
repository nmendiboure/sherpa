import os
import shutil
import numpy as np
import pandas as pd
import random
from typing import List
from datetime import datetime
import concurrent.futures

import system.protocol as protocol
import system.simulation as simulation
import utils.tools as tools


class Batch(object):
    """
    A batch contains multiple simulation protocols
    """

    #   simulations : list of Simu, to run multiple simulations
    def __init__(self):
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
        self.uid = 'Batch--' + dt_string
        self.simulations: List[simulation.Simu] = []
        self.dirs: dict = {}
        self.protocol: protocol.GlobalProtocol = protocol.GlobalProtocol()

    def add_simu(self, new_simu: simulation.Simu):
        new_simu.dirs = self.dirs
        for setting, value in self.protocol.__dict__.items():
            new_simu.protocol.__dict__[setting] = value
        new_simu.build_dirs()
        self.simulations.append(new_simu)

    def set_seed(self):
        #   Choose a random seed, if None, the randoms process with changes at each running time
        #   If the seed is fixed, every running try will be the same (very useful for debugging)
        np.random.seed(self.protocol.seed)
        random.seed(self.protocol.seed)

    def make_logfile(self):
        log_path = os.path.join(self.dirs['batch'], "log.txt")
        log = open(log_path, "w")
        log.write('BATCH PARAMETERS LOGFILE \n\n')
        log.write('seed : ' + str(self.protocol.seed) + '\n')
        log.write('timepoints : ' + str(self.protocol.timepoints) + '\n')
        log.write('threads : ' + str(self.protocol.threads) + '\n')
        log.write('nb cells : ' + str(self.protocol.nb_cells) + '\n')
        log.write('crosslink density : ' + str(self.protocol.crosslink_density) + '\n')
        log.write('binning size : ' + str(self.protocol.bins_size) + '\n')
        log.write('microhomologies length : ' + str(self.protocol.microhomology_size) + '\n')
        log.close()

    def build_dirs(self):
        self.dirs['data'] = os.path.join(self.dirs['cwd'], 'data')
        self.dirs['records'] = os.path.join(self.dirs['data'], 'records')
        self.dirs['batch'] = os.path.join(self.dirs['records'], self.uid)
        if not os.path.exists(self.dirs['batch']):
            os.makedirs(self.dirs['batch'])
        else:
            shutil.rmtree(self.dirs['batch'])
            os.makedirs(self.dirs['batch'])

        for simu in self.simulations:
            simu.dirs = self.dirs
            simu.build_dirs()
        self.make_logfile()

    def run(self):
        self.set_seed()

        def run_simulation(simu: simulation.Simu):
            simu.run()

        if self.protocol.threads > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=self.protocol.threads) as executor:
                executor.map(run_simulation, self.simulations)
        else:
            for sim in self.simulations:
                sim.run()

    @staticmethod
    def read_from_file(path):
        df = pd.read_csv(path, sep=tools.detect_delimiter(path), index_col=0)
        simu_protocol_list: List[protocol.SimuProtocol] = []
        for index, row in df.iterrows():
            new_simu_protocol = protocol.SimuProtocol()
            new_simu_protocol.kon = row['kon']
            new_simu_protocol.koff1 = row['koff1']
            new_simu_protocol.koff2 = row['koff2']
            new_simu_protocol.ke1 = row['ke1']
            new_simu_protocol.ke2 = row['ke1']
            new_simu_protocol.prop_rad54 = int(row['prop_rad54'])
            new_simu_protocol.prop_rdh54 = int(row['prop_rdh54'])
            new_simu_protocol.rad54_footprint = row['rad54_footprint']
            new_simu_protocol.rad54_tolerance = row['rad54_tolerance']
            new_simu_protocol.threshold_mismatches = int(row['cutoff_mm'])
            new_simu_protocol.consecutive_mismatches = int(row['consecutive_mm'])

            simu_protocol_list.append(new_simu_protocol)
        return simu_protocol_list

