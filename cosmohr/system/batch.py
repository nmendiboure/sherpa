import os
import shutil
import numpy as np
import random
from typing import List
from datetime import datetime
import system.protocol as protocol
import system.simulation as simulation


class Batch(object):
    """
    A batch contains multiple simulation protocols
    """

    #   simulations : list of Simu, to run multiple simulations
    def __init__(self):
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
        log.write('nb cells : ' + str(self.protocol.nb_cells) + '\n')
        log.write('crosslink density : ' + str(self.protocol.crosslink_density) + '\n')
        log.close()

    def build_dirs(self):
        self.dirs['data'] = os.path.join(self.dirs['cwd'], 'data')
        self.dirs['records'] = os.path.join(self.dirs['data'], 'records')
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
        batch_id = 'Batch--' + dt_string
        self.dirs['batch'] = os.path.join(self.dirs['records'], batch_id)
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
        for simu in self.simulations:
            simu.run()


    #   TODO : need a remake, maybe in the Simu classe directly
    # def set_from_file(self, path: str):
    #     df = pd.read_csv(path, sep=',', index_col=0)
    #     for index, row in df.iterrows():
    #         self.simulations.append(
    #             Simu(
    #                 kon=row['kon'],
    #                 koff1=row['koff1'],
    #                 koff2=row['koff2'],
    #                 ke1=row['ke1'],
    #                 ke2=row['ke1'],
    #                 nb_rad54=int(row['nb_rad54']),
    #                 nb_rdh54=int(row['nb_rdh54']),
    #                 rad54_size=row['rad54_size'],
    #                 rad54_fp=row['rad54_footprint'],
    #                 threshold_mismatches=int(row['cutoff_mm']),
    #                 consecutive_mismatches=int(row['consec_mm']))
    #         )
    #
