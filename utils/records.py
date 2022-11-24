import os
import shutil
import subprocess
from datetime import datetime

from simulation.experiment import Protocol


def save_logfile(path: str, protocol: Protocol):
    log = open(path + "/log.txt", "w")
    log.write('SIMULATION PARAMETERS LOGFILE \n\n')
    log.write('seed : ' + str(protocol.seed) + '\n')
    log.write('nb time steps : ' + str(protocol.num_time_step) + '\n')
    log.write('nb cells : ' + str(protocol.nb_cells) + '\n')
    log.write('kon : ' + str(protocol.kon) + '\n')
    log.write('koff1 : ' + str(protocol.koff1) + '\n')
    log.write('koff2 : ' + str(protocol.koff2) + '\n')
    log.write('ke1 : ' + str(protocol.ke1) + '\n')
    log.write('ke2 : ' + str(protocol.ke2) + '\n')
    log.write('nb RAD54 : ' + str(protocol.nb_rad54) + '\n')
    log.write('nb RDH54 : ' + str(protocol.nb_rdh54) + '\n')
    log.write('allowed mismatches : ' + str(protocol.mismatches) + '\n')
    log.close()


def build_recording_dir(protocol: Protocol):
    #   Construct all the needed directories to stored data and results
    #   By default the name / id of the simulation is the concatenation
    #   of its main parameters values
    dir_rec = './data/records/'
    if not os.path.exists(dir_rec):
        os.makedirs(dir_rec)

    if not os.path.exists('./data/yeast-genome/'):
        bash_command = "tar jxvf ./yeast-genome.tar.bz2 -C ./data/"
        subprocess.Popen(bash_command.split(), stdout=subprocess.PIPE)

    simu_id = '-'.join(str(datetime.now()).split(' '))

    dir_simu = dir_rec + simu_id
    dir_ts = dir_simu + '/timeseries'
    dir_plot = dir_simu + '/plots'

    if not os.path.exists(dir_simu):
        os.makedirs(dir_simu)
    else:
        shutil.rmtree(dir_simu)
        os.makedirs(dir_simu)

    if not os.path.exists(dir_ts):
        os.makedirs(dir_ts)

    if not os.path.exists(dir_plot):
        os.makedirs(dir_plot)
    save_logfile(path=dir_simu, protocol=protocol)

    return simu_id, dir_simu, dir_ts, dir_plot
