import os
import shutil
import subprocess
from datetime import datetime

from simulation.classes.experiment import SimProtocol


def save_batch_logfile(path: str,
                       timepoints: int,
                       seed: int | None,
                       nb_cells: int,
                       crosslink_density: int):

    log = open(path + "/log.txt", "w")
    log.write('BATCH PARAMETERS LOGFILE \n\n')
    log.write('seed : ' + str(seed) + '\n')
    log.write('timepoints : ' + str(timepoints) + '\n')
    log.write('nb cells : ' + str(nb_cells) + '\n')
    log.write('crosslink density : ' + str(crosslink_density) + '\n')


def save_simu_logfile(path: str, protocol: SimProtocol):
    log = open(path + "/log.txt", "w")
    log.write('SIMULATION PARAMETERS LOGFILE \n\n')
    log.write('kon : ' + str(protocol.kon) + '\n')
    log.write('koff1 : ' + str(protocol.koff1) + '\n')
    log.write('koff2 : ' + str(protocol.koff2) + '\n')
    log.write('ke1 : ' + str(protocol.ke1) + '\n')
    log.write('ke2 : ' + str(protocol.ke2) + '\n')
    log.write('nb RAD54 : ' + str(protocol.nb_rad54) + '\n')
    log.write('nb RDH54 : ' + str(protocol.nb_rdh54) + '\n')
    log.write('allowed max mismatches : ' + str(protocol.threshold_mismatches) + '\n')
    log.write('allowed consecutive mismatches : ' + str(protocol.consecutive_mismatches) + '\n')
    log.close()


def uncompress_genome(path: str):
    if not os.path.exists(path):
        bash_command = "tar jxvf ../data/yeast-genome.tar.bz2 -C ../data/"
        subprocess.Popen(bash_command.split(), stdout=subprocess.PIPE)


def build_batch_dir(timepoints: int, seed: int | None, nb_cells: int, crosslink_density: int):

    uncompress_genome('../data/yeast-genome/')

    now = datetime.now()
    dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")

    dir_rec = '../data/records/'
    batch_id = 'Batch__'+dt_string
    dir_batch = dir_rec + batch_id + '/'

    if not os.path.exists(dir_batch):
        os.makedirs(dir_batch)
    else:
        shutil.rmtree(dir_batch)
        os.makedirs(dir_batch)

    save_batch_logfile(path=dir_batch,
                       timepoints=timepoints,
                       seed=seed,
                       nb_cells=nb_cells,
                       crosslink_density=crosslink_density)

    return dir_batch


def build_simu_dir(dir_batch: str, protocol: SimProtocol):
    #   Construct all the needed directories to stored data and results
    #   By default the name / id of the simulation is the concatenation
    #   of its main parameters values

    now = datetime.now()
    dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
    simu_id = 'Simu__' + dt_string

    dir_simu = dir_batch + simu_id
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

    save_simu_logfile(path=dir_simu, protocol=protocol)

    return simu_id, dir_simu, dir_ts, dir_plot
