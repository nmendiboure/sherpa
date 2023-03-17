import os
import shutil
import tarfile
from datetime import datetime

from classes.batch import Batch
from classes.simulation import Simu


def save_batch_logfile(
        path: str,
        batch: Batch
):

    log = open(path + "/log.txt", "w")
    log.write('BATCH PARAMETERS LOGFILE \n\n')
    log.write('seed : ' + str(batch.protocol.seed) + '\n')
    log.write('timepoints : ' + str(batch.protocol.timepoints) + '\n')
    log.write('nb cells : ' + str(batch.protocol.nb_cells) + '\n')
    log.write('crosslink density : ' + str(batch.protocol.crosslink_density) + '\n')


def save_simu_logfile(
        path: str,
        simulation: Simu
):
    log = open(path + "/log.txt", "w")
    log.write('SIMULATION PARAMETERS LOGFILE \n\n')
    log.write('kon : ' + str(simulation.protocol.kon) + '\n')
    log.write('koff1 : ' + str(simulation.protocol.koff1) + '\n')
    log.write('koff2 : ' + str(simulation.protocol.koff2) + '\n')
    log.write('ke1 : ' + str(simulation.protocol.ke1) + '\n')
    log.write('ke2 : ' + str(simulation.protocol.ke2) + '\n')
    log.write('nb RAD54 : ' + str(simulation.protocol.nb_rad54) + '\n')
    log.write('nb RDH54 : ' + str(simulation.protocol.nb_rdh54) + '\n')
    log.write('allowed max mismatches : ' + str(simulation.protocol.threshold_mismatches) + '\n')
    log.write('allowed consecutive mismatches : ' + str(simulation.protocol.consecutive_mismatches) + '\n')
    log.close()


def uncompress_genome(path: str):
    if not os.path.exists(path + 'yeast-genome/'):
        tar = tarfile.open(path + 'yeast-genome.tar.bz2', 'r:bz2')
        tar.extractall(path=path)
        tar.close()


def build_batch_dir(
        batch: Batch,
        dir_data: str
):

    uncompress_genome(dir_data)

    now = datetime.now()
    dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")

    dir_rec = dir_data + 'records/'
    batch_id = 'Batch--'+dt_string
    dir_batch = dir_rec + batch_id + '/'

    if not os.path.exists(dir_batch):
        os.makedirs(dir_batch)
    else:
        shutil.rmtree(dir_batch)
        os.makedirs(dir_batch)

    save_batch_logfile(
        path=dir_batch,
        batch=batch
    )

    return dir_batch


def build_simu_dir(
        dir_batch: str,
        simulation: Simu
):
    #   Construct all the needed directories to stored data and results
    #   By default the name / id of the simulation is the concatenation
    #   of its main parameters values

    now = datetime.now()
    dt_string = now.strftime("%H:%M:%S")
    simu_id = 'simu--' + dt_string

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

    save_simu_logfile(path=dir_simu, simulation=simulation)

    return simu_id, dir_simu, dir_ts, dir_plot
