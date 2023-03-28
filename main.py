#!/usr/bin/env  python3

import os
import numpy as np

import system
import utils.tools as tools
import preprocess.hic_contacts_map as hic
from classes.genome import Genome
from classes.filament import Filament
from classes.donor import Donor

import classes.batch as batch
import classes.simulation as simulation
import classes.protocol as protocol

if __name__ == '__main__':
    cwd = os.getcwd()
    data_dir = cwd + '/data/'

    #   CREATING BATCH
    batch = batch.Batch()
    batch_protocol = protocol.GlobalProtocol()
    batch_protocol.seed = 759
    batch_protocol.timepoints = 3600
    batch_protocol.nb_cells = 26
    batch_protocol.crosslink_density = 500
    batch_protocol.microhomology_size = 8
    batch_protocol.singlecell_saver = 6
    batch_protocol.profiler = False
    batch_protocol.progressbar = True
    if tools.is_debug():
        batch_protocol.progressbar = False
        batch_protocol.profiler = False
    batch.protocol = batch_protocol

    #   CREATING SIMULATION
    simu = simulation.Simu()
    simu_protocol = protocol.SimuProtocol()
    simu_protocol.kon = 0.8
    simu_protocol.koff1 = 0.2
    simu_protocol.koff2 = 0.02
    simu_protocol.ke1 = 0.000001
    simu_protocol.ke2 = 0.000001
    simu_protocol.nb_rad54 = 9
    simu_protocol.nb_rdh54 = 2
    simu_protocol.rad54_size = 15
    simu_protocol.rad54_fp = 6
    simu_protocol.threshold_mismatches = 4
    simu_protocol.consecutive_mismatches = 4
    simu.protocol = simu_protocol

    yeast_genome = tools.load_pickle(data_dir + 'lys2/pickle/yeast_genome_object.pickle')
    if isinstance(yeast_genome, Genome):
        print('pickle : Successful importation of the Yeast genome')
        simu.genome = yeast_genome
    LY = tools.load_pickle(data_dir + 'lys2/pickle/LY_filament_object.pickle')
    if isinstance(LY, Filament):
        print('pickle : Successful importation of LY filament')
        simu.add_filament(LY)

    #   Expected donor (LYS2) information / location
    lys2 = Donor(
        name='lys2',
        positions=np.array(['chr2_3to5_' + str(p) for p in np.arange(339258, 343437)], dtype='<U18'),
        bins=np.array(['chr2_320000_340000', 'chr2_340000_360000'], dtype='<U22')
    )

    simu.add_donor(lys2)
    simu.make_contact_bins(
        path_to_hic_map=data_dir+"lys2/AD241_PCRdupkept_ssHiC_freq_20kb.tsv",
        path_to_micro_occurrence_per_bin=data_dir+"lys2/microhomologies_20kb_occurrences.csv")

    batch.simulations.append(simu)
