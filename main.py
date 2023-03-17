#!/usr/bin/env  python3

import os
import numpy as np

import system
import utils.tools as tools
import preprocess.hic_contacts_map as hic
from classes.genome import Genome
from classes.filament import Filament

from classes.batch import Batch
from classes.simulation import Simu
from classes.batch import Protocol as BProtocol
from classes.simulation import Protocol as SProtocol

if __name__ == '__main__':
    """
    ################################################################################################
    #######                                   IMPORT DATA                                    #######
    ################################################################################################
    """

    cwd = os.getcwd()
    data_dir = cwd + '/data/'
    yeast_genome = tools.load_pickle(data_dir + 'lys2/pickle/yeast_genome_object.pickle')
    if isinstance(yeast_genome, Genome):
        print('pickle : Successful importation of the Yeast genome')
    LY = tools.load_pickle(data_dir + 'lys2/pickle/LY_filament_object.pickle')
    if isinstance(LY, Filament):
        print('pickle : Successful importation of LY filament')

    #   Expected donor (LYS2) information / location
    lys2_pos = np.array(['chr2_3to5_' + str(p) for p in np.arange(339258, 343437)], dtype='<U18')
    #   set according to the size of bins used in contact maps
    lys2_bins = np.array(['chr2_320000_340000', 'chr2_340000_360000'], dtype='<U22')

    filaments_list = [LY]
    filaments_uid = [LY.uid]

    #   Load contact matrix which has also been preprocessed.
    #   It is a concatenation of 1) Hi-C contact matrix between DSB break site and other bins in the genome
    #   and 2) the number of occurrence for each microhomologies of the filament
    #   in the genome wide (generally segment of 8 nts)

    contact_bin_matrix, bins_to_idx = hic.contacts_bins_format(
        hic_contacts=data_dir + "lys2/AD241_PCRdupkept_ssHiC_freq_20kb.tsv",
        mh_bins_occurrences=data_dir + "lys2/microhomologies_20kb_occurrences.csv",
        bin_size=20000)

    #   We have three dictionaries :
    #   bins_to_idx : for instance 'chr1_0_10000' -> 0, 'chr1_10000_1_20000' -> 1 etc ..
    #   bins_to_freq : the contact frequency between the filament and the genome bins
    #       for instance : 'chr1_0_10000' -> 0.000239, 'chr1_10000_1_20000' -> 0.0000596
    #   idx_to_bins : bins_to_idx but keys become values and values become keys
    idx_to_bins = {v: k for k, v in bins_to_idx.items()}

    """
    ##################################################################################################
    #######                           PARAMETERS: USER INPUTS                                  #######
    ##################################################################################################
    """
    batch = Batch()
    batch_protocol = BProtocol()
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

    simu = Simu()
    simu_protocol = SProtocol()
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
    batch.simulations.append(simu)

    system.run(
        sim_batch=batch,
        dir_data=data_dir,
        yeast_genome=yeast_genome,
        filaments_list=filaments_list,
        filaments_uid=filaments_uid,
        contact_bin_matrix=contact_bin_matrix,
        bins_to_idx=bins_to_idx,
        lys2_pos=lys2_pos,
        lys2_bins=lys2_bins
    )
