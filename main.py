#!/usr/bin/env  python3

import os
import numpy as np

import simulation as sim
import utils.tools as tools
import preprocess.hic_contacts_map as hic
from classes.genome import Genome
from classes.filament import Filament
from classes.batch import Batch
from classes.simulation import Simu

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
    sim_batch = Batch()

    sim_batch.seed = 759
    sim_batch.timepoints = 4000
    sim_batch.nb_cells = 20
    sim_batch.crosslink_density = 500
    sim_batch.microhomology_size = 8
    sim_batch.singlecell_saver = 6
    sim_batch.profiler = False
    sim_batch.progressbar = True

    if tools.is_debug():
        sim_batch.progressbar = False
        sim_batch.profiler = False

    sim_protocol = Simu(
        kon=0.8,
        koff1=0.1,
        koff2=0.02,
        ke1=0.00001,
        ke2=0.00001,
        nb_rad54=9,
        nb_rdh54=2,
        rad54_size=15,
        rad54_fp=6,
        threshold_mismatches=4,
        consecutive_mismatches=4)

    sim_batch.simulations.append(sim_protocol)

    sim.run(
        sim_batch=sim_batch,
        dir_data=data_dir,
        yeast_genome=yeast_genome,
        filaments_list=filaments_list,
        filaments_uid=filaments_uid,
        contact_bin_matrix=contact_bin_matrix,
        bins_to_idx=bins_to_idx,
        lys2_pos=lys2_pos,
        lys2_bins=lys2_bins)
