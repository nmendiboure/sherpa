#! /usr/bin/env python3

import numpy as np
import pickle
import os
import shutil
from tqdm.auto import tqdm
from time import sleep
from collections import Counter

from utils.tools import is_debug
from utils.preprocess import contacts_bins_format
from simulation.plots import simple_plot, heatmap
from simulation.core.core import genome_wide_sei, is_extendable, invasion, trigger_extension
from simulation.core.tethering import tethering
from simulation.core.disruption import fragment_disruption, dloop_disruption
from simulation.proteins import RAD51, RAD54
from simulation.genome import Genome, Filament, MicroHomology
from simulation.experiment import Protocol, PopTimeSeries, ContactBins, BindingTimeSeries

"""
##########################################################################################################
#######                                     IMPORT DATA                                            #######
##########################################################################################################
"""

with open('./data/LYS2/Pickle/yeast_genome_object.pickle', 'rb') as file0:
    yeast_genome = pickle.load(file0)
    if yeast_genome.__class__ == Genome:
        print('Pickle : Successful importation of the Yeast genome')


with open('./data/LYS2/Pickle/LY_filament_object.pickle', 'rb') as file1:
    LY = pickle.load(file1)
    if LY.__class__ == Filament and LY.microhomologies[0].__class__ == MicroHomology:
        print('Pickle : Successful importation of LY filament')

filaments_list = [LY]
filaments_uid = [LY.uid]

contact_bin_matrix, bins_to_idx, bins_to_freq = contacts_bins_format(
    hic_contacts="./data/LYS2/LeftDSB_contacts_100000_110000_10kb.tsv",
    mh_bins_occurrences="./data/LYS2/microhomologies_bins_occurrences.csv",
    bin_size=10000)
idx_to_bins = {v: k for k, v in bins_to_idx.items()}


"""
##########################################################################################################
##########################################################################################################
####### #######                                                                            ####### ####### 
#######                                     RUN SIMULATION                                         #######
####### #######                                                                            ####### ####### 
##########################################################################################################
##########################################################################################################
"""

if __name__ == '__main__':

    """
    ##########################################################################################################
    #######                                      PARAMETERS                                            #######
    ##########################################################################################################
    """
    sim_protocol = Protocol(progressbar=True,
                            seed=7091999,
                            num_time_step=2600,
                            nb_cells=65,
                            kon=0.8,
                            koff1=0.2,
                            koff2=0.005,
                            ke1=0.001,
                            ke2=0.0001,
                            nb_rad54=8,
                            nb_rdh54=3,
                            mismatches=3)

    np.random.seed(sim_protocol.seed)
    c_pbar, f_pbar, t_pbar, n_pbar = (range(0) for _ in range(4))
    if is_debug() and sim_protocol.progressbar is True:
        sim_protocol.progressbar = False

    """
    #####################################################################
    #######                BUILDING DIRECTORY                     #######
    #####################################################################
    """

    dir_rec = './data/records/'
    if not os.path.exists(dir_rec):
        os.makedirs(dir_rec)

    simu_id = '{0}_{1}_{2}_{3}_{4}'.format(str(sim_protocol.num_time_step),
                                           str(sim_protocol.nb_cells),
                                           str(sim_protocol.kon),
                                           str(sim_protocol.koff1),
                                           str(sim_protocol.koff2))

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

    """
    #####################################################################
    #######                 CREATE RECORDING OBJECTS              #######
    #####################################################################
    """

    pop_time_series = PopTimeSeries(timepoints=sim_protocol.num_time_step,
                                    lengths=filaments_uid,
                                    prob_detect={})

    chromosome_contacts = ContactBins(timepoints=sim_protocol.num_time_step,
                                      bins=list(bins_to_idx.keys()),
                                      lengths=filaments_uid,
                                      contacts={})

    for ll in filaments_uid:
        pop_time_series.prob_detect[ll] = np.zeros(sim_protocol.num_time_step)
        chromosome_contacts.contacts[ll] = np.zeros([sim_protocol.num_time_step, len(bins_to_idx)], dtype=float)

    celltracker = 0
    saver = 0  # Create a variable, "saver", that keeps track of how many individual simulations you want to save ;

    """
    #####################################################################
    #######                 PROGRESS BARS TQDM                    #######
    #####################################################################
    """

    if sim_protocol.progressbar:
        n_pbar = tqdm(total=sim_protocol.nb_cells * len(filaments_list) * sim_protocol.num_time_step,
                      position=0,
                      desc='Simulation',
                      leave=True,
                      colour='yellow',
                      bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

        c_pbar = tqdm(total=sim_protocol.nb_cells,
                      position=1,
                      desc='Cell',
                      leave=True,
                      colour='green',
                      bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

        f_pbar = tqdm(total=len(filaments_list),
                      position=2,
                      desc='Filament',
                      leave=True,
                      colour='blue',
                      bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

        t_pbar = tqdm(total=sim_protocol.num_time_step,
                      position=3,
                      desc='Time point',
                      leave=True,
                      colour='red',
                      bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

    """
    #####################################################################
    #######                 START SIMULATION                      #######
    #####################################################################
    """
    """ --- FOR EACH CELL --- """

    for cell in range(sim_protocol.nb_cells):
        sc_binding_ts = BindingTimeSeries(timepoints=sim_protocol.num_time_step,
                                          lengths=filaments_uid,
                                          bound={},
                                          heterologies={})  # Over the course of an invasion round

        for ll in filaments_uid:
            sc_binding_ts.bound[ll] = np.zeros(sim_protocol.num_time_step, dtype=int)
            sc_binding_ts.heterologies[ll] = np.zeros(sim_protocol.num_time_step, dtype=int)

        """ --- FOR EACH FRAGMENT --- """
        if sim_protocol.progressbar:
            f_pbar.reset()
        for filament in filaments_list:

            """
            #####################################################################
            #######           INITIALIZE NUCLEO FILAMENT PROTEINS         #######
            #####################################################################
            """
            sei_bindings_tries = np.int64(np.floor((filament.length - 7) / 8))
            occupied_rad51 = RAD51(filament=filament)
            occupied_rad54 = RAD54(nb_rad54=sim_protocol.nb_rad54, nb_rdh54=sim_protocol.nb_rdh54)
            occupied_rad54.placement(filament.length)

            """ --- FOR EACH TIME STEP --- """
            if sim_protocol.progressbar:
                t_pbar.reset()
            for t in range(sim_protocol.num_time_step):
                if occupied_rad51.state != 'unbound':
                    """
                    #####################################################################
                    #######           TETHERING / MICRO-HOMOLOGIZER               #######
                    #####################################################################
                    """

                    occupied_rad51 = tethering(rad51=occupied_rad51,
                                               rad54=occupied_rad54,
                                               filament=filament,
                                               genome=yeast_genome,
                                               mismatches_threshold=sim_protocol.mismatches,
                                               pattern_size=8)

                """
                #####################################################################
                #######           GENOME WIDE SEARCH OF HOMOLOGIES            #######
                #####################################################################
                """
                occupied_rad51 = genome_wide_sei(rad51=occupied_rad51,
                                                 rad54=occupied_rad54,
                                                 initial_binding_tries=sei_bindings_tries,
                                                 filament=filament,
                                                 kon=sim_protocol.kon,
                                                 bins_matrix=contact_bin_matrix,
                                                 idx_to_bins=idx_to_bins)

                occupied_rad51 = is_extendable(rad51=occupied_rad51,
                                               filament=filament,
                                               genome=yeast_genome,
                                               mismatches_threshold=sim_protocol.mismatches,
                                               extendable_size=3)

                """
                #####################################################################
                #######           MICROHOMOLOGY DISRUPTIONS - KOFF1           #######
                #####################################################################
                """

                occupied_rad51 = fragment_disruption(rad51=occupied_rad51,
                                                     koff1=sim_protocol.koff1)

                """
                #####################################################################
                #######      GENOME INVASION / DLOOP FORMATION  /  KOFF2      #######
                #####################################################################
                """

                occupied_rad51, occupied_rad54 = invasion(rad51=occupied_rad51, rad54=occupied_rad54)
                occupied_rad51, occupied_rad54 = dloop_disruption(rad51=occupied_rad51,
                                                                  rad54=occupied_rad54,
                                                                  koff2=sim_protocol.koff2)

                """
                #####################################################################
                #######              PROBABILITY OF DETECTION                 #######
                #####################################################################
                """
                prob_detection = 0
                if occupied_rad51.state != 'unbound':
                    prob_detection = len(np.where(occupied_rad51.donor_type == 'potential')[0])
                    prob_detection /= 500
                if prob_detection > 1:
                    prob_detection = 1
                pop_time_series.prob_detect[filament.uid][t] += prob_detection

                """"
                #####################################################################
                #######           CHROMOSOME CONTACT BINS DATAFRAME           #######
                #####################################################################
                """
                if occupied_rad51.state != 'unbound':
                    current_contacts = Counter(occupied_rad51.donor_bin)
                    for ctc in list(current_contacts.keys()):
                        if ctc != 'null':
                            ctc_idx = bins_to_idx[ctc]
                            chromosome_contacts.contacts[filament.uid][t][ctc_idx] += current_contacts[ctc]

                """
                #####################################################################
                #######       PROBABILITY OF STARTING EXTENSION    / KE1-2    #######
                #####################################################################
                """

                extension_site = trigger_extension(rad54=occupied_rad54,
                                                   ke1=sim_protocol.ke1,
                                                   ke2=sim_protocol.ke2)

                if len(extension_site) > 0:
                    break

                """
                #####################################################################
                #######                      RECORDING DATA                   #######
                #####################################################################
                """

                if saver < 16:
                    occupancies = np.where(occupied_rad51.bound_status == 'yes')[0]
                    sc_binding_ts.bound[filament.uid][t] = len(occupancies)
                    sc_binding_ts.heterologies[filament.uid][t] = \
                        len(np.where(occupied_rad51.bound_type[occupancies] == 'heterology')[0])

                if sim_protocol.progressbar:
                    if t % 10 == 0:
                        t_pbar.update(10)
                        sleep(0.0001)
                    n_pbar.update(1)

            # go next time step
            if sim_protocol.progressbar:
                f_pbar.update(1)
                sleep(0.001)

        # go next filament
        if sim_protocol.progressbar:
            c_pbar.update(1)
            sleep(0.01)

        celltracker = celltracker + 1

        """
        #####################################################################
        #######                   SIMULATION PLOTS                    #######
        #####################################################################
        """
        df_sc_binding_ts = sc_binding_ts.to_pandas()
        df_sc_binding_ts.to_csv(dir_ts + '/timeseries_' + simu_id + '_cell_' + str(cell) + '.csv', sep='\t')

        if saver < 16:
            """ --- single cell timeseries plots --- """
            simple_plot(x=np.arange(sim_protocol.num_time_step),
                        y=np.asarray(list(sc_binding_ts.heterologies.values())),
                        xlab='time (no. unit)',
                        ylab='heterologies (nts)',
                        labels=filaments_uid,
                        figsize=(22, 12),
                        export_name=dir_plot + '/heterologies_' + str(cell) + '.png')
            saver += 1

    # go next cell
    df_pop_time_series = pop_time_series.to_pandas()
    df_pop_time_series = df_pop_time_series.round({'prob_detect': 4})
    df_pop_time_series.to_csv(dir_simu + '/population_timeseries' + '.csv', sep='\t')

    simple_plot(x=np.arange(sim_protocol.num_time_step),
                y=np.asarray(list(pop_time_series.prob_detect.values())),
                labels=filaments_uid,
                title='Aggregated time series for homologies',
                xlab='time (no. unit)',
                ylab='Probability of detection',
                figsize=(22, 12),
                export_name=dir_plot + '/population_timeseries' + '_homologies')

    for f_uid in filaments_uid:
        chromosome_contacts.contacts[f_uid] = np.divide(chromosome_contacts.contacts[f_uid], sim_protocol.nb_cells)
        df_chromosome_contacts = chromosome_contacts.to_pandas(f_uid)
        df_chromosome_contacts.to_csv(dir_simu + '/contact_bins_' + str(f_uid)+'.csv', sep='\t', index=False)

        heatmap(f_input=dir_simu + '/contact_bins_' + str(f_uid)+'.csv',
                f_output=dir_plot + '/heatmap_contact_bins_' + str(f_uid) + '.jpg',
                sieve=(1 + 0.001*int(f_uid))/sim_protocol.nb_cells,
                dpi=200,
                log_norm=True,
                cmap='crest',
                fig_size=(44, 22))

    if sim_protocol.progressbar:
        n_pbar.close()
        c_pbar.close()
        f_pbar.close()
        t_pbar.close()

    print('\n')
    print('JOB DONE')
    print('\n')
