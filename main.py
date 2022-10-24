#! /usr/bin/env python3

import numpy as np
import pickle
import os
import shutil

from tqdm.auto import tqdm
from time import sleep
from collections import Counter

from utils.tools import is_debug, find_nearest
from utils.preprocess import contacts_bins_format
from simulation.core import genome_wide_sei, invasion
from simulation.proteins import RAD51, RAD54, RDH54
from simulation.genome import Genome, Filament, MicroHomology
from simulation.plots import simple_plot, heatmap
from simulation.experiment import Protocol, PopTimeSeries, BindingTimeSeries, Occupancies, ContactBins

"""
##########################################################################################################
#######                                     IMPORT DATA                                            #######
##########################################################################################################
"""

with open('./data/LYS2/Pickle/yeast_genome_object.pickle', 'rb') as file:
    yeast_genome = pickle.load(file)
    if yeast_genome.__class__ == Genome:
        print('Pickle : Successful importation of the Yeast genome')
    del file

# with open('./data/LYS2/Pickle/L500_filament_object.pickle', 'rb') as file:
#     L500 = pickle.load(file)
#     if L500.__class__ == Filament and L500.microhomologies[0].__class__ == MicroHomology:
#         print('Pickle : Successful importation of L500 filament')
#     del file
#
# with open('./data/LYS2/Pickle/L_filament_object.pickle', 'rb') as file:
#     L = pickle.load(file)
#     if L.__class__ == Filament and L.microhomologies[0].__class__ == MicroHomology:
#         print('Pickle : Successful importation of L filament')
#     del file

with open('./data/LYS2/Pickle/LY_filament_object.pickle', 'rb') as file:
    LY = pickle.load(file)
    if LY.__class__ == Filament and LY.microhomologies[0].__class__ == MicroHomology:
        print('Pickle : Successful importation of LY filament')
    del file

filaments_list = [LY]
filaments_uid = [LY.uid]

# filaments_list = [L500, L, LY]
# filaments_uid = [L500.uid, L.uid, LY.uid]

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
                            seed=23,
                            num_time_step=3600,
                            nb_cells=30,
                            kon=0.9,
                            koff1=0.4,
                            koff2=0.000,
                            ke1=0,
                            ke2=0,
                            nb_rad54=8,
                            nb_rdh54=2)

    np.random.seed(sim_protocol.seed)
    c_pbar, f_pbar, t_pbar, n_pbar = (range(0) for _ in range(4))
    if is_debug() and sim_protocol.progressbar is True:
        sim_protocol.progressbar = False

    """"
    #####################################################################
    #######                BUILDING DIRECTORY                     #######
    #####################################################################
    """

    dir_rec = './data/records/'
    if not os.path.exists(dir_rec):
        os.makedirs(dir_rec)

    simu_id = '{0}_{1}_{2}_{3}_{4}_{5}_{6}'.format(str(sim_protocol.num_time_step),
                                                   str(sim_protocol.nb_cells),
                                                   str(sim_protocol.kon),
                                                   str(sim_protocol.koff1),
                                                   str(sim_protocol.koff2),
                                                   str(sim_protocol.tethering),
                                                   str(sim_protocol.sw))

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

    """"
    #####################################################################
    #######                 CREATE RECORDING OBJECTS              #######
    #####################################################################
    """

    pop_time_series = PopTimeSeries(timepoints=sim_protocol.num_time_step,
                                    lengths=filaments_uid,
                                    prob_detect_all={},
                                    prob_detect_zip={})

    chromosome_contacts = ContactBins(timepoints=sim_protocol.num_time_step,
                                      bins=list(bins_to_idx.keys()),
                                      lengths=filaments_uid,
                                      contacts={})

    for ll in filaments_uid:
        pop_time_series.prob_detect_all[ll] = np.zeros(sim_protocol.num_time_step)
        pop_time_series.prob_detect_zip[ll] = np.zeros(sim_protocol.num_time_step)
        chromosome_contacts.contacts[ll] = np.zeros([sim_protocol.num_time_step, len(bins_to_idx)], dtype=float)
    del ll

    celltracker = 0
    saver = 0  # Create a variable, "saver", that keeps track of how many individual simulations you want to save ;

    """"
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

    """"
    #####################################################################
    #######                 START SIMULATION                      #######
    #####################################################################
    """
    """ --- FOR EACH CELL --- """

    for cell in range(sim_protocol.nb_cells):
        # single-cell binding timeseries
        sc_binding_ts = BindingTimeSeries(timepoints=sim_protocol.num_time_step,
                                          lengths=filaments_uid,
                                          bound={},
                                          heterologies={})  # Over the course of an invasion round
        for ll in filaments_uid:
            sc_binding_ts.bound[ll] = np.zeros(sim_protocol.num_time_step, dtype=int)
            sc_binding_ts.heterologies[ll] = np.zeros(sim_protocol.num_time_step, dtype=int)
        del ll

        """ --- FOR EACH FRAGMENT --- """
        if sim_protocol.progressbar:
            f_pbar.reset()
        for filament in filaments_list:

            """"
            #####################################################################
            #######           INITIALIZE NUCLEO FILAMENT PROTEINS         #######
            #####################################################################
            """
            sei_bindings_tries = np.int64(np.floor((filament.length - 7) / 8))
            occupied_rad51 = RAD51()
            occupied_rad54 = RAD54(nb_prot=sim_protocol.nb_rad54)
            occupied_rdh54 = RDH54(nb_prot=sim_protocol.nb_rdh54)
            occupied_rad54.placement(filament.length)
            occupied_rdh54.placement(occupied_rad54.positions, filament.length)

            filament_occupancy = \
                Occupancies(bp=np.arange(filament.length, dtype=int),
                            bound=np.array(np.repeat('no', filament.length), dtype='<U8'),
                            invaded=np.array(np.repeat('no', filament.length), dtype='<U8'),
                            donor_location=np.array(np.repeat('null', filament.length), dtype='<U16'),
                            donor_bin=np.array(np.repeat('null', filament.length), dtype='<U22'),
                            donor_type=np.array(np.repeat('heterology', filament.length), dtype='<U16'))

            """ --- FOR EACH TIME STEP --- """
            if sim_protocol.progressbar:
                t_pbar.reset()
            for t in range(sim_protocol.num_time_step):
                """"
                #####################################################################
                #######           GENOME WIDE SEARCH OF HOMOLOGIES            #######
                #####################################################################
                """
                new_bindings = genome_wide_sei(rad51_occupancies=occupied_rad51,
                                               rad54_positions=occupied_rad54.positions,
                                               rdh54_positions=occupied_rdh54.positions,
                                               current_filament=filament,
                                               genome=yeast_genome,
                                               kon=sim_protocol.kon,
                                               mismatches=[1, 6],
                                               bins_matrix=contact_bin_matrix,
                                               idx_to_bins=idx_to_bins)

                if occupied_rad51.state == 'unbound':
                    occupied_rad51 = new_bindings
                    if len(new_bindings.mh_positions > 0):
                        occupied_rad51.state = 'bound'

                else:
                    occupied_rad51.donor_type = np.append(occupied_rad51.donor_type,
                                                          new_bindings.donor_type)

                    occupied_rad51.donor_location = np.append(occupied_rad51.donor_location,
                                                              new_bindings.donor_location)

                    occupied_rad51.mh_positions = np.append(occupied_rad51.mh_positions,
                                                            new_bindings.mh_positions)

                    occupied_rad51.genome_bins = np.append(occupied_rad51.genome_bins,
                                                           new_bindings.genome_bins)

                """"
                #####################################################################
                #######          OCCUPANCY AFTER GENOME WIDE SEARCH           #######
                #####################################################################
                """

                if occupied_rad51.state != 'unbound':
                    for ii_mh in range(len(occupied_rad51.mh_positions)):
                        nt = occupied_rad51.mh_positions[ii_mh]
                        current_donor_location = occupied_rad51.donor_location[ii_mh]
                        current_donor_bin = occupied_rad51.genome_bins[ii_mh]
                        current_donor_type = occupied_rad51.donor_type[ii_mh]
                        filament_occupancy.bound[nt:nt + 8] = 'yes'
                        filament_occupancy.donor_location[nt:nt + 8] = current_donor_location
                        filament_occupancy.donor_bin[nt:nt + 8] = current_donor_bin

                        if current_donor_type != 'H':
                            filament_occupancy.donor_type[nt:nt + 8] = 'homology'
                            print('DONE')
                    del ii_mh

                """"
                #####################################################################
                #######          MICROHOMOLOGY MATCHES - KOFF1                #######
                #####################################################################
                """
                num_bound = len(occupied_rad51.donor_type)
                preserved = np.random.choice([False, True],
                                             size=num_bound,
                                             replace=True,
                                             p=[sim_protocol.koff1, 1 - sim_protocol.koff1])

                occupied_rad51.donor_type = occupied_rad51.donor_type[preserved]
                occupied_rad51.donor_location = occupied_rad51.donor_location[preserved]
                occupied_rad51.mh_positions = occupied_rad51.mh_positions[preserved]
                occupied_rad51.genome_bins = occupied_rad51.genome_bins[preserved]

                if np.sum(~preserved) == num_bound:
                    occupied_rad51.state = 'unbound'

                """"
                #####################################################################
                #######          GENOME INVASION / DLOOP FORMATION            #######
                #####################################################################
                """
                if occupied_rad54.invasion_status.sum() < occupied_rad54.nb_prot:
                    for ii, pos in enumerate(occupied_rad54.positions):
                        new_invasion = invasion(current_rad54=pos,
                                                current_filament=filament,
                                                donor_occupancy=filament_occupancy,
                                                positions_rad54=occupied_rad54.positions,
                                                positions_rdh54=occupied_rdh54.positions)

                        if new_invasion is not None:
                            dloop_start, dloop_stop = new_invasion
                            occupied_rad54.invasion_status[ii] = 1
                            occupied_rad54.invasion_size[ii] = dloop_stop - dloop_start + 1
                            del dloop_start, dloop_stop
                    del ii, pos

                """"
                #####################################################################
                #######                DLOOP DISRUPTION - KOFF2               #######
                #####################################################################
                """
                # Introduce at each time step, the probability of dissociation Koff2 for invaded sequences ;
                # If a macrohomology becomes unzipped because of koff2,
                # All the processes of homologies searching and zipping have to be done again
                if sim_protocol.koff2 > 0 and occupied_rad54.invasion_status.sum() > 0:
                    for ii_elt in range(occupied_rad54.nb_prot):
                        if occupied_rad54.invasion_status[ii_elt] == 1:
                            y = np.random.choice([False, True],
                                                 replace=True,
                                                 p=[sim_protocol.koff2, 1 - sim_protocol.koff2])
                            if ~y:
                                start = occupied_rad54.positions[ii_elt]
                                stop = start + occupied_rad54.invasion_size[ii_elt]
                                target_filament = np.arange(start, stop)
                                remove_rad51 = np.where(np.isin(occupied_rad51.mh_positions, target_filament))[0]

                                if len(remove_rad51) > 0:
                                    nearest_8nts_mh = find_nearest(occupied_rad51.mh_positions, start)
                                    if nearest_8nts_mh in np.arange(start - 7, start):
                                        remove_rad51 = np.append(
                                            remove_rad51, np.where(
                                                occupied_rad51.mh_positions == nearest_8nts_mh)[0])
                                        start = nearest_8nts_mh

                                    occupied_rad51.mh_positions = np.delete(occupied_rad51.mh_positions,
                                                                            remove_rad51)

                                    occupied_rad51.donor_type = np.delete(occupied_rad51.donor_type,
                                                                          remove_rad51)

                                    occupied_rad51.donor_location = np.delete(occupied_rad51.donor_location,
                                                                              remove_rad51)

                                    occupied_rad51.genome_bins = np.delete(occupied_rad51.genome_bins,
                                                                           remove_rad51)

                                filament_occupancy.bound[start:stop] = 'no'
                                filament_occupancy.donor_type[start:stop] = 'heterology'
                                filament_occupancy.invaded[start:stop] = 'no'
                                filament_occupancy.donor_location[start:stop] = 'null'
                                filament_occupancy.donor_bin[start:stop] = 'null'

                                occupied_rad54.invasion_status[ii_elt] = 0
                                occupied_rad54.invasion_size[ii_elt] = 0
                                del start, stop
                    del ii_elt

                if len(occupied_rad51.donor_type) == 0:
                    occupied_rad51.state = 'unbound'

                """"
                #####################################################################
                #######          OCCUPANCY AFTER INVASION  / DLOOP            #######
                #####################################################################
                """
                if sum(occupied_rad54.invasion_status) > 0:
                    for ii in range(occupied_rad54.nb_prot):
                        if occupied_rad54.invasion_status[ii] == 1:
                            invasion_idx = np.arange(occupied_rad54.positions[ii], occupied_rad54.invasion_size[ii])
                            filament_occupancy.bound[invasion_idx] = 'yes'
                            filament_occupancy.donor_type[invasion_idx] = 'homology'
                            filament_occupancy.invaded[invasion_idx] = 'yes'
                    del ii

                """"
                #####################################################################
                #######              PROBABILITY OF DETECTION                 #######
                #####################################################################
                """
                prob_detection_all = 0
                prob_detection_zip = 0
                if occupied_rad51.state != 'unbound':
                    prob_detection_all = len(np.where(filament_occupancy.donor_type == 'homology')[0])
                    prob_detection_all /= 500

                    if sum(occupied_rad54.invasion_status) > 0:
                        prob_detection_zip = len(np.where(filament_occupancy.invaded == 'yes')[0])
                        prob_detection_zip /= 500

                    if prob_detection_zip > 1:
                        prob_detection_zip = 1

                if prob_detection_all > 1:
                    prob_detection_all = 1

                pop_time_series.prob_detect_all[filament.uid][t] += prob_detection_all
                pop_time_series.prob_detect_zip[filament.uid][t] += prob_detection_zip

                """"
                #####################################################################
                #######           CHROMOSOME CONTACT BINS DATAFRAME           #######
                #####################################################################
                """

                if len(occupied_rad51.genome_bins) > 0:
                    current_contacts = Counter(occupied_rad51.genome_bins)
                    for ctc in list(current_contacts.keys()):
                        ctc_idx = bins_to_idx[ctc]
                        chromosome_contacts.contacts[filament.uid][t][ctc_idx] += current_contacts[ctc]

                """"
                #####################################################################
                #######           PROBABILITY OF STARTING EXTENSION           #######
                #####################################################################
                """

                if occupied_rad54.invasion_status.sum() < occupied_rad54.nb_prot and sim_protocol.ke1 > 0:
                    stop = False
                    if occupied_rad54.invasion_status[-1] == 1:
                        yke1 = np.random.uniform(0, 1)
                        if yke1 < sim_protocol.ke1:
                            stop = True
                    else:
                        for invasion_size in occupied_rad54.invasion_size:
                            if invasion_size >= 16:
                                yke2 = np.random.uniform(0, 1)
                                if yke2 < sim_protocol.ke2:
                                    stop = True
                                    break
                    if stop:
                        if sim_protocol.progressbar:
                            n_pbar.update(sim_protocol.num_time_step - t)
                            t_pbar.update(sim_protocol.num_time_step - t)
                            sleep(0.0001)
                        break

                """"
                #####################################################################
                #######                      RECORDING DATA                   #######
                #####################################################################
                """

                if saver < 10:
                    occupancies = np.where(filament_occupancy.bound == 'yes')[0]
                    sc_binding_ts.bound[filament.uid][t] = len(occupancies)
                    sc_binding_ts.heterologies[filament.uid][t] = \
                        len(np.where(filament_occupancy.donor_type[occupancies] == 'heterology')[0])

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

        """"
        #####################################################################
        #######                   SIMULATION PLOTS                    #######
        #####################################################################
        """

        df_sc_binding_ts = sc_binding_ts.to_pandas()
        df_sc_binding_ts.to_csv(dir_ts + '/timeseries_' + simu_id + '_cell_' + str(cell) + '.csv', sep='\t')

        if saver < 10:
            """ --- single cell timeseries plots --- """
            simple_plot(x=np.arange(sim_protocol.num_time_step),
                        y=np.asarray(list(sc_binding_ts.heterologies.values())),
                        xlab='time (no. unit)',
                        ylab='heterologies (nts)',
                        labels=['500', '1000', '2000'],
                        figsize=(16, 12),
                        export_name=dir_plot + '/heterologies_' + str(cell) + '.png')
            saver += 1

    # go next cell
    df_pop_time_series = pop_time_series.to_pandas()
    df_pop_time_series = df_pop_time_series.round({'prob_detect_all': 4, 'prob_detect_zip': 4})
    df_pop_time_series.to_csv(dir_simu + '/population_timeseries' + '.csv', sep='\t')

    simple_plot(x=np.arange(sim_protocol.num_time_step),
                y=np.asarray(list(pop_time_series.prob_detect_all.values())),
                labels=['500', '1000', '2000'],
                title='Aggregated time series for all homologies',
                xlab='time (no. unit)',
                ylab='Probability of detection',
                figsize=(16, 12),
                export_name=dir_plot + '/population_timeseries' + '_homologies')

    simple_plot(x=np.arange(sim_protocol.num_time_step),
                y=np.asarray(list(pop_time_series.prob_detect_zip.values())),
                labels=['500', '1000', '2000'],
                title='Aggregated time series for zipped homologies only',
                xlab='time (no. unit)',
                ylab='Probability of detection',
                figsize=(16, 12),
                export_name=dir_plot + '/population_timeseries' + '_invasion')

    for f_uid in filaments_uid:
        chromosome_contacts.contacts[f_uid] = np.divide(chromosome_contacts.contacts[f_uid], sim_protocol.nb_cells)
        df_chromosome_contacts = chromosome_contacts.to_pandas(f_uid)
        df_chromosome_contacts.to_csv(dir_simu + '/contact_bins_' + str(f_uid)+'.csv', sep='\t', index=False)

        heatmap(finput=dir_simu + '/contact_bins_' + str(f_uid)+'.csv',
                foutput=dir_plot + '/heatmap_contact_bins_' + str(f_uid) + '.jpg',
                filter=(1 + 0.001*int(f_uid))/sim_protocol.nb_cells,
                dpi=300,
                cmap='crest')

    if sim_protocol.progressbar:
        n_pbar.close()
        c_pbar.close()
        f_pbar.close()
        t_pbar.close()

    print('\n')
    print('JOB DONE')
    print('\n')
