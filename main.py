#! /usr/bin/env python3

import numpy as np
import pandas as pd
import os
import shutil
from tqdm.auto import tqdm
from time import sleep
from collections import Counter

from simulation.core import genome_wide_sei, tethering, invasion
from simulation.proteins import RAD51, RAD54, RDH54
from simulation.genome import Fragment
from simulation.utils import is_debug, find_nearest, self_micros_format, contacts_bins_format
from simulation.plots import simple_plot, heatmap
from simulation.experiment import Protocol, PopTimeSeries, SummaryStats, BindingTimeSeries, Occupancies, ContactBins

"""
##########################################################################################################
#######                                     IMPORT DATA                                            #######
##########################################################################################################
"""

# genome-wide microhomology counts
with open('./data/LYS2/sequences.txt', 'r') as f:
    seq2000, seq1000, seq500 = f.readlines()
f.close()

seq2000 = str.lower(seq2000.split('\n')[0])
seq1000 = str.lower(seq1000.split('\n')[0])
seq500 = str.lower(seq500.split('\n')[0])

forward_sequences = pd.read_table("./data/LYS2/Occurrences_per_8bp_motif(for+rev_donor).txt", sep="\t", header=0)
microhomologies_patterns = forward_sequences['sequence'].to_numpy()
microhomologies_freq = forward_sequences['total'].to_numpy()

LY2000_self_micros = self_micros_format('LY2000')
L1000_self_micros = self_micros_format('L1000')
L500_self_micros = self_micros_format('L500')

contact_bin_matrix, bins_to_idx, bins_to_freq = contacts_bins_format(
    path_to_contacts="./data/LYS2/LeftDSB_contacts_100000_110000_10kb.tsv",
    path_to_bins="./data/LYS2/LY_occurences_per_8bp_with_bins.csv",
    bin_size=10000)
idx_to_bins = {v: k for k, v in bins_to_idx.items()}

LY = Fragment(sequence=seq2000,
              name='LY',
              uid='2000',
              length=len(seq2000),
              microhomologies=microhomologies_patterns,
              mh_occurrences=microhomologies_freq,
              mh_probs=microhomologies_freq / np.sum(microhomologies_freq),
              self_micros=LY2000_self_micros)

L = Fragment(sequence=seq1000,
             name='L',
             uid='1000',
             length=len(seq1000),
             microhomologies=microhomologies_patterns[0:len(seq1000) - 7],
             mh_occurrences=microhomologies_freq[0:len(seq1000) - 7],
             mh_probs=microhomologies_freq[0:len(seq1000) - 7] / np.sum(microhomologies_freq[0:len(seq1000) - 7]),
             self_micros=L1000_self_micros)

L500 = Fragment(sequence=seq500,
                name='L500',
                uid='500',
                length=len(seq500),
                microhomologies=microhomologies_patterns[0:len(seq500) - 7],
                mh_occurrences=microhomologies_freq[0:len(seq500) - 7],
                mh_probs=microhomologies_freq[0:len(seq500) - 7] / np.sum(microhomologies_freq[0:len(seq500) - 7]),
                self_micros=L500_self_micros)

fragments_list = [L500, L, LY]
fragments_uid = [L500.uid, L.uid, LY.uid]

del f, seq2000, seq1000, seq500, \
    forward_sequences, microhomologies_patterns, microhomologies_freq, \
    LY2000_self_micros, L1000_self_micros, L500_self_micros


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
    sim_protocol = Protocol(mode='bins',
                            progressbar=True,
                            seed=None,
                            num_time_step=600,
                            nb_cells=50,
                            tethering=4,
                            sw=400,
                            kon=0.8,
                            koff1=0.4,
                            koff2=0.1,
                            ke1=0.0001,
                            ke2=0.00001,
                            nb_rad54=12,
                            nb_rdh54=4)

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
                                    lengths=fragments_uid,
                                    prob_detect_all={},
                                    prob_detect_zip={})

    summary_stats = SummaryStats(first_time={}, twoh_time={})

    chromosome_contacts = ContactBins(timepoints=sim_protocol.num_time_step,
                                      bins=list(bins_to_idx.keys()),
                                      lengths=fragments_uid,
                                      contacts={})

    for ll in fragments_uid:
        pop_time_series.prob_detect_all[ll] = np.zeros(sim_protocol.num_time_step)
        pop_time_series.prob_detect_zip[ll] = np.zeros(sim_protocol.num_time_step)
        summary_stats.first_time[ll] = np.zeros(sim_protocol.nb_cells, dtype=int)
        summary_stats.twoh_time[ll] = np.zeros(sim_protocol.nb_cells, dtype=int)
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
        n_pbar = tqdm(total=sim_protocol.nb_cells * len(fragments_list) * sim_protocol.num_time_step,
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

        f_pbar = tqdm(total=len(fragments_list),
                      position=2,
                      desc='Fragment',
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
                                          lengths=fragments_uid,
                                          bound={},
                                          heterologies={})  # Over the course of an invasion round
        for ll in fragments_uid:
            sc_binding_ts.bound[ll] = np.zeros(sim_protocol.num_time_step, dtype=int)
            sc_binding_ts.heterologies[ll] = np.zeros(sim_protocol.num_time_step, dtype=int)
        del ll

        """ --- FOR EACH FRAGMENT --- """
        if sim_protocol.progressbar:
            f_pbar.reset()
        for fragment in fragments_list:

            """"
            #####################################################################
            #######           INITIALIZE NUCLEO FILAMENT PROTEINS         #######
            #####################################################################
            """
            sei_bindings_tries = np.int64(np.floor((fragment.length - 7) / 8))
            occupied_rad51 = RAD51()
            occupied_rad54 = RAD54(nb_prot=sim_protocol.nb_rad54)
            occupied_rdh54 = RDH54(nb_prot=sim_protocol.nb_rdh54)
            occupied_rad54.placement(fragment.length)
            occupied_rdh54.placement(occupied_rad54.positions, fragment.length)

            firster = 0  # FIRST TIME AN HOMOLOGY WITH THE DONOR IS FOUND
            twoh = 0  # TIME AT WHICH WE HAVE AT LEAST 200 HOMOLOGY WITH DONOR
            start_invasion = 'NOGO'  # GREEN LIGHT TO ENGAGE INVASION AND DLOOP FORMATION

            lys2_occupancy = Occupancies(bp=np.arange(fragment.length, dtype=int),
                                         bound=np.array(np.repeat('no', fragment.length), dtype='<U8'),
                                         id=np.array(np.repeat('heterology', fragment.length), dtype='<U16'),
                                         invaded=np.array(np.repeat('no', fragment.length), dtype='<U8'))

            """ --- FOR EACH TIME STEP --- """
            if sim_protocol.progressbar:
                t_pbar.reset()
            for t in range(sim_protocol.num_time_step):
                if occupied_rad51.state != 'unbound':
                    """"
                    #####################################################################
                    #######           TETHERING / MICRO-HOMOLOGIZER               #######
                    #####################################################################
                    """

                    if len(occupied_rad51.donor_invasion) != Counter(occupied_rad51.donor_invasion)['H']:
                        new_bindings = tethering(rad51_state=occupied_rad51,
                                                 current_fragment=fragment,
                                                 mode=sim_protocol.mode,
                                                 kon=sim_protocol.kon,
                                                 window=sim_protocol.sw,
                                                 bindings_per_tethering=sim_protocol.tethering)

                        occupied_rad51.donor_invasion = np.append(occupied_rad51.donor_invasion,
                                                                  new_bindings.donor_invasion)

                        occupied_rad51.lys2_microhomology = np.append(occupied_rad51.lys2_microhomology,
                                                                      new_bindings.lys2_microhomology)
                        if sim_protocol.mode == 'bins':
                            occupied_rad51.genome_bins = np.append(occupied_rad51.genome_bins,
                                                                   new_bindings.genome_bins)

                """"
                #####################################################################
                #######           GENOME WIDE SEARCH OF HOMOLOGIES            #######
                #####################################################################
                """
                new_bindings = genome_wide_sei(initial_binding_tries=sei_bindings_tries,
                                               rad51_state=occupied_rad51,
                                               current_fragment=fragment,
                                               mode=sim_protocol.mode,
                                               kon=sim_protocol.kon,
                                               bins_matrix=contact_bin_matrix,
                                               idx_to_bins=idx_to_bins)

                if occupied_rad51.state == 'unbound':
                    occupied_rad51 = new_bindings
                    if len(new_bindings.lys2_microhomology > 0):
                        occupied_rad51.state = 'bound'

                else:
                    occupied_rad51.donor_invasion = np.append(occupied_rad51.donor_invasion,
                                                              new_bindings.donor_invasion)

                    occupied_rad51.lys2_microhomology = np.append(occupied_rad51.lys2_microhomology,
                                                                  new_bindings.lys2_microhomology)

                    if sim_protocol.mode == 'bins':
                        occupied_rad51.genome_bins = np.append(occupied_rad51.genome_bins,
                                                               new_bindings.genome_bins)

                if len(np.where(occupied_rad51.donor_invasion.astype('<U16') != 'H')[0]) > 0 and firster == 0:
                    summary_stats.first_time[fragment.uid][celltracker] = t
                    firster = 1

                """"
                #####################################################################
                #######          OCCUPANCY AFTER GENOME WIDE SEARCH           #######
                #####################################################################
                """

                if occupied_rad51.state != 'unbound':
                    for ii_lys in range(len(occupied_rad51.lys2_microhomology)):
                        nt = occupied_rad51.lys2_microhomology[ii_lys]
                        lys2_occupancy.bound[nt:nt + 8] = 'yes'
                        if occupied_rad51.donor_invasion[ii_lys].astype('<U16') != 'H':
                            lys2_occupancy.id[nt:nt + 8] = 'homology'
                    del ii_lys

                if len(np.where(lys2_occupancy.id == 'homology')[0]) >= 250:
                    start_invasion = 'GO'
                    if twoh == 0:
                        summary_stats.twoh_time[fragment.uid][celltracker] = t
                        twoh = 1
                else:
                    start_invasion = 'NOGO'

                """"
                #####################################################################
                #######          MICROHOMOLOGY MATCHES - KOFF1                #######
                #####################################################################
                """
                num_bound = len(occupied_rad51.donor_invasion)
                preserved = np.random.choice([False, True],
                                             size=num_bound,
                                             replace=True,
                                             p=[sim_protocol.koff1, 1 - sim_protocol.koff1])

                occupied_rad51.donor_invasion = occupied_rad51.donor_invasion[preserved]
                occupied_rad51.lys2_microhomology = occupied_rad51.lys2_microhomology[preserved]
                if sim_protocol.mode == 'bins':
                    occupied_rad51.genome_bins = occupied_rad51.genome_bins[preserved]

                if np.sum(~preserved) == num_bound:
                    occupied_rad51.state = 'unbound'

                """"
                #####################################################################
                #######          GENOME INVASION / DLOOP FORMATION            #######
                #####################################################################
                """
                if occupied_rad54.invasion_status.sum() < occupied_rad54.nb_prot and start_invasion == 'GO':
                    for ii, pos in enumerate(occupied_rad54.positions):
                        new_invasion = invasion(current_rad54=pos,
                                                current_fragment=fragment,
                                                donor_occupancy=lys2_occupancy,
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
                                target_fragment = np.arange(start, stop)
                                remove_rad51 = np.where(np.isin(occupied_rad51.lys2_microhomology, target_fragment))[0]

                                if len(remove_rad51) > 0:
                                    nearest_8nts_mh = find_nearest(occupied_rad51.lys2_microhomology, start)
                                    if nearest_8nts_mh in np.arange(start - 7, start):
                                        remove_rad51 = np.append(
                                            remove_rad51, np.where(
                                                occupied_rad51.lys2_microhomology == nearest_8nts_mh)[0])
                                        start = nearest_8nts_mh

                                    occupied_rad51.lys2_microhomology = np.delete(occupied_rad51.lys2_microhomology,
                                                                                  remove_rad51)

                                    occupied_rad51.donor_invasion = np.delete(occupied_rad51.donor_invasion,
                                                                              remove_rad51)

                                    if sim_protocol.mode == 'bins':
                                        occupied_rad51.genome_bins = np.delete(occupied_rad51.genome_bins,
                                                                               remove_rad51)

                                lys2_occupancy.bound[start:stop] = 'no'
                                lys2_occupancy.id[start:stop] = 'heterology'
                                lys2_occupancy.invaded[start:stop] = 'no'

                                occupied_rad54.invasion_status[ii_elt] = 0
                                occupied_rad54.invasion_size[ii_elt] = 0
                                del start, stop
                    del ii_elt

                if len(occupied_rad51.donor_invasion) == 0:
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
                            lys2_occupancy.bound[invasion_idx] = 'yes'
                            lys2_occupancy.id[invasion_idx] = 'homology'
                            lys2_occupancy.invaded[invasion_idx] = 'yes'
                    del ii

                """"
                #####################################################################
                #######              PROBABILITY OF DETECTION                 #######
                #####################################################################
                """
                prob_detection_all = 0
                prob_detection_zip = 0
                if occupied_rad51.state != 'unbound':
                    prob_detection_all = len(np.where(lys2_occupancy.id == 'homology')[0])
                    prob_detection_all /= 500

                    if sum(occupied_rad54.invasion_status) > 0:
                        prob_detection_zip = len(np.where(lys2_occupancy.invaded == 'yes')[0])
                        prob_detection_zip /= 500

                    if prob_detection_zip > 1:
                        prob_detection_zip = 1

                if prob_detection_all > 1:
                    prob_detection_all = 1

                pop_time_series.prob_detect_all[fragment.uid][t] += prob_detection_all
                pop_time_series.prob_detect_zip[fragment.uid][t] += prob_detection_zip

                """"
                #####################################################################
                #######           CHROMOSOME CONTACT BINS DATAFRAME           #######
                #####################################################################
                """

                if sim_protocol.mode == 'bins':
                    if len(occupied_rad51.genome_bins) > 0:
                        current_contacts = Counter(occupied_rad51.genome_bins)
                        for ctc in list(current_contacts.keys()):
                            ctc_idx = bins_to_idx[ctc]
                            chromosome_contacts.contacts[fragment.uid][t][ctc_idx] += current_contacts[ctc]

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
                    occupancies = np.where(lys2_occupancy.bound == 'yes')[0]
                    sc_binding_ts.bound[fragment.uid][t] = len(occupancies)
                    sc_binding_ts.heterologies[fragment.uid][t] = \
                        len(np.where(lys2_occupancy.id[occupancies] == 'heterology')[0])

                if sim_protocol.progressbar:
                    if t % 10 == 0:
                        t_pbar.update(10)
                        sleep(0.0001)
                    n_pbar.update(1)

            # go next time step
            if sim_protocol.progressbar:
                f_pbar.update(1)
                sleep(0.001)

        # go next fragment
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

    if sim_protocol.mode == 'bins':
        for f_uid in fragments_uid:
            chromosome_contacts.contacts[f_uid] = np.divide(chromosome_contacts.contacts[f_uid], sim_protocol.nb_cells)
            df_chromosome_contacts = chromosome_contacts.to_pandas(f_uid)
            df_chromosome_contacts.to_csv(dir_simu + '/contact_bins_' + str(f_uid)+'.csv', sep='\t', index=False)

            heatmap(finput=dir_simu + '/contact_bins_' + str(f_uid)+'.csv',
                    foutput=dir_plot + '/heatmap_contact_bins_' + str(f_uid) + '.jpg',
                    filter=2/sim_protocol.nb_cells,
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
