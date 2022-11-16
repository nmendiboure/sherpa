#! /usr/bin/env python3

import numpy as np
import pickle
import os
import shutil
import subprocess
from tqdm.auto import tqdm
from time import sleep
from collections import Counter

from utils.tools import is_debug, save_logfile
from utils.preprocess import contacts_bins_format
from simulation.plots import simple_plot, heatmap, boxplot
from simulation.core.core import genome_wide_sei, is_extendable, invasion, trigger_extension
from simulation.core.tethering import tethering
from simulation.core.disruption import fragment_disruption, dloop_disruption
from simulation.proteins import RAD51, RAD54
from simulation.genome import Genome, Filament, MicroHomology
from simulation.experiment import Protocol, PopTimeSeries, BindingTimeSeries,\
    FilamentContactBins, DloopContactBins

"""
##########################################################################################################
#######                                     IMPORT DATA                                            #######
##########################################################################################################
"""

#   If Filament and Genome object have already been generated in the preprocessing main function
#   you can import the outputs of these preprocessing as binary stored object called 'pickle'.
#   Otherwise, it is Highly recommended to go in the utils.preprocess file and generate these files
#   before running this main script.

with open('./data/LYS2/Pickle/yeast_genome_object.pickle', 'rb') as file0:
    yeast_genome = pickle.load(file0)
    if yeast_genome.__class__ == Genome:
        print('Pickle : Successful importation of the Yeast genome')


# with open('./data/LYS2/Pickle/L500_filament_object.pickle', 'rb') as file1:
#     L500 = pickle.load(file1)
#     if L500.__class__ == Filament and L500.microhomologies[0].__class__ == MicroHomology:
#         print('Pickle : Successful importation of L500 filament')
#
# filaments_list = [L500]
# filaments_uid = [L500.uid]


with open('./data/LYS2/Pickle/LY_filament_object.pickle', 'rb') as file1:
    LY = pickle.load(file1)
    if LY.__class__ == Filament and LY.microhomologies[0].__class__ == MicroHomology:
        print('Pickle : Successful importation of LY filament')

filaments_list = [LY]
filaments_uid = [LY.uid]


#   Load contact matrix which has also been preprocessed.
#   It is a concatenation of 1) Hi-C contact matrix between DSB break site and other bins in the genome
#   and 2) the number of occurrence for each microhomologies of the filament
#   in the genome wide (generally segment of 8 nts)

contact_bin_matrix, bins_to_idx, bins_to_freq = contacts_bins_format(
    hic_contacts="./data/LYS2/LeftDSB_contacts_100000_110000_10kb.tsv",
    mh_bins_occurrences="./data/LYS2/microhomologies_bins_occurrences.csv",
    bin_size=10000)

#   We have three dictionaries :
#   bins_to_idx : for instance 'chr1_0_10000' -> 0, 'chr1_10000_1_20000' -> 1 etc ..
#   bins_to_freq : the contact frequency between the filament and the genome bins
#       for instance : 'chr1_0_10000' -> 0.000239, 'chr1_10000_1_20000' -> 0.0000596
#   idx_to_bins : bins_to_idx but keys become values and values become keys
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
    profiler = True

    """
    ##########################################################################################################
    #######                                      PARAMETERS                                            #######
    ##########################################################################################################
    """
    #   Define all parameters uses in the simulation such as probabilities, number of time steps etc ...
    #   All parameters are stored into a Protocol object
    sim_protocol = Protocol(progressbar=True,
                            seed=7,
                            num_time_step=1200,
                            nb_cells=1,
                            kon=0.8,
                            koff1=0.2,
                            koff2=0.005,
                            ke1=0.000,
                            ke2=0.0000,
                            nb_rad54=8,
                            nb_rdh54=2,
                            mismatches=2,
                            crosslink_density=800)

    #   Choose a random seed, if None, the randoms process with changes at each running time
    #   If the seed is fixed, every running try will be the same (very useful for debugging)
    np.random.seed(sim_protocol.seed)

    #   Initialize the progressbars
    #   Disable the progressbar if the simulation is running in debug mode
    c_pbar, f_pbar, t_pbar, n_pbar = (range(0) for _ in range(4))
    if is_debug() and sim_protocol.progressbar is True:
        sim_protocol.progressbar = False
        profiler = False

    if profiler:
        import cProfile
        profiler = cProfile.Profile()
        profiler.enable()

    """
    #####################################################################
    #######                BUILDING DIRECTORY                     #######
    #####################################################################
    """

    #   Construct all the needed directories to stored data and results
    #   By default the name / id of the simulation is the concatenation
    #   of its main parameters values
    dir_rec = './data/records/'
    if not os.path.exists(dir_rec):
        os.makedirs(dir_rec)

    if not os.path.exists('./data/yeast-genome/'):
        bashCommand = "tar jxvf ./yeast-genome.tar.bz2 -C ./data/"
        process = subprocess.Popen(bashCommand.split(), stdout=subprocess.PIPE)
        output, error = process.communicate()

    simu_id = '{0}_{1}_{2}_{3}_{4}_{5}'.format(str(sim_protocol.num_time_step),
                                               str(sim_protocol.nb_cells),
                                               str(sim_protocol.kon),
                                               str(sim_protocol.koff1),
                                               str(sim_protocol.koff2),
                                               str(sim_protocol.mismatches))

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

    save_logfile(path=dir_simu, protocol=sim_protocol)

    """
    #####################################################################
    #######                 CREATE RECORDING OBJECTS              #######
    #####################################################################
    """
    #   Initialize PopTimeSeries object for aggregated individual trajectories
    #   Initialize FilamentContactBins object to stored contact between filament and bins over time
    pop_time_series = PopTimeSeries(timepoints=sim_protocol.num_time_step,
                                    lengths=filaments_uid,
                                    prob_detect={})

    filament_contacts = FilamentContactBins(timepoints=sim_protocol.num_time_step,
                                            bins=list(bins_to_idx.keys()),
                                            lengths=filaments_uid)

    dloop_contacts = DloopContactBins(bins=list(bins_to_idx.keys()),
                                      cells=sim_protocol.nb_cells,
                                      lengths=filaments_uid)
    
    #   Proper creation and separation of data stored for each filament,
    #   if we are running the script for multiple filament
    filament_contacts.initialisation()
    dloop_contacts.initialisation()
    pop_time_series.initialisation()

    #   Create a variable "celltracker" to track the id of the current cell
    #   Create a variable "saver", that keeps track of how many individual simulations you want to save ;
    celltracker = 0
    saver = 0

    """
    #####################################################################
    #######                 PROGRESS BARS TQDM                    #######
    #####################################################################
    """

    if sim_protocol.progressbar:
        #  Whole simulation Progressbar
        n_pbar = tqdm(total=sim_protocol.nb_cells * len(filaments_list) * sim_protocol.num_time_step,
                      position=0,
                      desc='Simulation',
                      leave=True,
                      colour='yellow',
                      bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

        #  Cell Progressbar
        c_pbar = tqdm(total=sim_protocol.nb_cells,
                      position=1,
                      desc='Cell',
                      leave=True,
                      colour='green',
                      bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

        #  Filament Progressbar
        f_pbar = tqdm(total=len(filaments_list),
                      position=2,
                      desc='Filament',
                      leave=True,
                      colour='blue',
                      bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

        #  Time step Progressbar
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
    #   The simulation is in the form :
    #       for each cell in cells:
    #           for each filament in filaments:
    #               for t in timestep:
    #                   run

    """ --- FOR EACH CELL --- """
    for cell in range(sim_protocol.nb_cells):
        #   Initialize a BindingTimeSeries to record for a certain number of cell,
        #   their individual trajectories, such as number of homologies/hetetologies
        #   or average length of dloop size etc ...
        sc_binding_ts = BindingTimeSeries(timepoints=sim_protocol.num_time_step,
                                          lengths=filaments_uid,
                                          bound={},
                                          heterologies={},
                                          homologies={})

        for ll in filaments_uid:
            sc_binding_ts.bound[ll] = np.zeros(sim_protocol.num_time_step, dtype=int)
            sc_binding_ts.heterologies[ll] = np.zeros(sim_protocol.num_time_step, dtype=int)
            sc_binding_ts.homologies[ll] = np.zeros(sim_protocol.num_time_step, dtype=int)

        """ --- FOR EACH FRAGMENT --- """
        if sim_protocol.progressbar:
            f_pbar.reset()
        for filament in filaments_list:

            """
            #####################################################################
            #######           INITIALIZE NUCLEO FILAMENT PROTEINS         #######
            #####################################################################
            """

            #   sei = single end invasion
            #   sei_binding_tries: number of possible microhomologies ( of 8 nts) we can plit our filament of size N
            sei_bindings_tries = np.int64(np.floor((filament.length - 7) / 8))

            #   Created RAD51 object that stores a lot of information concerning the filament and its contacts
            #   Created a RAD54 that contains in fact both information concerning RAD54 and RDH54, and
            #   information about formed Dloop
            occupied_rad51 = RAD51(filament=filament)
            occupied_rad54 = RAD54(nb_rad54=sim_protocol.nb_rad54, nb_rdh54=sim_protocol.nb_rdh54)

            #   All the rad54 and rdh54 have to placed randomly along the filament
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
                    #   If the filament shares homology somewhere in the genome,
                    #   it will try to extend the fragment that is already bound to form bigger and stronger fragment
                    #   This will only work if the fragment has been previously classified as
                    #       extendable by the 'is_extendable' function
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
                #   Search for every free site on the filament if we can bind another microhomology
                occupied_rad51 = genome_wide_sei(rad51=occupied_rad51,
                                                 rad54=occupied_rad54,
                                                 initial_binding_tries=sei_bindings_tries,
                                                 filament=filament,
                                                 kon=sim_protocol.kon,
                                                 bins_matrix=contact_bin_matrix,
                                                 idx_to_bins=idx_to_bins)

                #   For each new bound microhomologies, we look if they are extendable, at least for pattern of
                #       x (parameters 'extendable_size') nts at both right and left of the newly bound microhomologies
                #   We are allowing a certain number of mismatches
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

                #   As there is a probability of association called Kon into the function genome_wide_sei,
                #   there is also a probability of dissociation called Koff  (1)
                #   This probability changes according the size of the bound fragment and the number
                #   of homologies that it contains.
                occupied_rad51 = fragment_disruption(rad51=occupied_rad51,
                                                     koff1=sim_protocol.koff1)

                """
                #####################################################################
                #######      GENOME INVASION / DLOOP FORMATION  /  KOFF2      #######
                #####################################################################
                """
                #   When we get a longer enough fragment bound to the filament and that this one is
                #   'touching' a rad54, motor protein, it will trigger the formation of a dloop.
                #   For the moment there is few rules:
                #       - Only rad54 can move
                #       - rad54 only move from 3' to 5'
                #       - rad54 movement are stopped if it encounters a rdh54, another rad54,
                #           or a too high number of mismatches
                occupied_rad51, occupied_rad54 = invasion(rad51=occupied_rad51,
                                                          rad54=occupied_rad54,
                                                          current_timestep=t)

                #   In the same way we have koff (1) to disrupt and regulates microhomologies binding and fragment
                #   extensions, we now have koff (2) which acts similar but only over the dloop, also called zipped
                #   fragment, because there are stronger, and thus it's harder to disrupt than no zipped fragment.
                #   Generally, koff2 << koff1
                occupied_rad51, occupied_rad54 = dloop_disruption(rad51=occupied_rad51,
                                                                  rad54=occupied_rad54,
                                                                  koff2=sim_protocol.koff2)

                """
                #####################################################################
                #######              PROBABILITY OF DETECTION                 #######
                #####################################################################
                """
                #   probability of detection, as attribute of the PopTimeSeries object,
                #   makes the links with the experimental results of DLC and maybe DLE
                #   We arbitrary choose a crosslink density of 500 nts
                prob_detection = 0
                if occupied_rad51.state != 'unbound':
                    prob_detection = len(np.where(occupied_rad51.invasion_status == 'yes')[0])
                    prob_detection /= sim_protocol.crosslink_density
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
                            filament_contacts.contacts[filament.uid][t][ctc_idx] += current_contacts[ctc]

                    if len(occupied_rad54.dloops) > 0:
                        new_dloop_bins = []
                        for dlp in list(occupied_rad54.dloops.values()):
                            if dlp.creation_time == t:
                                new_dloop_bins.append(dlp.donor_bin)
                        new_dloop_bins_freq = dict(Counter(new_dloop_bins))
                        for bn, freq in new_dloop_bins_freq.items():
                            idx = bins_to_idx[bn]
                            dloop_contacts.dloop_counter[filament.uid][cell, idx] += freq

                """
                #####################################################################
                #######       PROBABILITY OF STARTING EXTENSION    / KE1-2    #######
                #####################################################################
                """

                #   If there is a dloop at the very end of the filament, i.e, a terminal dloop,
                #   There is a probability KE1 to interrupt the homology search process and start
                #   to mend the filament at its end

                #   If the end of the filament isn't zipped or doesn't belong t a dloop, we still look if there are no
                #   other dloop formed in front of the end, i.e, internal dloop.
                #   If it is the case, there is a probability KE2 to interrupt the homology search process
                #   and start to mend the filament at this specific internal site
                #   In that case, remaining part of the filament beyond the selected dloop are cut and the filament is
                #   elongated over its donor

                extension_site = trigger_extension(rad54=occupied_rad54,
                                                   ke1=sim_protocol.ke1,
                                                   ke2=sim_protocol.ke2)

                if len(extension_site) > 0:
                    if sim_protocol.progressbar:
                        n_pbar.update(sim_protocol.num_time_step - t)
                        t_pbar.update(sim_protocol.num_time_step - t)
                        sleep(0.0001)
                    break

                """
                #####################################################################
                #######                      RECORDING DATA                   #######
                #####################################################################
                """

                if saver < 9:
                    occupancies = np.where(occupied_rad51.bound_status == 'yes')[0]
                    sc_binding_ts.bound[filament.uid][t] = len(occupancies)
                    sc_binding_ts.heterologies[filament.uid][t] = \
                        len(np.where(occupied_rad51.bound_type[occupancies] == 'heterology')[0])
                    sc_binding_ts.homologies[filament.uid][t] = \
                        len(np.where(occupied_rad51.bound_type[occupancies] == 'homology')[0])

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

        if saver < 9:
            """ --- single cell timeseries plots --- """
            #   Plot the total number of bounds on the filament over time
            simple_plot(x=np.arange(sim_protocol.num_time_step),
                        y=np.asarray(list(sc_binding_ts.bound.values())),
                        x_lab='time (no. unit)',
                        y_lab='bounds (nts)',
                        labels=filaments_uid,
                        fig_size=(22, 12),
                        export_name=dir_plot + '/bounds_cell_#' + str(cell) + '.png')

            #   Plot the number of heterologies over time
            simple_plot(x=np.arange(sim_protocol.num_time_step),
                        y=np.asarray(list(sc_binding_ts.heterologies.values())),
                        x_lab='time (no. unit)',
                        y_lab='heterologies (nts)',
                        labels=filaments_uid,
                        fig_size=(22, 12),
                        export_name=dir_plot + '/heterologies_cell_#' + str(cell) + '.png')

            #   Plot the number of homologies over time
            simple_plot(x=np.arange(sim_protocol.num_time_step),
                        y=np.asarray(list(sc_binding_ts.homologies.values())),
                        x_lab='time (no. unit)',
                        y_lab='homologies (nts)',
                        labels=filaments_uid,
                        fig_size=(22, 12),
                        export_name=dir_plot + '/homologies_cell_#' + str(cell) + '.png')
            saver += 1

    # go next cell

    if profiler:
        profiler.disable()
        profiler.dump_stats(simu_id + '.prof')

    df_pop_time_series = pop_time_series.to_pandas()
    df_pop_time_series = df_pop_time_series.round({'prob_detect': 4})
    df_pop_time_series.to_csv(dir_simu + '/population_timeseries' + '.csv', sep='\t')

    simple_plot(x=np.arange(sim_protocol.num_time_step),
                y=np.asarray(list(pop_time_series.prob_detect.values())),
                labels=filaments_uid,
                title='Aggregated time series for homologies',
                x_lab='time (no. unit)',
                y_lab='Probability of detection',
                fig_size=(22, 12),
                export_name=dir_plot + '/population_timeseries' + '_homologies')

    for f_uid in filaments_uid:
        filament_contacts.contacts[f_uid] = np.divide(filament_contacts.contacts[f_uid], sim_protocol.nb_cells)
        df_filament_contacts = filament_contacts.to_pandas(f_uid)
        df_filament_contacts.to_csv(dir_simu + '/filament_contact_bins_' + str(f_uid)+'.csv', sep='\t', index=False)

        heatmap(f_input=dir_simu + '/filament_contact_bins_' + str(f_uid)+'.csv',
                f_output=dir_plot + '/heatmap_filament_contact_bins_' + str(f_uid) + '.jpg',
                sieve=(1 + 0.001*int(f_uid))/sim_protocol.nb_cells,
                dpi=200,
                log_norm=True,
                cmap='crest',
                fig_size=(44, 22))

        df_dloop_contacts = dloop_contacts.to_pandas(f_uid)
        df_dloop_contacts.to_csv(dir_simu + '/dloop_contact_bins_' + str(f_uid)+'.csv', sep='\t', index=False)
        boxplot(data=df_dloop_contacts,
                save_name=dir_plot + '/boxplot_dloop_contact_bins_' + str(f_uid) + '.jpg',
                title='Number of dloops formed for each chromosome bin')

    if sim_protocol.progressbar:
        n_pbar.close()
        c_pbar.close()
        f_pbar.close()
        t_pbar.close()

    print('\n')
    print('JOB DONE')
    print('\n')
