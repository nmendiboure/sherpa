#!/home/$USER/miniconda3/envs/modeling/bin/python3

import numpy as np
import cProfile
import random
from tqdm.auto import tqdm
from time import sleep

import src.simulation as simu
import src.simulation.utils.records as records
from src.simulation.utils.preprocess import contacts_bins_format
from src.simulation.proteins import RAD51, RAD54
from src.simulation.genome import Genome, Filament, MicroHomology
from src.simulation.experiment import Batch, SimProtocol, PopTimeSeries, \
    BindingTimeSeries, FilamentContactBins, DloopContactBins

"""
################################################################################################
#######                                   IMPORT DATA                                    #######
################################################################################################
"""

data_dir = '../data/lys2/'
yeast_genome = simu.utils.tools.load_pickle(data_dir + 'pickle/yeast_genome_object.pickle')
if yeast_genome.__class__ == Genome:
    print('pickle : Successful importation of the Yeast genome')
LY = simu.utils.tools.load_pickle(data_dir + 'pickle/LY_filament_object.pickle')
if LY.__class__ == Filament and LY.microhomologies[0].__class__ == MicroHomology:
    print('pickle : Successful importation of LY filament')


lys2_pos = np.array(['chr2_3to5_'+str(p) for p in np.arange(339258, 343437)], dtype='<U18')
lys2_bins = np.array(['chr2_330000_340000', 'chr2_340000_350000'], dtype='<U22')
filaments_list = [LY]
filaments_uid = [LY.uid]


#   Load contact matrix which has also been preprocessed.
#   It is a concatenation of 1) Hi-C contact matrix between DSB break site and other bins in the genome
#   and 2) the number of occurrence for each microhomologies of the filament
#   in the genome wide (generally segment of 8 nts)

contact_bin_matrix, bins_to_idx = contacts_bins_format(
    hic_contacts=data_dir + "LeftDSB_contacts_100000_110000_10kb.tsv",
    mh_bins_occurrences=data_dir + "microhomologies_bins_occurrences.csv",
    bin_size=10000)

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
seed = 771
timepoints = 1400
nb_cells = 1
crosslink_density = 800
microhomology_size = 8
singlecell_saver = 6
profiler = False
progressbar = True

if simu.utils.tools.is_debug():
    progressbar = False
    profiler = False

sim_protocol = SimProtocol(kon=0.9, koff1=0.1, koff2=0.05, ke1=0.005, ke2=0.005,
                           nb_rad54=8, nb_rdh54=2, mismatches=(2, 2))

sim_batch = Batch(simulations=[sim_protocol])
dir_batch = records.build_batch_dir(timepoints=timepoints,
                                    seed=seed,
                                    nb_cells=nb_cells,
                                    crosslink_density=crosslink_density)

#   Choose a random seed, if None, the randoms process with changes at each running time
#   If the seed is fixed, every running try will be the same (very useful for debugging)
np.random.seed(seed)
random.seed(seed)


#   Disable the progressbar if the simulation is running in debug mode
if simu.utils.tools.is_debug() and progressbar is True:
    progressbar = False
    profiler = False


"""
#################################################################################################
#################################################################################################
####### #######                                                                   ####### ####### 
#######                                    RUN SIMULATION                                 #######
####### #######                                                                   ####### ####### 
#################################################################################################
#################################################################################################
"""


if __name__ == '__main__':
    for sim_protocol in sim_batch.simulations:
        #   Start profiler if the user set it as True
        if profiler:
            profiler = cProfile.Profile()
            profiler.enable()

        #   for each simulation in batch
        """
        #####################################################################
        #######                 BUILDING SIMU DIRECTORY              #######
        #####################################################################
        """
        simu_id, dir_simu, dir_ts, dir_plot = records.build_simu_dir(dir_batch=dir_batch,
                                                                     protocol=sim_protocol)

        """
        #####################################################################
        #######                 CREATE RECORDING OBJECTS              #######
        #####################################################################
        """
        #   Initialize PopTimeSeries object for aggregated individual trajectories
        #   Initialize FilamentContactBins object to stored contact between filament and bins over time
        pop_time_series = PopTimeSeries(timepoints=timepoints,
                                        lengths=filaments_uid,
                                        prob_detect={})

        filament_contacts = FilamentContactBins(timepoints=timepoints,
                                                bins=list(bins_to_idx.keys()),
                                                lengths=filaments_uid)

        dloop_contacts = DloopContactBins(timepoints=timepoints,
                                          bins=list(bins_to_idx.keys()),
                                          cells=nb_cells,
                                          lengths=filaments_uid)

        #   Proper creation and separation of data stored for each filament,
        #   if we are running the script for multiple filament
        filament_contacts.initialisation()
        dloop_contacts.initialisation()
        pop_time_series.initialisation()

        """
        #####################################################################
        #######                 PROGRESS BARS TQDM                    #######
        #####################################################################
        """
        #   Initialize the progressbars
        c_pbar, f_pbar, t_pbar, n_pbar, p_pbar = (None for _ in range(5))
        if progressbar:
            #  Whole simulation Progressbar
            n_pbar = tqdm(total=nb_cells * len(filaments_list) * timepoints,
                          position=0,
                          desc='Simulation',
                          leave=True,
                          colour='yellow',
                          bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

            #  Cell Progressbar
            c_pbar = tqdm(total=nb_cells,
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
            t_pbar = tqdm(total=timepoints,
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
        for cell in range(nb_cells):
            #   Initialize a BindingTimeSeries to record for a certain number of cell,
            #   their individual trajectories, such as number of homologies/hetetologies
            #   or average length of dloop size etc ...
            sc_binding_ts = BindingTimeSeries(timepoints=timepoints,
                                              lengths=filaments_uid,
                                              bound={},
                                              heterologies={},
                                              homologies={})

            for ll in filaments_uid:
                sc_binding_ts.bound[ll] = np.zeros(timepoints, dtype=int)
                sc_binding_ts.heterologies[ll] = np.zeros(timepoints, dtype=int)
                sc_binding_ts.homologies[ll] = np.zeros(timepoints, dtype=int)

            """ --- FOR EACH FRAGMENT --- """
            if progressbar:
                f_pbar.reset()
            for filament in filaments_list:

                """
                #####################################################################
                #######           INITIALIZE NUCLEO FILAMENT PROTEINS         #######
                #####################################################################
                """

                #   sei = single end invasion
                #   sei_binding_tries: number of possible microhomologies ( of 8 nts)
                #   we can plit our filament of size N
                sei_bindings_tries = np.int64(np.floor((filament.length - 7) / microhomology_size))

                #   Created RAD51 object that stores a lot of information concerning the filament
                #   and its contacts.
                #   Created a RAD54 that contains in fact both information concerning RAD54 and RDH54, and
                #   information about formed Dloop
                occupied_rad51 = RAD51()
                occupied_rad54 = RAD54(nb_rad54=sim_protocol.nb_rad54, nb_rdh54=sim_protocol.nb_rdh54)

                #   All the rad54 and rdh54 have to placed randomly along the filament
                occupied_rad54.placement(filament.length)

                """ --- FOR EACH TIME STEP --- """
                if progressbar:
                    t_pbar.reset()
                for t in range(timepoints):
                    if len(occupied_rad51.fragments) > 0:
                        """
                        #####################################################################
                        #######           EXTEND FRAGMENTS THAT ARE EXTENDABLE        #######
                        #####################################################################
                        """
                        #   If the filament shares homology somewhere in the genome,
                        #   it will try to extend the fragment that is already bound
                        #   to form bigger and stronger fragment
                        #   This will only work if the fragment has been previously classified as
                        #       extendable by the 'pre_extension' function
                        occupied_rad51 = simu.core.extension(rad51=occupied_rad51,
                                                             rad54=occupied_rad54,
                                                             filament=filament,
                                                             genome=yeast_genome,
                                                             mismatches=sim_protocol.mismatches,
                                                             pattern_size=8)

                    """
                    #####################################################################
                    #######           GENOME WIDE SEARCH OF HOMOLOGIES            #######
                    #####################################################################
                    """

                    #   Search for every free site on the filament if we can bind another microhomology
                    occupied_rad51 = simu.core.genome_wide_sei(rad51=occupied_rad51,
                                                               rad54=occupied_rad54,
                                                               current_timestep=t,
                                                               initial_binding_tries=sei_bindings_tries,
                                                               filament=filament,
                                                               kon=sim_protocol.kon,
                                                               bins_matrix=contact_bin_matrix,
                                                               idx_to_bins=idx_to_bins)

                    #   For each new bound microhomologies, we look if they are extendable, at least for pattern of
                    #       x (parameters 'extendable_size') nts at both right
                    #       and left of the newly bound microhomologies
                    occupied_rad51 = simu.core.pre_extension(rad51=occupied_rad51,
                                                             filament=filament,
                                                             genome=yeast_genome,
                                                             mismatches_threshold=1,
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
                    occupied_rad51 = simu.core.fragment_disruption(rad51=occupied_rad51,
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
                    occupied_rad51, occupied_rad54 = simu.core.dloop_formation(rad51=occupied_rad51,
                                                                               rad54=occupied_rad54,
                                                                               meps=16,
                                                                               current_timestep=t)

                    #   In the same way we have koff (1) to disrupt and regulates microhomologies binding
                    #   and fragment extensions, we now have koff (2) which acts similar but only over the dloop,
                    #   also called zipped fragment, because there are stronger, and thus it's harder to disrupt
                    #   than no zipped fragment.
                    #   Generally, koff2 << koff1
                    occupied_rad51, occupied_rad54 = simu.core.dloop_disruption(rad51=occupied_rad51,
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
                    occupancies, heterologies, homologies = occupied_rad51.get_binding_stats(lys2_pos, lys2_bins)
                    prob_detection = homologies / crosslink_density
                    if prob_detection > 1:
                        prob_detection = 1
                    pop_time_series.prob_detect[filament.uid][t] += prob_detection

                    """"
                    #####################################################################
                    #######           CHROMOSOME CONTACT BINS DATAFRAME           #######
                    #####################################################################
                    """
                    current_filament_contacts = occupied_rad51.get_contact_bins()
                    if len(current_filament_contacts) > 0:
                        for ctc in list(current_filament_contacts.keys()):
                            if ctc != 'null':
                                ctc_idx = bins_to_idx[ctc]
                                filament_contacts.contacts[filament.uid][t][ctc_idx] += current_filament_contacts[ctc]

                        if len(occupied_rad54.dloops) > 0:
                            for dlp in list(occupied_rad54.dloops.values()):
                                ctc_idx = bins_to_idx[dlp.donor_bin]
                                if dlp.creation_time == t:
                                    dloop_contacts.dloop_counter[filament.uid][cell, ctc_idx] += 1
                                    dloop_contacts.dloop_size[filament.uid][dlp.donor_bin].append(dlp.size)
                                dloop_contacts.contacts[filament.uid][t][ctc_idx] += dlp.size
                    """
                    #####################################################################
                    #######       PROBABILITY OF STARTING EXTENSION    / KE1-2    #######
                    #####################################################################
                    """

                    #   If there is a dloop at the very end of the filament, i.e, a terminal dloop,
                    #   There is a probability KE1 to interrupt the homology search process and start
                    #   to mend the filament at its end

                    #   If the end of the filament isn't zipped or doesn't belong t a dloop,
                    #   we still look if there are no other dloop formed in front of the end, i.e, internal dloop.
                    #   If it is the case, there is a probability KE2 to interrupt the homology search process
                    #   and start to mend the filament at this specific internal site
                    #   In that case, remaining parts of the filament beyond the selected dloop
                    #   are cut and the filament is elongated over its donor

                    extension_site = simu.core.trigger_extension(rad54=occupied_rad54,
                                                                 ke1=sim_protocol.ke1,
                                                                 ke2=sim_protocol.ke2)

                    if len(extension_site) > 0:
                        if progressbar:
                            n_pbar.update(timepoints - t)
                            t_pbar.update(timepoints - t)
                            sleep(1e-5)
                        break

                    """
                    #####################################################################
                    #######                      RECORDING DATA                   #######
                    #####################################################################
                    """

                    sc_binding_ts.bound[filament.uid][t] = occupancies
                    sc_binding_ts.heterologies[filament.uid][t] = heterologies
                    sc_binding_ts.homologies[filament.uid][t] = homologies

                    if progressbar:
                        if t % 10 == 0:
                            t_pbar.update(10)
                            sleep(1e-6)
                        n_pbar.update(1)
                        sleep(1e-8)

                #   go next time step
                if progressbar:
                    f_pbar.update(1)
                    sleep(1e-4)

            #   go next filament
            if progressbar:
                c_pbar.update(1)
                sleep(1e-4)

            """
            ################################################################################
            #######                             PLOTS                                #######
            ################################################################################
            """

            """
            #####################################################################
            #######             SIMULATION SINGLE PLOTS                   #######
            #####################################################################
            """
            df_sc_binding_ts = sc_binding_ts.to_pandas()
            df_sc_binding_ts.to_csv(dir_ts + '/timeseries_' + simu_id + '_cell_' + str(cell) + '.csv', sep='\t')

            if cell < singlecell_saver:
                """ --- single cell timeseries plots --- """
                simu.plots.plot_simulation_individual_timeseries(single_cell_timeseries=sc_binding_ts,
                                                                 timepoints=timepoints,
                                                                 cell_id=cell,
                                                                 labels=filaments_uid,
                                                                 dir_plot=dir_plot)
        #   go next cell
        #   End
        if profiler:
            profiler.disable()
            profiler.dump_stats(dir_batch + simu_id + '.prof')

        if progressbar:
            n_pbar.close()
            c_pbar.close()
            f_pbar.close()
            t_pbar.close()

        """
        #####################################################################
        #######             SIMULATION AGGREGATED PLOTS               #######
        #####################################################################
        """
        print('\n')
        print(' -- Simulation output processing -- ')
        print('\n')
        if progressbar:
            #  Plots step Progressbar
            p_pbar = tqdm(total=4*len(filaments_list)+1,
                          position=0,
                          desc='Plot',
                          leave=True,
                          colour='magenta',
                          bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

        df_pop_time_series = pop_time_series.to_pandas()
        df_pop_time_series = df_pop_time_series.round({'prob_detect': 4})
        df_pop_time_series.to_csv(dir_simu + '/population_timeseries' + '.csv', sep='\t')
        simu.plots.plot_simulation_aggregated_timeseries(timepoints=timepoints,
                                                         poptimeseries=pop_time_series,
                                                         dir_plot=dir_plot,
                                                         labels=filaments_uid)

        if progressbar:
            p_pbar.update(1)
            sleep(1e-4)

        for f_uid in filaments_uid:
            filament_contacts.contacts[f_uid] = np.divide(filament_contacts.contacts[f_uid], nb_cells)
            df_filament_contacts = filament_contacts.to_pandas(f_uid)
            df_filament_contacts.to_csv(dir_simu + '/filament_contact_bins_' + str(f_uid)+'.csv',
                                        sep='\t', index=False)
            simu.plots.heatmap(df=df_filament_contacts,
                               save_name=dir_plot + '/heatmap_filament_contact_bins_' + str(f_uid) + '.jpg',
                               sieve=0, dpi=200, log_scale=False, cmap='crest', fig_size=(44, 22))

            if progressbar:
                p_pbar.update(1)
                sleep(1e-4)

            dloop_contacts.contacts[f_uid] = np.divide(dloop_contacts.contacts[f_uid], nb_cells)
            df_dloop_contacts = dloop_contacts.contacts_bins_to_pandas(f_uid)
            simu.plots.heatmap(df=df_dloop_contacts,
                               save_name=dir_plot + '/heatmap_dloop_contact_bins_' + str(f_uid) + '.jpg',
                               sieve=0, dpi=200, log_scale=False, cmap='crest', fig_size=(44, 22))

            if progressbar:
                p_pbar.update(1)
                sleep(1e-4)

            if np.max(dloop_contacts.dloop_counter[f_uid]) > 0:
                df_sum_contact_bins = dloop_contacts.sum_bins_contacts(f_uid)
                df_average_dloop_size_bins = dloop_contacts.get_average_dloop_size_per_bin(f_uid)
                simu.plots.plot_dloops_stats(df_count=df_sum_contact_bins,
                                             df_size=df_average_dloop_size_bins,
                                             dir_plot=dir_plot,
                                             filament_uid=f_uid)

            if progressbar:
                p_pbar.update(2)
                sleep(1e-4)

        if progressbar:
            p_pbar.close()

    #   Go next simulation

    print('\n')
    print('JOB DONE')
    print('\n')
