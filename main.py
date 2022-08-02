#! /usr/bin/env python3

import numpy as np
import pandas as pd
import os
import shutil
from tqdm.auto import tqdm
from time import sleep
from collections import Counter
from typing import Optional, Union

from simulation.proteins import RAD51, RAD54, RDH54
from simulation.genome import Fragment
from simulation.utils import varange, find_nearest
from simulation.plots import simple_plot
from simulation.experiment import Protocol, PopTimeSeries, SummaryStats, BindingTimeSeries, Occupancies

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

forward_sequences = pd.read_table("./data/LYS2/Occurrences_per_8bp_motif(for+rev_donor).txt",
                                  sep="\t",
                                  header=0)
microhomologies_patterns = forward_sequences['sequence'].to_numpy()
microhomologies_freq = forward_sequences['total'].to_numpy()

LY2000_self_micros = pd.read_table("./data/LYS2/LY2000_self-microhomologies.txt", sep='\t', header=0)
L1000_self_micros = pd.read_table("./data/LYS2/L1000_self-microhomologies.txt", sep='\t', header=0)
L500_self_micros = pd.DataFrame({'L500': ['attccaact', 'attccaact'], 'position1': [98, 319], 'position2': [319, 98]})

LY = Fragment(sequence=seq2000,
              name='LY',
              uid='2000',
              length=len(seq2000),
              microhomologies=microhomologies_patterns,
              mh_occurrences=microhomologies_freq,
              mh_probs=microhomologies_freq / np.sum(microhomologies_freq),
              self_micros=LY2000_self_micros.to_numpy().T)

L = Fragment(sequence=seq1000,
             name='L',
             uid='1000',
             length=len(seq1000),
             microhomologies=microhomologies_patterns[0:len(seq1000) - 7],
             mh_occurrences=microhomologies_freq[0:len(seq1000) - 7],
             mh_probs=microhomologies_freq[0:len(seq1000) - 7] / np.sum(microhomologies_freq[0:len(seq1000) - 7]),
             self_micros=L1000_self_micros.to_numpy().T)

L500 = Fragment(sequence=seq500,
                name='L500',
                uid='500',
                length=len(seq500),
                microhomologies=microhomologies_patterns[0:len(seq500) - 7],
                mh_occurrences=microhomologies_freq[0:len(seq500) - 7],
                mh_probs=microhomologies_freq[0:len(seq500) - 7] / np.sum(microhomologies_freq[0:len(seq500) - 7]),
                self_micros=L500_self_micros.to_numpy().T)

fragments_list = [L500, L, LY]
fragments_uid = [L500.uid, L.uid, LY.uid]

del f, seq2000, seq1000, seq500, \
    forward_sequences, microhomologies_patterns, microhomologies_freq, \
    LY2000_self_micros, L1000_self_micros, L500_self_micros

"""
##########################################################################################################
#######                                      PARAMETERS                                            #######
##########################################################################################################
"""
sim_protocol = Protocol(num_time_step=600,
                        nb_cells=3,
                        tethering=5,
                        search_window=500,
                        kon=0.8,
                        koff1=0.4,
                        koff2=0,
                        ke1=0,
                        ke2=0,
                        nb_rad54=0,
                        nb_rdh54=0)

"""
#########################################################################################################
#######                                      FUNCTIONS                                            #######
#########################################################################################################
"""

""""
#####################################################################
#######           FIND FREE / UN-OCCUPIED SITES               #######
#####################################################################
"""


def find_occupancies(rad51_state: RAD51,
                     current_fragment: Fragment,
                     additional_removals: Optional[np.array] = None,
                     lower_window: Optional[int] = -1,
                     upper_window: Optional[int] = 10 ** 6) -> np.array:
    indices = np.arange(current_fragment.length - 7)

    if rad51_state.state == "unbound":
        return indices

    pos_rm = varange(rad51_state.lys2_microhomology, 7)

    lw_rm, up_rm, add_rm = (np.array([], dtype=int) for _ in range(3))

    if additional_removals is not None:
        add_rm = varange(additional_removals, 7)

    if lower_window < 0:
        lower_window = 0
    lw_rm = np.arange(lower_window)

    if upper_window > current_fragment.length:
        upper_window = current_fragment.length
    up_rm = np.arange(upper_window, current_fragment.length)

    # pd.unique is faster than np.unique because it doesnt sort
    rm = pd.unique(np.concatenate([lw_rm, up_rm, pos_rm, add_rm]))
    rm = rm[np.where((rm >= 0) & (rm < len(indices)))[0]]
    new_indices = np.delete(indices, rm)

    return new_indices


""""
#####################################################################
#######          GENOME WIDE SEARCH FOR HOMOLOGY              #######
#####################################################################
"""


def genome_wide_sei(initial_binding_tries: np.int64,
                    rad51_state: RAD51,
                    current_fragment: Fragment,
                    kon: Union[int, float]) -> RAD51:
    # choose region of LY weighted by available microhomologies
    # don't let those already occupied be chosen

    open_sites = find_occupancies(rad51_state=rad51_state,
                                  current_fragment=current_fragment)  # indexes of unoccupied sites

    if len(open_sites) == 0:  # if all the sites are occupied
        return RAD51(bound=rad51_state.state,
                     strand=rad51_state.strand,
                     donor_invasion=np.array([], dtype='<U12'),
                     lys2_microhomology=np.array([], dtype=int))

    matches = np.array([], dtype=int)
    for binding_try in range(initial_binding_tries):
        if len(open_sites) == 1:
            # if there is only one available site,the last remaining site appends the vector matches
            matches = np.append(matches, open_sites)
        else:
            # We draw a site among those available which will be matched with an MH according to the respective
            # probabilities of the MHs :

            probs = current_fragment.mh_probs[open_sites] / np.sum(current_fragment.mh_probs[open_sites])
            matches = np.append(matches, np.random.choice(open_sites, replace=False, p=probs))

        # Where there is a match with an MH, we consider that the site concerned is no longer available, we remove it
        # from the index open.sites; To be sure that the next matches will not overlap with the previous ones,
        # we have to remove from the index the 7 positions upstream and downstream of the match.

        open_sites = np.delete(open_sites, np.where(np.isin(open_sites, np.arange(matches[-1] - 7, matches[-1] + 8))))
        if len(open_sites) == 0:
            break

    # Choose if/which binds; successes : list of sample position among the matches where the probability of
    # association is good enough to have a bound;
    successes = np.random.choice([True, False], replace=True, size=len(matches), p=[kon, 1 - kon])
    matches = matches[successes]

    if len(matches) == 0:
        # if no one match has a good enough probability Kon to be binding site ;
        return RAD51(bound=rad51_state.state,
                     strand='negative',
                     donor_invasion=np.array([], dtype='<U12'),
                     lys2_microhomology=np.array([], dtype=int))

    # Set IDs of each bound (Heterology (H) vs LYS);
    # If LYS, set as genomic position in + strand notation

    # id_probs : vector the matches which are among the self-MHs positions, divided by the total number of
    # apparitions in the genome for the MH itself;
    # identities : list of id (H or LYS) according the above id.probs for each match ;

    id_probs = np.array([], dtype=int)
    identities = np.array([], dtype='<U16')

    for ii_match, match in enumerate(matches):
        if match in current_fragment.self_micros:
            id_probs = np.append(id_probs, 2 / current_fragment.mh_occurrences[match])
        else:
            id_probs = np.append(id_probs, 1 / current_fragment.mh_occurrences[match])

        identities = np.append(identities,
                               np.random.choice(['H', 'LYS'], size=1,
                                                p=[np.max([0, 1 - id_probs[ii_match]]), id_probs[ii_match]]))

    # donor_ids : vector of extracted SE that invaded lys2 (and not heterology (H))
    donor_ids = matches[np.where(identities == 'LYS')[0]]
    if len(donor_ids) > 0:
        if len(np.where(np.isin(donor_ids, current_fragment.self_micros[1]))[0]) > 0:
            for index in np.where(np.isin(donor_ids, current_fragment.self_micros[1]))[0]:
                stochastic_kon = np.where(np.isin(current_fragment.self_micros[1], donor_ids[index]))
                stochastic_kon = np.int64(stochastic_kon[0][0])
                sampling_micros = np.array([current_fragment.self_micros[1][stochastic_kon],
                                            current_fragment.self_micros[2][stochastic_kon]])
                if current_fragment.self_micros.shape[0] >= 4:
                    if not np.isnan(current_fragment.self_micros[3][stochastic_kon]):
                        sampling_micros = np.append(sampling_micros, current_fragment.self_micros[3][stochastic_kon])
                donor_ids[index] = np.random.choice(sampling_micros, size=1)

    # 473927 - donor.ids : position of the last nt for the ly_sequence
    # in the chr II - position of the donor where the MH is "LYS"
    if len(identities[identities == 'LYS']) > 0:
        ii_id = 0
        for idx in np.where(identities == 'LYS')[0]:
            identities[idx] = str(473927 - donor_ids[ii_id])
            ii_id += 1

    if rad51_state.state != "unbound":
        # remove MH ids that have already been counted as donor
        remove = np.where((identities != 'H') & (np.in1d(identities, rad51_state.donor_invasion)))
        if len(remove) > 0:
            identities = np.delete(identities, remove)
            matches = np.delete(matches, remove)

    # LYS alignment or miss-alignments
    # for LYS, match to correct by heterology within lys already allowed
    return RAD51(bound=rad51_state.state,
                 strand='negative',
                 donor_invasion=identities,
                 lys2_microhomology=matches)


""""
#####################################################################
#######                MICROHOMOLOGIE TETHERING               #######
#####################################################################
"""


def tethering(rad51_state: RAD51,
              current_fragment: Fragment,
              kon: Union[int, float],
              window: int,
              bindings_per_tethering: int) -> RAD51:
    # correct_bindings : vector of indexes for the micro-homologies (LYS) donors
    correct_bindings = np.where(rad51_state.donor_invasion.astype('<U16') != 'H')[0]
    # new_bindings : deep copy of an empty occupied_rad51 ;
    new_bindings_rad51 = RAD51()

    if len(find_occupancies(rad51_state=rad51_state, current_fragment=current_fragment)) == 0:
        return new_bindings_rad51

    bindings = np.array([], dtype=int)
    for bindings_index in correct_bindings:
        # if all the sites are occupied once we add the binding has additional removals :
        if len(bindings) > 0:
            if len(find_occupancies(rad51_state=rad51_state,
                                    current_fragment=current_fragment,
                                    additional_removals=bindings)) == 0:
                break
        else:
            if len(find_occupancies(rad51_state=rad51_state,
                                    current_fragment=current_fragment)) == 0:
                break

        # current_selocus : index of a lys2_microhomology;
        current_selocus = rad51_state.lys2_microhomology[bindings_index]

        if len(bindings) <= 0:
            additionals = None
        else:
            additionals = bindings

        # We look if we have available open sites around the current MH locus, i.e. into the search windows around it;
        open_sites = find_occupancies(rad51_state=rad51_state,
                                      current_fragment=current_fragment,
                                      lower_window=current_selocus - window,
                                      upper_window=current_selocus + window,
                                      additional_removals=additionals)

        if len(open_sites) <= 0:
            continue
        else:
            current_bindings = np.array([], dtype=int)
            # Here we want for each tethering, bound an open site located in the search window of our current locus
            for j in range(bindings_per_tethering):
                if len(open_sites) == 1:
                    yy = np.random.uniform(0, 1)
                    if yy <= kon:
                        current_bindings = np.append(current_bindings, open_sites)
                else:
                    candidate = np.random.choice(open_sites, size=1)
                    yy = np.random.uniform(0, 1)
                    if yy <= kon:
                        current_bindings = np.append(current_bindings, candidate)

                # We have to remove the candidate from the open sites and the 7 positions upstream and downstream it ;
                if len(current_bindings) > 0:
                    open_sites = np.delete(open_sites,
                                           np.where(
                                               np.isin(
                                                   open_sites, np.array(
                                                       np.arange(current_bindings[-1] - 7, current_bindings[-1] + 8)))))

                    if len(open_sites) == 0:
                        break
            bindings = np.append(bindings, current_bindings)

    donor_ids = bindings
    if len(donor_ids) > 0:
        if len(np.where(np.isin(donor_ids, current_fragment.self_micros[1]))[0]) > 0:
            for index in np.where(np.isin(donor_ids, current_fragment.self_micros[1]))[0]:
                stochastic_kon = np.where(np.isin(current_fragment.self_micros[1], donor_ids[index]))
                stochastic_kon = np.int64(stochastic_kon[0][0])
                sampling_micros = np.array([current_fragment.self_micros[1][stochastic_kon],
                                            current_fragment.self_micros[2][stochastic_kon]])
                if current_fragment.self_micros.shape[0] >= 4:
                    if not np.isnan(current_fragment.self_micros[3][stochastic_kon]):
                        sampling_micros = np.append(sampling_micros, current_fragment.self_micros[3][stochastic_kon])
                donor_ids[index] = np.random.choice(sampling_micros, size=1)

    identities = 473927 - donor_ids

    new_bindings_rad51.lys2_microhomology = np.append(new_bindings_rad51.lys2_microhomology, bindings)
    new_bindings_rad51.donor_invasion = np.append(new_bindings_rad51.donor_invasion, identities)

    if rad51_state.state != "unbound" and len(new_bindings_rad51.donor_invasion) > 0:
        # remove MH ids that have already been counted as donor
        remove = np.where((new_bindings_rad51.donor_invasion.astype('<U16') != 'H')
                          & (np.isin(new_bindings_rad51.donor_invasion, rad51_state.donor_invasion)))[0]
        if len(remove) > 0:
            new_bindings_rad51.donor_invasion = np.delete(new_bindings_rad51.donor_invasion, remove)
            new_bindings_rad51.lys2_microhomology = np.delete(new_bindings_rad51.lys2_microhomology, remove)

    return new_bindings_rad51


""""
#####################################################################
#######          INVASION / ZIPPING / DLOOP FORMATION         #######
#####################################################################
"""


def invasion(current_rad54: int,
             donor_occupancy: Occupancies,
             current_fragment: Fragment,
             positions_rad54: list[int],
             positions_rdh54: list[int],
             basal_zip_length: int = 8) -> Union[tuple[int, int], None]:
    if donor_occupancy.id[current_rad54] != 'homology':
        return None

    # initialize the portion of nts to zip ;
    # start : current rad54 ;
    # stop : nearest rad54 or rdh54 from the start position ;
    # invaded_fragment : sequence of nts between start and stop ;

    start_pos = current_rad54
    if start_pos == np.max(positions_rad54):
        # Terminal DLoop
        stop_pos = current_fragment.length - 1
    else:
        # Internal DLoop
        nearest_stop = np.concatenate((positions_rad54[positions_rad54 > [start_pos]],
                                       positions_rdh54[positions_rdh54 > [start_pos]]))
        stop_pos = np.min(nearest_stop) - 1

    invaded_length = stop_pos - start_pos + 1
    if start_pos == stop_pos and invaded_length < basal_zip_length:
        return None
    else:
        return start_pos, stop_pos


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

    # np.random.seed(23)
    progressbar = False
    c_pbar, f_pbar, t_pbar, n_pbar = (range(0) for _ in range(4))

    """"
    #####################################################################
    #######                BUILDING DIRECTORY                     #######
    #####################################################################
    """

    dir_rec = './data/records/'
    if not os.path.exists(dir_rec):
        os.makedirs(dir_rec)

    simu_id = '{0}_{1}_{2}_{3}_{4}_{5}'.format(str(sim_protocol.num_time_step),
                                               str(sim_protocol.kon),
                                               str(sim_protocol.koff1),
                                               str(sim_protocol.koff2),
                                               str(sim_protocol.tethering),
                                               str(sim_protocol.sw))

    dir_simu = dir_rec + simu_id
    if not os.path.exists(dir_simu):
        os.makedirs(dir_simu)
    else:
        shutil.rmtree(dir_simu)
        os.makedirs(dir_simu)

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
    for ll in fragments_uid:
        pop_time_series.prob_detect_all[ll] = np.zeros(sim_protocol.num_time_step)
        pop_time_series.prob_detect_zip[ll] = np.zeros(sim_protocol.num_time_step)
        summary_stats.first_time[ll] = np.zeros(sim_protocol.nb_cells, dtype=int)
        summary_stats.twoh_time[ll] = np.zeros(sim_protocol.nb_cells, dtype=int)
    del ll

    celltracker = 0
    saver = 0  # Create a variable, "saver", that keeps track of how many individual simulations you want to save ;

    """"
    #####################################################################
    #######                 PROGRESS BARS TQDM                    #######
    #####################################################################
    """

    if progressbar:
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
        ly_binding_ts = BindingTimeSeries(timepoints=sim_protocol.num_time_step,
                                          lengths=fragments_uid,
                                          bound={},
                                          heterologies={})  # Over the course of an invasion round
        if saver < 3:
            for ll in fragments_uid:
                ly_binding_ts.bound[ll] = np.zeros(sim_protocol.num_time_step, dtype=int)
                ly_binding_ts.heterologies[ll] = np.zeros(sim_protocol.num_time_step, dtype=int)
            del ll

        """ --- FOR EACH FRAGMENT --- """
        if progressbar:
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

            firster = 0     # FIRST TIME AN HOMOLOGY WITH THE DONOR IS FOUND
            twoh = 0    # TIME AT WHICH WE HAVE AT LEAST 200 HOMOLOGY WITH DONOR
            start_invasion = 'NOGO'  # GREEN LIGHT TO ENGAGE INVASION AND DLOOP FORMATION

            lys2_occupancy = Occupancies(bp=np.arange(fragment.length, dtype=int),
                                         bound=np.array(np.repeat('no', fragment.length), dtype='<U8'),
                                         id=np.array(np.repeat('heterology', fragment.length), dtype='<U16'),
                                         invaded=np.array(np.repeat('no', fragment.length), dtype='<U8'))

            """ --- FOR EACH TIME STEP --- """
            if progressbar:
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
                                                 kon=sim_protocol.kon,
                                                 window=sim_protocol.sw,
                                                 bindings_per_tethering=sim_protocol.tethering)

                        occupied_rad51.donor_invasion = np.append(occupied_rad51.donor_invasion,
                                                                  new_bindings.donor_invasion)

                        occupied_rad51.lys2_microhomology = np.append(occupied_rad51.lys2_microhomology,
                                                                      new_bindings.lys2_microhomology)

                """"
                #####################################################################
                #######           GENOME WIDE SEARCH OF HOMOLOGIES            #######
                #####################################################################
                """
                new_bindings = genome_wide_sei(initial_binding_tries=sei_bindings_tries,
                                               rad51_state=occupied_rad51,
                                               current_fragment=fragment,
                                               kon=sim_protocol.kon)

                if occupied_rad51.state == 'unbound':
                    occupied_rad51 = new_bindings
                    if len(new_bindings.lys2_microhomology > 0):
                        occupied_rad51.state = 'bound'

                else:
                    occupied_rad51.donor_invasion = np.append(occupied_rad51.donor_invasion,
                                                              new_bindings.donor_invasion)

                    occupied_rad51.lys2_microhomology = np.append(occupied_rad51.lys2_microhomology,
                                                                  new_bindings.lys2_microhomology)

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
                # If a macrohomology becomes un-zipped because of koff2,
                # All the processes of homologies searching and zipping have to be done again
                if sim_protocol.koff2 > 0 and occupied_rad54.invasion_status.sum() > 0:
                    for ii_elt in range(occupied_rad54.nb_prot):
                        if occupied_rad54.invasion_status[ii_elt] == 1:
                            y = np.random.choice([False, True], p=[sim_protocol.koff2, 1 - sim_protocol.koff2])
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
                #######                      RECORDING DATA                   #######
                #####################################################################
                """

                if saver < 3:
                    occupancies = np.where(lys2_occupancy.bound == 'yes')[0]
                    ly_binding_ts.bound[fragment.uid][t] = len(occupancies)
                    ly_binding_ts.heterologies[fragment.uid][t] = \
                        len(np.where(lys2_occupancy.id[occupancies] == 'heterology')[0])

                if progressbar:
                    if t % 10 == 0:
                        t_pbar.update(10)
                        sleep(0.001)
                    n_pbar.update(1)

            if progressbar:
                f_pbar.update(1)
                sleep(0.01)

        if progressbar:
            c_pbar.update(1)
            sleep(0.1)

        celltracker = celltracker + 1

        """"
        #####################################################################
        #######                   SIMULATION PLOTS                    #######
        #####################################################################
        """

        if saver < 3:
            """ --- single plots --- """
            fname = dir_simu + '/timeseries_' + simu_id + '_cell_' + str(cell)
            df_ly_binding_ts = ly_binding_ts.to_pandas()
            df_ly_binding_ts.to_csv(fname + '.csv', sep='\t')

            simple_plot(x=np.arange(sim_protocol.num_time_step),
                        y=np.asarray(list(ly_binding_ts.heterologies.values())),
                        xlab='time (no. unit)',
                        ylab='heterologies (nts)',
                        labels=['500', '1000', '2000'],
                        figsize=(16, 12),
                        export_name=dir_simu + '/heterologies_' + str(cell) + '.png')
            saver += 1

    fname = dir_simu + '/population_timeseries'
    df_pop_time_series = pop_time_series.to_pandas()
    df_pop_time_series = df_pop_time_series.round({'prob_detect_all': 4, 'prob_detect_zip': 4})
    df_pop_time_series.to_csv(fname+'.csv', sep='\t')

    simple_plot(x=np.arange(sim_protocol.num_time_step),
                y=np.asarray(list(pop_time_series.prob_detect_all.values())),
                labels=['500', '1000', '2000'],
                title='Aggregated time series for all homologies',
                xlab='time (no. unit)',
                ylab='Probability of detection',
                figsize=(16, 12),
                export_name=fname + 'homologies.png')


    simple_plot(x=np.arange(sim_protocol.num_time_step),
                y=np.asarray(list(pop_time_series.prob_detect_zip.values())),
                labels=['500', '1000', '2000'],
                title='Aggregated time series for zipped homologies only',
                xlab='time (no. unit)',
                ylab='Probability of detection',
                figsize=(16, 12),
                export_name=fname + 'invasion.png')

    if progressbar:
        n_pbar.close()
        c_pbar.close()
        f_pbar.close()
        t_pbar.close()

    print('\n')
    print('JOB DONE')
    print('\n')
