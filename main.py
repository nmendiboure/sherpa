#! /usr/bin/env python3

from proteins import RAD51
from genome import Fragment

from collections import Counter
from typing import Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import shutil

"""
##########################################################################################################
#######                                     IMPORT DATA                                            #######
##########################################################################################################
"""

# np.random.seed(23)

# genome-wide microhomology counts
with open('./data/LYS2/sequences.txt', 'r') as f:
    seq2000, seq1000, seq500 = f.readlines()
f.close()

forward_sequences = pd.read_table("./data/LYS2/Occurrences_per_8bp_motif(for+rev_donor).txt",
                                  sep="\t",
                                  header=0)
microhomology_patterns = forward_sequences['sequence'].to_numpy()
microhomology_freq = forward_sequences['total'].to_numpy()

LY2000_self_micros = pd.read_table("./data/LYS2/LY2000_self-microhomologies.txt", sep='\t', header=0)
L1000_self_micros = pd.read_table("./data/LYS2/L1000_self-microhomologies.txt", sep='\t', header=0)
L500_self_micros = pd.DataFrame({'L500': ['attccaact', 'attccaact'], 'position1': [98, 319], 'position2': [319, 98]})

LY = Fragment(sequence=str.lower(seq2000.split('\n')[0]),
              name='LY',
              length=len(seq2000),
              microhomologies=microhomology_patterns,
              mh_probs=microhomology_freq/np.sum(microhomology_freq),
              self_micros=LY2000_self_micros.to_numpy().T)

L = Fragment(sequence=str.lower(seq1000.split('\n')[0]),
             name='L',
             length=len(seq1000),
             microhomologies=microhomology_patterns[0:len(seq1000)-7],
             mh_probs=microhomology_freq[0:len(seq1000)-7]/np.sum(microhomology_freq[0:len(seq1000)-7]),
             self_micros=L1000_self_micros.to_numpy().T)

L500 = Fragment(sequence=str.lower(seq500.split('\n')[0]),
                name='L500',
                length=len(seq500),
                microhomologies=microhomology_patterns[0:len(seq500)-7],
                mh_probs=microhomology_freq[0:len(seq500)-7]/np.sum(microhomology_freq[0:len(seq500)-7]),
                self_micros=L500_self_micros.to_numpy().T)


fragments = [L500, L, LY]

del f, seq2000, seq1000, seq500, \
    forward_sequences, microhomology_patterns, microhomology_freq, \
    #LY2000_self_micros, L1000_self_micros, L500_self_micros

"""
##########################################################################################################
#######                                      PARAMETERS                                            #######
##########################################################################################################
"""

params: dict = {'num_time_step': 100,
                'nb_cells': 3,
                'kon': 0.8,
                'koff1': 0.4,
                'koff2': 0,
                'ke1': 0,
                'ke2': 0,
                'nb_rad54': 0,
                'nb_rdh54': 0,
                'tethering': 5,
                'search_window_size': 500,
                'crosslink_density': 500,
                'donors': 0}

"""
#########################################################################################################
#######                                      FUNCTIONS                                            #######
#########################################################################################################
"""


def find_occupancies(rad51_state: RAD51,
                     current_fragment: str,
                     additional_removals: Optional[np.array] = None,
                     lower_window: Optional[int] = None,
                     upper_window: Optional[int] = None) -> np.array:
    indices = np.arange(len(current_fragment) - 7)

    if rad51_state.state == "unbound":
        return indices

    remove = np.array([], dtype=int)
    for pos in rad51_state.lys2_microhomology:
        remove = np.append(remove, np.arange(pos - 7, pos + 8))

    if lower_window is not None:
        if lower_window < 0:
            lower_window = 0
        remove = np.append(remove, np.arange(lower_window))

    if upper_window is not None:
        if upper_window > len(current_fragment) - 7:
            upper_window = len(current_fragment) - 7
        remove = np.append(remove, np.arange(upper_window, len(current_fragment)))

    if additional_removals is not None and len(additional_removals) > 0:
        for pos in additional_removals:
            remove = np.append(remove, np.arange(pos - 7, pos + 8))

    remove = np.unique(remove)
    remove = remove[np.where((remove >= 0) & (remove < len(indices)))[0]]
    new_indices = np.delete(indices, remove)

    return new_indices


def genome_wide_sei(initial_binding_tries: np.int64,
                    rad51_state: RAD51,
                    self_microhomologies: pd.DataFrame,
                    current_fragment: str,
                    kon: int) -> RAD51:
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
    for ii in range(initial_binding_tries):
        if len(open_sites) == 1:
            # if there is only one available site,the last remaining site appends the vector matches
            matches = np.append(matches, open_sites)
        else:
            # We draw a site among those available which will be matched with an MH according to the respective
            # probabilities of the MHs :
            probs = microhomology_probs.values[open_sites] / np.sum(microhomology_probs.values[open_sites])
            matches = np.append(matches, np.random.choice(open_sites, replace=False, p=probs))

        # Where there is a match with an MH, we consider that the site concerned is no longer available, we remove it
        # from the index open.sites; To be sure that the next matches will not overlap with the previous ones,
        # we have to remove from the index the 7 positions upstream and downstream of the match.

        open_sites = np.delete(open_sites, np.where(np.isin(open_sites, np.arange(matches[-1] - 7, matches[-1] + 8))))
        if len(open_sites) == 0:
            break

    # Choose if/which binds; successes : list of sample position among the matches where the probability of
    # association is good enough to have a bound;
    successes = np.random.choice([True, False], size=len(matches), p=[kon, 1 - kon])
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

    for ii, pos in enumerate(matches):
        if pos in self_microhomologies['position1'].values:
            id_probs = np.append(id_probs, 2 / forward_sequences['total'].values[pos])
        else:
            id_probs = np.append(id_probs, 1 / forward_sequences['total'].values[pos])

        identities = np.append(identities,
                               np.random.choice(['H', 'LYS'], size=1, p=[np.max([0, 1 - id_probs[ii]]), id_probs[ii]]))

    # donor_ids : vector of extracted SE that invaded lys2 (and not heterology (H))
    donor_ids = matches[np.where(identities == 'LYS')[0]]
    if len(donor_ids) > 0 and len(np.where(np.isin(donor_ids, self_microhomologies['position1'].values))[0]) > 0:
        for index in np.where(np.isin(donor_ids, self_microhomologies['position1'].values))[0]:
            y = np.where(np.isin(self_microhomologies['position1'].values, donor_ids[index]))
            y = np.int64(y[0][0])
            sampling_micros = np.array([self_microhomologies['position1'][y], self_microhomologies['position2'][y]])
            if 'position3' in self_microhomologies.columns:
                if not np.isnan(self_microhomologies['position3'][y]):
                    sampling_micros = np.append(sampling_micros, self_microhomologies['position3'][y])
            donor_ids[index] = np.random.choice(sampling_micros, size=1)

    # 473927 - donor.ids : position of the last nt for the ly_sequence
    # in the chr II - position of the donor where the MH is "LYS"
    if len(identities[identities == 'LYS']) > 0:
        ii_id = 0
        for ii in np.where(identities == 'LYS')[0]:
            identities[ii] = str(473927 - donor_ids[ii_id])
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


def new_microhomologizer(rad51_state: RAD51,
                         current_fragment: str,
                         self_microhomologies: pd.DataFrame,
                         kon: int,
                         window: int,
                         bindings_per_tethering: int) -> RAD51:
    # correct_bindings : vector of indexes for the micro-homologies (LYS) donors
    correct_bindings = np.where(rad51_state.donor_invasion.astype('<U16') != 'H')[0]
    # new_bindings : deep copy of an empty occupied_rad51 ;
    new_bindings_rad51 = RAD51()

    if len(find_occupancies(rad51_state=rad51_state,
                            current_fragment=current_fragment)) == 0:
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
    if len(donor_ids) > 0 and len(np.where(np.isin(donor_ids, self_microhomologies['position1'].values))[0]) > 0:
        for index in np.where(np.isin(donor_ids, self_microhomologies['position1'].values))[0]:
            y = np.where(np.isin(self_microhomologies['position1'].values, donor_ids[index]))
            y = np.int64(y[0][0])
            sampling_micros = np.array([self_microhomologies['position1'][y], self_microhomologies['position2'][y]])
            if 'position3' in self_microhomologies.columns:
                if not np.isnan(self_microhomologies['position3'][y]):
                    sampling_micros = np.append(sampling_micros, self_microhomologies['position3'][y])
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


if __name__ == '__main__':

    dir_rec = './data/records/'
    if not os.path.exists(dir_rec):
        os.makedirs(dir_rec)

    simu_id = str(params['num_time_step']) + '_' + \
              str(params['kon']) + '_' + \
              str(params['koff1']) + '_' + \
              str(params['tethering']) + '_' + \
              str(params['search_window_size'])

    dir_simu = dir_rec + simu_id
    if not os.path.exists(dir_simu):
        os.makedirs(dir_simu)
    else:
        shutil.rmtree(dir_simu)
        os.makedirs(dir_simu)

    pop_time_series = {'prob_detect': {}}
    summary_stats = {'first_time': {}, 'twoh_time': {}}

    for ll in ly_names:
        pop_time_series['prob_detect'][ll] = np.zeros(params['num_time_step'])
        summary_stats['first_time'][ll] = np.zeros(params['nb_cells'], dtype=int)
        summary_stats['twoh_time'][ll] = np.zeros(params['nb_cells'], dtype=int)

    bigtracker = 0
    saver = 0  # Create a variable, "saver", that keeps track of how many individual simulations you want to save ;
    for cell in range(params['nb_cells']):

        ly_binding_ts = {'bound': {}, 'heterologies': {}}  # Over the course of an invasion round
        if saver < 3:
            for ll in ly_names:
                ly_binding_ts['bound'][ll] = np.zeros(params['num_time_step'], dtype=int)
                ly_binding_ts['heterologies'][ll] = np.zeros(params['num_time_step'], dtype=int)

        for fragment in range(len(ly_sequences)):
            ly_type = ly_names[fragment]
            lys2_fragment = ly_sequences[fragment]
            if fragment == 0:
                self_micros = L500_self_micros
            elif fragment == 1:
                self_micros = L1000_self_micros
            else:
                self_micros = LY2000_self_micros

            sei_bindings_tries = np.int64(np.floor((len(lys2_fragment) - 7) / 8))

            occupied_rad51 = RAD51()

            firster = 0
            twoh = 0

            lys2_occupancy = {'bp': np.arange(len(lys2_fragment), dtype=int),
                              'bound': np.array(np.repeat('no', len(lys2_fragment)), dtype='<U8'),
                              'id': np.array(np.repeat('heterology', len(lys2_fragment)), dtype='<U16')}

            # Loop through the time-steps
            for t in range(params['num_time_step']):
                if occupied_rad51.state != 'unbound':
                    if len(occupied_rad51.donor_invasion) != Counter(occupied_rad51.donor_invasion)['H']:
                        new_bindings = new_microhomologizer(rad51_state=occupied_rad51,
                                                            current_fragment=lys2_fragment,
                                                            self_microhomologies=self_micros,
                                                            kon=params['kon'],
                                                            window=params['search_window_size'],
                                                            bindings_per_tethering=params['tethering'])

                        occupied_rad51.donor_invasion = np.append(occupied_rad51.donor_invasion,
                                                                  new_bindings.donor_invasion)

                        occupied_rad51.lys2_microhomology = np.append(occupied_rad51.lys2_microhomology,
                                                                      new_bindings.lys2_microhomology)

                new_bindings = genome_wide_sei(initial_binding_tries=sei_bindings_tries,
                                               rad51_state=occupied_rad51,
                                               self_microhomologies=self_micros,
                                               current_fragment=lys2_fragment,
                                               kon=params['kon'])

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
                    summary_stats['first_time'][ly_type][bigtracker] = t
                    firster = 1

                if occupied_rad51.state != 'unbound':
                    for ii_lys in range(len(occupied_rad51.lys2_microhomology)):
                        nt = occupied_rad51.lys2_microhomology[ii_lys]
                        lys2_occupancy['bound'][nt:nt + 8] = 'yes'
                        if occupied_rad51.donor_invasion[ii_lys].astype('<U16') != 'H':
                            lys2_occupancy['id'][nt:nt + 8] = 'homology'
                    prob_detection = len(np.where(lys2_occupancy['id'] == 'homology')[0])
                    prob_detection /= 500

                else:
                    prob_detection = 0

                if prob_detection >= 1:
                    prob_detection = 1

                if len(np.where(lys2_occupancy['id'] == 'homology')[0]) >= 200 and twoh == 0:
                    summary_stats['twoh_time'][ly_type][bigtracker] = t
                    twoh = 1

                if saver < 3:
                    occupancies = np.where(lys2_occupancy['bound'] == 'yes')[0]
                    ly_binding_ts['bound'][ly_type][t] = len(occupancies)
                    ly_binding_ts['heterologies'][ly_type][t] = \
                        len(np.where(lys2_occupancy['id'][occupancies] == 'heterology')[0])

                pop_time_series['prob_detect'][ly_type][t] += prob_detection

                # simulate random dissociation (Koff) :
                num_bound = len(occupied_rad51.donor_invasion)
                preserved = np.random.choice([False, True],
                                             size=num_bound,
                                             replace=True,
                                             p=[params['koff1'], 1 - params['koff1']])

                occupied_rad51.donor_invasion = occupied_rad51.donor_invasion[preserved]
                occupied_rad51.lys2_microhomology = occupied_rad51.lys2_microhomology[preserved]

                if np.sum(~preserved) == num_bound:
                    occupied_rad51.state = 'unbound'

        bigtracker = bigtracker + 1

        if saver < 3:
            fname = '/timeseries' + simu_id + '_cell_' + str(cell)
            # TODO: write table for ly_binding_ts (need to convert it into a pandas DF)

            fig = plt.figure()
            plt.plot(np.arange(params['num_time_step']), ly_binding_ts['heterologies']['500'], label='500')
            plt.plot(np.arange(params['num_time_step']), ly_binding_ts['heterologies']['1000'], label='1000')
            plt.plot(np.arange(params['num_time_step']), ly_binding_ts['heterologies']['2000'], label='2000')
            plt.legend()
            plt.show()
            fig.savefig(dir_simu + '/heterologies_' + str(cell) + '.png')
            saver += 1

    fname = dir_simu + '/population_timeseries'
    # TODO: write table for pop_time_series (need to convert it into a pandas DF)

    fig = plt.figure()
    plt.plot(np.arange(params['num_time_step']), pop_time_series['prob_detect']['500'], label='500')
    plt.plot(np.arange(params['num_time_step']), pop_time_series['prob_detect']['1000'], label='1000')
    plt.plot(np.arange(params['num_time_step']), pop_time_series['prob_detect']['2000'], label='2000')
    plt.legend()
    plt.show()
    fig.savefig(fname + '.png')

    print('well done')
