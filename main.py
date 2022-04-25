#! /usr/bin/env python3

import re
from typing import Union, List, Optional
import numpy as np
import pandas as pd

"""
##########################################################################################################
#######                                     IMPORT DATA                                            #######
##########################################################################################################
"""

# genome-wide microhomology counts
forward_sequences = pd.read_table("./data/LYS2/Occurrences_per_8bp_motif(for+rev_donor).txt",
                                  sep="\t",
                                  header=0)

microhomology_probs = forward_sequences['total'] / sum(forward_sequences['total'])

LY2000_self_micros = pd.read_table("./data/LYS2/LY2000_self-microhomologies.txt",
                                   sep='\t',
                                   header=0)

L1000_self_micros = pd.read_table("./data/LYS2/L1000_self-microhomologies.txt",
                                  sep='\t',
                                  header=0)

L500_self_micros = pd.DataFrame({'L500': ['attccaact', 'attccaact'],
                                 'position1': [98, 319],
                                 'positions2': [319, 98],
                                 'position3': [None, None]})

with open('./data/LYS2/sequences.txt', 'r') as f:
    LY, L, L500 = f.readlines()
f.close()

LY = str.lower(LY.split('\n')[0])
L = str.lower(L.split('\n')[0])
L500 = str.lower(L500.split('\n')[0])

invading_fragments = {'500': L500,
                      '1000': L,
                      '2000': LY}

# genome-wide microhomology counts but with bins of 10kb
sequences_bins = pd.read_csv("./data/LYS2/LY_occurrences_per_8bp_(for_rev_donor)_with_bins.csv")
sequences_bins.drop('sequences', axis=1, inplace=True)  # doesn't take the first column containing sequences

# Import the experimental contacts of the left DSB 10kb with the genome wide :
contacts = pd.read_csv("./data/LYS2/leftDSB_contacts_100000_110000_10kb.csv")
bins_id: List[str] = []
for i in range(len(contacts.index)):
    bins_id.append(contacts['chrom'][i] + '_' +
                   str(contacts['start_pos'][i]) + '_' +
                   str(contacts['end_pos'][i]))

contacts['id'] = bins_id
contacts = contacts.rename(columns={'Contact_frequency_with_chr5_100000-110000': 'frequency'})

"""
##########################################################################################################
#######                                      PARAMETERS                                            #######
##########################################################################################################
"""

num_time_steps = 600  # Length of simulation in time steps
graph_resolution = 1  # save occupancy data at every nth time step. Plots will have this resolution at the x-axis

test_replicates = 1  # How many times to simulate, replicates
kon_group: Union[list[int], list[float]] = [0.8]  # binding probabilities for every binding try
koff1_group: Union[list[int], list[float]] = [0.4]  # dissociation probabilities for each bound particle
koff2_group: Union[list[int], list[float]] = [0.02]  # dissociation probabilities for each zipped fragments
ke1_group: Union[list[int], list[float]] = [1e-3]  # extension probability if last Rad54 of the SE is zipped
ke2_group: Union[list[int], list[float]] = [2e-4]  # extension probability for each zipped fragment
m_group: Union[list[int], list[float]] = [4]  # bindings allowed occurring per tethering
search_window_group: Union[list[int], list[float]] = [400]  # the genomic distance of the tethering effect (per side)
rad54_group: Union[list[int], list[float]] = [12]  # proportional to the length of invading strand (LY)
rdh54_group: Union[list[int], list[float]] = [4]  # proportional to the number of rad54
misalignments_cutoff: Union[list[int], list[float]] = [
    5]  # How many mismatches are allowed before break the zipping phase for the current donor
crosslink_density: Union[list[int], list[float]] = [
    500]  # minimum density to get a probability of detection equals to 1
donors_group: Union[list[int], list[float]] = [0]  # Additional donors ( without 'real' donor(s))

# Since the data needs to be outputted as files with human-readable names,we have to label the parameters with strings.
# For example 0005 is really 0.005

kon_group_names = [re.sub(r'\W', '', str(n)) for n in kon_group]
koff1_group_names = [re.sub(r'\W', '', str(n)) for n in koff1_group]
koff2_group_names = [re.sub(r'\W', '', str(n)) for n in koff2_group]
ke1_group_names = [re.sub(r'\W', '', str(n)) for n in ke1_group]
ke2_group_names = [re.sub(r'\W', '', str(n)) for n in ke2_group]
rad54_group_names = [re.sub(r'\W', '', str(n)) for n in rad54_group]
rdh54_group_names = [re.sub(r'\W', '', str(n)) for n in rdh54_group]

"""
#########################################################################################################
#######                                      FUNCTIONS                                            #######
#########################################################################################################
"""


def find_occupancies(occupied_rad51: dict,
                     lys2_fragment: str,
                     additional_removals: Optional[np.array] = None,
                     lower_window: Optional[int] = 0,
                     upper_window: Optional[int] = 0) -> np.array:
    indices = range(len(lys2_fragment) - 7)

    if occupied_rad51['bound'] == "unbound":
        return list(indices)

    remove = np.array([])
    for pos in occupied_rad51['lys2_microhomology']:
        remove = np.append(remove, range(pos - 7, pos + 8, 1))
    if lower_window is not None:
        remove = np.append(remove, range(lower_window))
    if upper_window is not None:
        remove = np.append(remove, range(upper_window, len(lys2_fragment)))
    if additional_removals[0] is not None:
        for pos in additional_removals:
            remove = np.append(remove, range(pos - 7, pos + 8, 1))

    # remove = np.concatenate(remove)
    remove = np.where(remove > 0)

    new_indices = np.delete(indices, remove)

    return list(new_indices)


def genome_wide_sei(initial_binding_tries: int,
                    occupied_rad51: dict,
                    self_micros: pd.DataFrame,
                    lys2_fragment: str,
                    kon: int) -> dict:
    # choose region of LY weighted by available microhomologies
    # don't let those already occupied be chosen

    open_sites = find_occupancies(occupied_rad51=occupied_rad51,
                                  lys2_fragment=lys2_fragment)  # indexes of unoccupied sites
    if len(open_sites) == 0:  # if all the sites are occupied
        return {'bound': occupied_rad51['bound'],
                'strand': 'negative',
                'donor_invasion': np.array([]),
                'lys2_microhomology': np.array([])}

    # matches : vector of possible bounding sites for MHs
    matches = np.zeros(range(initial_binding_tries))
    for ii in range(initial_binding_tries):
        if len(open_sites) == 1:
            # if there is only one available site,the last remaining site appends the vector matches
            matches[ii] = open_sites
        else:
            # We draw a site among those available which will be matched with an MH according to the respective
            # probabilities of the MHs :
            matches[ii] = np.random.choice(open_sites, size=1, replace=True, p=microhomology_probs[open_sites])

        occupied_sites = np.array([])
        for pos in matches:
            occupied_sites = np.append(occupied_sites, range(pos - 7, pos + 8, 1))

        # Where there is a match with an MH, we consider that the site concerned is no longer available, we remove it
        # from the index open.sites; To be sure that the next matches will not overlap with the previous ones,
        # we have to remove from the index the 7 positions upstream and downstream of the match.

        open_sites = np.delete(open_sites, occupied_sites)
        if len(open_sites) == 0:
            break

    # Choose if/which binds; successes : list of sample position among the matches where the probability of
    # association is good enough to have a bound;
    successes = np.random.choice([True, False], size=len(matches), p=[kon, 1 - kon])
    matches = np.where(successes is True)

    if len(matches) == 0:
        # if no one match has a good enough probability Kon to be binding site ;
        return {'bound': occupied_rad51['bound'],
                'strand': 'negative',
                'donor_invasion': np.array([]),
                'lys2_microhomology': np.array([])}

    # Set IDs of each bound (Heterology (H) vs LYS);
    # If LYS, set as genomic position in + strand notation

    # id_probs : vector the matches which are among the self-MHs positions, divided by the total number of
    # apparitions in the genome for the MH itself;
    # identities : list of id (H or LYS) according the above id.probs for each match ;

    id_probs = np.array([])
    identities = np.array([])

    for ii, pos in enumerate(matches):
        if pos in self_micros['position1']:
            id_probs = np.append(id_probs, 2 / forward_sequences['total'][pos])
        else:
            id_probs = np.append(id_probs, 1 / forward_sequences['total'][pos])

        identities = np.append(identities,
                               np.random.choice(['H', 'LYS'], size=1, p=[np.max([0, 1 - id_probs[ii]], id_probs[ii])]))

        # donor_ids : vector of extracted SE that invaded lys2 (and not heterology (H)
        donor_ids = matches[np.where(identities == 'LYS')]
        for index in np.where(np.isin(self_micros['position1'].values, donor_ids)):
            y = np.where(np.isin(self_micros['position1'].values, donor_ids[index]))[0]
            sampling_micros = np.array(self_micros['position1'][y], self_micros['position2'][y])
            if not np.isnan(self_micros['position3'][y]):
                sampling_micros = np.append(sampling_micros, self_micros['position3'][y])
            donor_ids[index] = np.random.choice(sampling_micros, size=1)

        # 473927 - donor.ids : position of the last nt for the ly_sequence
        # in the chr II - position of the donor where the MH is "LYS"
        identities[np.where(identities == 'LYS')] = 473927 - donor_ids

        if occupied_rad51['bound'] != "unbound":
            # remove MH ids that have already been counted as donor
            remove = np.where(identities != 'H' and str(identities) in occupied_rad51['donor_invasion'])
            if len(remove) > 0:
                identities = np.delete(identities, remove)
                matches = np.delete(matches, remove)

        # LYS alignment or miss-alignments
        # for LYS, match to correct by heterology within lys already allowed
        return {'bound': occupied_rad51['bound'],
                'strand': 'negative',
                'donor_invasion': identities,
                'lys2_microhomology': matches}


def new_microhomologizer(occupied_rad51: dict,
                         lys2_fragment: str,
                         self_micros: pd.DataFrame,
                         kon: int,
                         window: int,
                         bindings_per_tethering: int) -> dict:
    # correct_bindings : vector of indexes for the micro-homologies (LYS) donors
    correct_bindings = np.where(occupied_rad51['donor_invasion'] != 'H')
    # new_bindings : deep copy of an empty occupied.rad51 ;
    new_bindings = {'bound': occupied_rad51['bound'],
                    'strand': 'negative',
                    'donor_invasion': np.array([]),
                    'lys2_microhomology': np.array([])}

    if len(find_occupancies(occupied_rad51=occupied_rad51,
                            lys2_fragment=lys2_fragment)) > 0:
        return new_bindings

    bindings = np.array([])
    for bindings_index in correct_bindings:
        # if all the sites are occupied once we add the binding has additional removals :
        if len(bindings) > 0:
            if len(find_occupancies(occupied_rad51=occupied_rad51,
                                    lys2_fragment=lys2_fragment,
                                    additional_removals=bindings)) == 0:
                break
        else:
            if len(find_occupancies(occupied_rad51=occupied_rad51,
                                    lys2_fragment=lys2_fragment)) == 0:
                break

        # current_selocus : index of a lys2_microhomology;
        current_selocus = occupied_rad51['lys_microhomology'][bindings_index]

        if len(bindings) <= 0:
            additionals = None
        else:
            additionals = bindings

        # We look if we have available open sites around the current MH locus, i.e. into the search windows around it;
        open_sites = find_occupancies(occupied_rad51=occupied_rad51,
                                      lys2_fragment=lys2_fragment,
                                      lower_window=current_selocus - window,
                                      upper_window=current_selocus + window,
                                      additional_removals=additionals)

        if len(open_sites) <= 0:
            continue
        else:
            current_bindings = np.array([])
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
                open_sites = np.delete(open_sites,
                                       np.where(
                                           np.isin(
                                               open_sites, np.array(
                                                   range(current_bindings[j] - 7, current_bindings[j] + 8), 1))))

                if len(open_sites) == 0:
                    break
            bindings = np.append(bindings, current_bindings)

    donor_ids = bindings
    for index in np.where(np.isin(self_micros['position1'].values, donor_ids)):
        y = np.where(np.isin(self_micros['position1'].values, donor_ids[index]))[0]
        sampling_micros = np.array(self_micros['position1'][y], self_micros['position2'][y])
        if not np.isnan(self_micros['position3'][y]):
            sampling_micros = np.append(sampling_micros, self_micros['position3'][y])
        donor_ids[index] = np.random.choice(sampling_micros, size=1)

    identities = 473927 - donor_ids
    new_bindings['lys2_microhomology'] = np.append(new_bindings['lys2_microhomology'], bindings)
    new_bindings['donor_invasion'] = np.append(new_bindings['donor_invasion'], identities)

    if occupied_rad51['bound'] != "unbound":
        # remove MH ids that have already been counted as donor
        remove = np.where(new_bindings['donor_invasion'] != 'H'
                          and new_bindings['donor_invasion'] in occupied_rad51['donor_invasion'])
        if len(remove) > 0:
            new_bindings['donor_invasion'] = np.delete(new_bindings['donor_invasion'], remove)
            new_bindings['lys2_microhomology'] = np.delete(new_bindings['lys2_microhomology'], remove)

    return new_bindings


if __name__ == '__main__':
    print('well done')
