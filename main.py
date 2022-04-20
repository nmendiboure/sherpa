#! /usr/bin/env python3

import re
from typing import Union, List, Optional
import numpy as np
import pandas as pd

##########################################################################################################
#######                                     IMPORT DATA                                            #######
##########################################################################################################


# genome-wide microhomology counts
forward_sequences = pd.read_table("./data/LYS2/Occurences_per_8bp_motif(for+rev_donor).txt",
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

LY = str.lower(
    "ATGACTAACGAAAAGGTCTGGATAGAGAAGTTGGATAATCCAACTCTTTCAGTGTTACCACATGACTTTTTACGCCCACAACAAGAACCTTATACGAAACAAGCTACATATTCGTTACAGCTACCTCAGCTCGATGTGCCTCATGATAGTTTTTCTAACAAATACGCTGTCGCTTTGAGTGTATGGGCTGCATTGATATATAGAGTAACCGGTGACGATGATATTGTTCTTTATATTGCGAATAACAAAATCTTAAGATTCAATATTCAACCAACGTGGTCATTTAATGAGCTGTATTCTACAATTAACAATGAGTTGAACAAGCTCAATTCTATTGAGGCCAATTTTTCCTTTGACGAGCTAGCTGAAAAAATTCAAAGTTGCCAAGATCTGGAAAGGACCCCTCAGTTGTTCCGTTTGGCCTTTTTGGAAAACCAAGATTTCAAATTAGACGAGTTCAAGCATCATTTAGTGGACTTTGCTTTGAATTTGGATACCAGTAATAATGCGCATGTTTTGAACTTAATTTATAACAGCTTACTGTATTCGAATGAAAGAGTAACCATTGTTGCGGACCAATTTACTCAATATTTGACTGCTGCGCTAAGCGATCCATCCAATTGCATAACTAAAATCTCTCTGATCACCGCATCATCCAAGGATAGTTTACCTGATCCAACTAAGAACTTGGGCTGGTGCGATTTCGTGGGGTGTATTCACGACATTTTCCAGGACAATGCTGAAGCCTTCCCAGAGAGAACCTGTGTTGTGGAGACTCCAACACTAAATTCCGACAAGTCCCGTTCTTTCACTTATCGCGACATCAACCGCACTTCTAACATAGTTGCCCATTATTTGATTAAAACAGGTATCAAAAGAGGTGATGTAGTGATGATCTATTCTTCTAGGGGTGTGGATTTGATGGTATGTGTGATGGGTGTCTTGAAAGCCGGCGCAACCTTTTCAGTTATCGACCCTGCATATCCCCCAGCCAGACAAACCATTTACTTAGGTGTTGCTAAACCACGTGGGTTGATTGTTATTAGAGCTGCTGGACAATTGGATCAACTAGTAGAAGATTACATCAATGATGAATTGGAGATTGTTTCAAGAATCAATTCCATCGCTATTCAAGAAAATGGTACCATTGAAGGTGGCAAATTGGACAATGGCGAGGATGTTTTGGCTCCATATGATCACTACAAAGACACCAGAACAGGTGTTGTAGTTGGACCAGATTCCAACCCAACCCTATCTTTCACATCTGGTTCCGAAGGTATTCCTAAGGGTGTTCTTGGTAGACATTTTTCCTTGGCTTATTATTTCAATTGGATGTCCAAAAGGTTCAACTTAACAGAAAATGATAAATTCACAATGCTGAGCGGTATTGCACATGATCCAATTCAAAGAGATATGTTTACACCATTATTTTTAGGTGCCCAATTGTATGTCCCTACTCAAGATGATATTGGTACACCGGGCCGTTTAGCGGAATGGATGAGTAAGTATGGTTGCACAGTTACCCATTTAACACCTGCCATGGGTCAATTACTTACTGCCCAAGCTACTACACCATTCCCTAAGTTACATCATGCGTTCTTTGTGGGTGACATTTTAACAAAACGTGATTGTCTGAGGTTACAAACCTTGGCAGAAAATTGCCGTATTGTTAATATGTACGGTACCACTGAAACACAGCGTGCAGTTTCTTATTTCGAAGTTAAATCAAAAAATGACGATCCAAACTTTTTGAAAAAATTGAAAGATGTCATGCCTGCTGGTAAAGGTATGTTGAACGTTCAGCTACTAGTTGTTAACAGGAACGATCGTACTCAAATATGTGGTATTGGCGAAATAGGTGAGATTTATGTTCGTGCAGGTGGTTTGGCCGAAGGTTATAGAGGATTACCAGAATTGAATAAAGAAAAATTTGTGAACAACTGGTTTGTTGAAAAAGATCACTGGAATTATTTGGATAAGGATAATGGTGAACCTTGGAGACAATTCTGGTTAGGTCCAAGAGATAGATTGTACAGAACGGGTGATTTAGGTCGTTATCTACCAAACGG")
L = str.lower(
    "ATGACTAACGAAAAGGTCTGGATAGAGAAGTTGGATAATCCAACTCTTTCAGTGTTACCACATGACTTTTTACGCCCACAACAAGAACCTTATACGAAACAAGCTACATATTCGTTACAGCTACCTCAGCTCGATGTGCCTCATGATAGTTTTTCTAACAAATACGCTGTCGCTTTGAGTGTATGGGCTGCATTGATATATAGAGTAACCGGTGACGATGATATTGTTCTTTATATTGCGAATAACAAAATCTTAAGATTCAATATTCAACCAACGTGGTCATTTAATGAGCTGTATTCTACAATTAACAATGAGTTGAACAAGCTCAATTCTATTGAGGCCAATTTTTCCTTTGACGAGCTAGCTGAAAAAATTCAAAGTTGCCAAGATCTGGAAAGGACCCCTCAGTTGTTCCGTTTGGCCTTTTTGGAAAACCAAGATTTCAAATTAGACGAGTTCAAGCATCATTTAGTGGACTTTGCTTTGAATTTGGATACCAGTAATAATGCGCATGTTTTGAACTTAATTTATAACAGCTTACTGTATTCGAATGAAAGAGTAACCATTGTTGCGGACCAATTTACTCAATATTTGACTGCTGCGCTAAGCGATCCATCCAATTGCATAACTAAAATCTCTCTGATCACCGCATCATCCAAGGATAGTTTACCTGATCCAACTAAGAACTTGGGCTGGTGCGATTTCGTGGGGTGTATTCACGACATTTTCCAGGACAATGCTGAAGCCTTCCCAGAGAGAACCTGTGTTGTGGAGACTCCAACACTAAATTCCGACAAGTCCCGTTCTTTCACTTATCGCGACATCAACCGCACTTCTAACATAGTTGCCCATTATTTGATTAAAACAGGTATCAAAAGAGGTGATGTAGTGATGATCTATTCTTCTAGGGGTGTGGATTTGATGGTATGTGTGATGGGTGTCTTGAAAGCCGGCGCAACCTTTTCAGTTATCGACCCTGCATATCCCCCAGCCAGACAAACCATTTACTTAGGTGTTGCTAAACCACGTGGGTTGATTGTTATTA")
L500 = str.lower(
    "ATGACTAACGAAAAGGTCTGGATAGAGAAGTTGGATAATCCAACTCTTTCAGTGTTACCACATGACTTTTTACGCCCACAACAAGAACCTTATACGAAACAAGCTACATATTCGTTACAGCTACCTCAGCTCGATGTGCCTCATGATAGTTTTTCTAACAAATACGCTGTCGCTTTGAGTGTATGGGCTGCATTGATATATAGAGTAACCGGTGACGATGATATTGTTCTTTATATTGCGAATAACAAAATCTTAAGATTCAATATTCAACCAACGTGGTCATTTAATGAGCTGTATTCTACAATTAACAATGAGTTGAACAAGCTCAATTCTATTGAGGCCAATTTTTCCTTTGACGAGCTAGCTGAAAAAATTCAAAGTTGCCAAGATCTGGAAAGGACCCCTCAGTTGTTCCGTTTGGCCTTTTTGGAAAACCAAGATTTCAAATTAGACGAGTTCAAGCATCATTTAGTGGACTTTGCTTTGAATTTGGATACCAG")

invading_fragments = {'500': L500,
                      '1000': L,
                      '2000': LY}

# genome-wide microhomology counts but with bins of 10kb
sequences_bins = pd.read_csv("./data/LYS2/LY_occurences_per_8bp_(for_rev_donor)_with_bins.csv")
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

##########################################################################################################
#######                                      PARAMETERS                                            #######
##########################################################################################################


num_time_steps = 600  # Length of simulation in time steps
graph_resolution = 1  # save occupancy data at every nth time step. Plots will have this resolution at the x-axis

test_replicates = 1  # How many times to simulate, replicates
kon_group: Union[list[int], list[float]] = [0.8]  # binding probabilities for every binding try
koff1_group: Union[list[int], list[float]] = [0.4]  # dissociation probabilities for each bound particle
koff2_group: Union[list[int], list[float]] = [0.02]  # dissociation probabilities for each zipped fragments
ke1_group: Union[list[int], list[float]] = [1e-3]  # extension probability if last Rad54 of the SE is zipped
ke2_group: Union[list[int], list[float]] = [2e-4]  # extension probability for each zipped fragment
m_group: Union[list[int], list[float]] = [4]  # bindings allowed to occur per tethering
search_window_group: Union[list[int], list[float]] = [400]  # the genomic distance of the tethering effect (per side)
rad54_group: Union[list[int], list[float]] = [12]  # proportional to the length of invading strand (LY)
rdh54_group: Union[list[int], list[float]] = [4]  # proportional to the number of rad54
misalignments_cutoff: Union[list[int], list[float]] = [
    5]  # How many mismatches are allowed before break the zipping phase for the current donor
crosslink_density: Union[list[int], list[float]] = [
    500]  # minimum density to get a probability of detection equals to 1
donors_group: Union[list[int], list[float]] = [0]  # Additional donors ( without 'real' donor(s))

# Since the data needs to be outputted to files with human-readable names,we have to label the parameters with strings.
# For example 0005 is really 0.005

kon_group_names = [re.sub(r'\W', '', str(n)) for n in kon_group]
koff1_group_names = [re.sub(r'\W', '', str(n)) for n in koff1_group]
koff2_group_names = [re.sub(r'\W', '', str(n)) for n in koff2_group]
ke1_group_names = [re.sub(r'\W', '', str(n)) for n in ke1_group]
ke2_group_names = [re.sub(r'\W', '', str(n)) for n in ke2_group]
rad54_group_names = [re.sub(r'\W', '', str(n)) for n in rad54_group]
rdh54_group_names = [re.sub(r'\W', '', str(n)) for n in rdh54_group]


#########################################################################################################
#######                                      FUNCTIONS                                            #######
#########################################################################################################

def find_occupancies(occupied_rad51: dict,
                     lys2_fragment: str,
                     additional_removals: Optional[list] = None,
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
                    lys2_fragment: str,
                    kon: int) -> dict:
    # choose region of LY weighted by available microhomologies
    # dont let those already occupied be chosen

    open_sites = find_occupancies(occupied_rad51=occupied_rad51, lys2_fragment=lys2_fragment)  # indexes of unoccupied sites
    if len(open_sites) == 0:  # if all the sites are occupied
        return {'bound': occupied_rad51['bound'],
                'strand': 'negative',
                'donor_invasion': np.array([]),
                'lys2_microhomology': np.array([])}

    # matches : vector of possible bounding sites for MHs
    matches = np.zeros(range(initial_binding_tries))
    for i in range(initial_binding_tries):
        if len(open_sites) == 1:
            # if there is only one available site,the last remaining site appends the vector matches
            matches[i] = open_sites
        else:
            # We draw a site among those available which will be matched with a MH according to the respective
            # probabilities of the MHs :
            matches[i] = np.random.choice(open_sites, size=1, replace=True, p=microhomology_probs[open_sites])

        occupied_sites = np.array([])
        for pos in matches:
            occupied_sites = np.append(occupied_sites, range(pos - 7, pos + 8, 1))

        # Where there is a match with a MH, we consider that the site concerned is no longer available, we remove it
        # from the index open.sites; To be sure that the next matches will not overlap with the previous ones,
        # we have to remove from the index the 7 positions upstream and downstream of the match.

        open_sites = np.delete(open_sites, occupied_sites)
        if len(open_sites) == 0:
            break

    # Choose if/which binds; successes : list of sample position among the matches where the probability of
    # association is good enough to have a bound;
    successes = np.random.choice([True, False], size=len(matches), p=[kon, 1-kon])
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

    id_probs = np.array()
    identities = np.array()

    for ii, pos in enumerate(matches):
        if pos in self_micros['position1']:
            id_probs = np.append(id_probs, 2/forward_sequences['total'][pos])
        else:
            id_probs = np.append(id_probs, 1/forward_sequences['total'][pos])

        identities = np.append(identities,
                               np.random.choice(['H', 'LYS'], size=1, p=[np.max([0, 1-id_probs[ii]], id_probs[ii])]))

        # donor_ids : vector of extrated SE that invaded lys2 (and not heterology (H)
        donor_ids = matches[np.where(identities == 'LYS')]
        for index in np.where(np.in1d(self_micros['position1'].values, donor_ids)):
            pass

if __name__ == '__main__':
    print('well done')
