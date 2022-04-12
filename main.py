#! /usr/bin/env python3

import re
import os
import numpy as np
import pandas as pd
from collections import Counter
from pathlib import Path
from typing import Union, List, Tuple, Optional


##########################################################################################################
#######                                     IMPORT DATA                                            #######
##########################################################################################################


# Information concerning the 'real' or expected/experimental donor :
donor_id = "LYS2"
donor_bin = "chr2_470001_480001"

# genome-wide microhomology counts
forward_sequences = pd.read_table("./data/LYS2/Occurences_per_8bp_motif(for+rev_donor).txt",
                                  sep="\t",
                                  header=0)

microhomology_probs = forward_sequences['total']/sum(forward_sequences['total'])
LY = str.lower("ATGACTAACGAAAAGGTCTGGATAGAGAAGTTGGATAATCCAACTCTTTCAGTGTTACCACATGACTTTTTACGCCCACAACAAGAACCTTATACGAAACAAGCTACATATTCGTTACAGCTACCTCAGCTCGATGTGCCTCATGATAGTTTTTCTAACAAATACGCTGTCGCTTTGAGTGTATGGGCTGCATTGATATATAGAGTAACCGGTGACGATGATATTGTTCTTTATATTGCGAATAACAAAATCTTAAGATTCAATATTCAACCAACGTGGTCATTTAATGAGCTGTATTCTACAATTAACAATGAGTTGAACAAGCTCAATTCTATTGAGGCCAATTTTTCCTTTGACGAGCTAGCTGAAAAAATTCAAAGTTGCCAAGATCTGGAAAGGACCCCTCAGTTGTTCCGTTTGGCCTTTTTGGAAAACCAAGATTTCAAATTAGACGAGTTCAAGCATCATTTAGTGGACTTTGCTTTGAATTTGGATACCAGTAATAATGCGCATGTTTTGAACTTAATTTATAACAGCTTACTGTATTCGAATGAAAGAGTAACCATTGTTGCGGACCAATTTACTCAATATTTGACTGCTGCGCTAAGCGATCCATCCAATTGCATAACTAAAATCTCTCTGATCACCGCATCATCCAAGGATAGTTTACCTGATCCAACTAAGAACTTGGGCTGGTGCGATTTCGTGGGGTGTATTCACGACATTTTCCAGGACAATGCTGAAGCCTTCCCAGAGAGAACCTGTGTTGTGGAGACTCCAACACTAAATTCCGACAAGTCCCGTTCTTTCACTTATCGCGACATCAACCGCACTTCTAACATAGTTGCCCATTATTTGATTAAAACAGGTATCAAAAGAGGTGATGTAGTGATGATCTATTCTTCTAGGGGTGTGGATTTGATGGTATGTGTGATGGGTGTCTTGAAAGCCGGCGCAACCTTTTCAGTTATCGACCCTGCATATCCCCCAGCCAGACAAACCATTTACTTAGGTGTTGCTAAACCACGTGGGTTGATTGTTATTAGAGCTGCTGGACAATTGGATCAACTAGTAGAAGATTACATCAATGATGAATTGGAGATTGTTTCAAGAATCAATTCCATCGCTATTCAAGAAAATGGTACCATTGAAGGTGGCAAATTGGACAATGGCGAGGATGTTTTGGCTCCATATGATCACTACAAAGACACCAGAACAGGTGTTGTAGTTGGACCAGATTCCAACCCAACCCTATCTTTCACATCTGGTTCCGAAGGTATTCCTAAGGGTGTTCTTGGTAGACATTTTTCCTTGGCTTATTATTTCAATTGGATGTCCAAAAGGTTCAACTTAACAGAAAATGATAAATTCACAATGCTGAGCGGTATTGCACATGATCCAATTCAAAGAGATATGTTTACACCATTATTTTTAGGTGCCCAATTGTATGTCCCTACTCAAGATGATATTGGTACACCGGGCCGTTTAGCGGAATGGATGAGTAAGTATGGTTGCACAGTTACCCATTTAACACCTGCCATGGGTCAATTACTTACTGCCCAAGCTACTACACCATTCCCTAAGTTACATCATGCGTTCTTTGTGGGTGACATTTTAACAAAACGTGATTGTCTGAGGTTACAAACCTTGGCAGAAAATTGCCGTATTGTTAATATGTACGGTACCACTGAAACACAGCGTGCAGTTTCTTATTTCGAAGTTAAATCAAAAAATGACGATCCAAACTTTTTGAAAAAATTGAAAGATGTCATGCCTGCTGGTAAAGGTATGTTGAACGTTCAGCTACTAGTTGTTAACAGGAACGATCGTACTCAAATATGTGGTATTGGCGAAATAGGTGAGATTTATGTTCGTGCAGGTGGTTTGGCCGAAGGTTATAGAGGATTACCAGAATTGAATAAAGAAAAATTTGTGAACAACTGGTTTGTTGAAAAAGATCACTGGAATTATTTGGATAAGGATAATGGTGAACCTTGGAGACAATTCTGGTTAGGTCCAAGAGATAGATTGTACAGAACGGGTGATTTAGGTCGTTATCTACCAAACGG")
L = str.lower("ATGACTAACGAAAAGGTCTGGATAGAGAAGTTGGATAATCCAACTCTTTCAGTGTTACCACATGACTTTTTACGCCCACAACAAGAACCTTATACGAAACAAGCTACATATTCGTTACAGCTACCTCAGCTCGATGTGCCTCATGATAGTTTTTCTAACAAATACGCTGTCGCTTTGAGTGTATGGGCTGCATTGATATATAGAGTAACCGGTGACGATGATATTGTTCTTTATATTGCGAATAACAAAATCTTAAGATTCAATATTCAACCAACGTGGTCATTTAATGAGCTGTATTCTACAATTAACAATGAGTTGAACAAGCTCAATTCTATTGAGGCCAATTTTTCCTTTGACGAGCTAGCTGAAAAAATTCAAAGTTGCCAAGATCTGGAAAGGACCCCTCAGTTGTTCCGTTTGGCCTTTTTGGAAAACCAAGATTTCAAATTAGACGAGTTCAAGCATCATTTAGTGGACTTTGCTTTGAATTTGGATACCAGTAATAATGCGCATGTTTTGAACTTAATTTATAACAGCTTACTGTATTCGAATGAAAGAGTAACCATTGTTGCGGACCAATTTACTCAATATTTGACTGCTGCGCTAAGCGATCCATCCAATTGCATAACTAAAATCTCTCTGATCACCGCATCATCCAAGGATAGTTTACCTGATCCAACTAAGAACTTGGGCTGGTGCGATTTCGTGGGGTGTATTCACGACATTTTCCAGGACAATGCTGAAGCCTTCCCAGAGAGAACCTGTGTTGTGGAGACTCCAACACTAAATTCCGACAAGTCCCGTTCTTTCACTTATCGCGACATCAACCGCACTTCTAACATAGTTGCCCATTATTTGATTAAAACAGGTATCAAAAGAGGTGATGTAGTGATGATCTATTCTTCTAGGGGTGTGGATTTGATGGTATGTGTGATGGGTGTCTTGAAAGCCGGCGCAACCTTTTCAGTTATCGACCCTGCATATCCCCCAGCCAGACAAACCATTTACTTAGGTGTTGCTAAACCACGTGGGTTGATTGTTATTA")
L500 = str.lower("ATGACTAACGAAAAGGTCTGGATAGAGAAGTTGGATAATCCAACTCTTTCAGTGTTACCACATGACTTTTTACGCCCACAACAAGAACCTTATACGAAACAAGCTACATATTCGTTACAGCTACCTCAGCTCGATGTGCCTCATGATAGTTTTTCTAACAAATACGCTGTCGCTTTGAGTGTATGGGCTGCATTGATATATAGAGTAACCGGTGACGATGATATTGTTCTTTATATTGCGAATAACAAAATCTTAAGATTCAATATTCAACCAACGTGGTCATTTAATGAGCTGTATTCTACAATTAACAATGAGTTGAACAAGCTCAATTCTATTGAGGCCAATTTTTCCTTTGACGAGCTAGCTGAAAAAATTCAAAGTTGCCAAGATCTGGAAAGGACCCCTCAGTTGTTCCGTTTGGCCTTTTTGGAAAACCAAGATTTCAAATTAGACGAGTTCAAGCATCATTTAGTGGACTTTGCTTTGAATTTGGATACCAG")
invading_fragments = {'500': L500,
                      '1000': L,
                      '2000': LY}

# genome-wide microhomology counts but with bins of 10kb
sequences_bins = pd.read_csv("./data/LYS2/LY_occurences_per_8bp_(for_rev_donor)_with_bins.csv")
sequences_bins.drop('sequences', axis=1, inplace=True)      # doesn't take the first column containing sequences

# Import the experimental contacts of the left DSB 10kb with the genome wide :
contacts = pd.read_csv("./data/LYS2/leftDSB_contacts_100000_110000_10kb.csv")
bins_id: List[str] = []
for i in range(len(contacts.index)):
    bins_id.append(contacts['chrom'][i] + '_' +
                   str(contacts['start_pos'][i]) + '_' +
                   str(contacts['end_pos'][i]))


contacts['id'] = bins_id
contacts = contacts.rename(columns={'Contact_frequency_with_chr5_100000-110000' : 'frequency'})

##########################################################################################################
#######                                      PARAMETERS                                            #######
##########################################################################################################


num_time_steps = 600        # Length of simulation in time steps
graph_resolution = 1        # save occupancy data at every nth time step. Plots will have this resolution at the x-axis

test_replicates = 1     # How many times to simulate, replicates
kon_group: Union[list[int], list[float]] = [0.8]    # binding probabilities for every binding try
koff1_group: Union[list[int], list[float]] = [0.4]      # dissociation probabilities for each bound particle
koff2_group: Union[list[int], list[float]]= [0.02]     # dissociation probabilities for each zipped fragments
ke1_group: Union[list[int], list[float]] = [1e-3]       # extension probability if last Rad54 of the SE is zipped
ke2_group: Union[list[int], list[float]] = [2e-4]       # extension probability for each zipped fragment
m_group: Union[list[int], list[float]] = [4]        # bindings allowed to occur per tethering
search_window_group: Union[list[int], list[float]] = [400]      # the genomic distance of the tethering effect (per side)
rad54_group: Union[list[int], list[float]] = [12]       # proportional to the length of invading strand (LY)
rdh54_group: Union[list[int], list[float]] = [4]        # proportional to the number of rad54
misalignments_cutoff: Union[list[int], list[float]] = [5]       # How many mismatches are allowed before break the zipping phase for the current donor
crosslink_density: Union[list[int], list[float]] = [500]        # minimum density to get a probability of detection equals to 1
donors_group: Union[list[int], list[float]] = [0]       # Additional donors ( without 'real' donor(s))

# Since the data needs to be outputted to files with human-readable names,we have to label the parameters with strings.
# For example 0005 is really 0.005

kon_group_names = [re.sub(r'[^\w]', '', str(n)) for n in kon_group]
koff1_group_names = [re.sub(r'[^\w]', '', str(n)) for n in koff1_group]
koff2_group_names = [re.sub(r'[^\w]', '', str(n)) for n in koff2_group]
ke1_group_names = [re.sub(r'[^\w]', '', str(n)) for n in ke1_group]
ke2_group_names = [re.sub(r'[^\w]', '', str(n)) for n in ke2_group]
rad54_group_names = [re.sub(r'[^\w]', '', str(n)) for n in rad54_group]
rdh54_group_names = [re.sub(r'[^\w]', '', str(n)) for n in rdh54_group]

#########################################################################################################
#######                                      FUNCTIONS                                            #######
#########################################################################################################

def find_occupancies(occupied_rad51: dict,
                     lys2_fragment: str,
                     additional_removals: Optional[list] = None,
                     lower_window: int = 0,
                     upper_window: int = 0,
                     n: Optional[int] = None) -> list[int]:

    indices = range(len(lys2_fragment)-7)
    if (occupied_rad51['bound'] == "unbound"):
        return(indices)

    remove = occupied_rad51['lys2_microhomology']
    for i in range(7):
        remove.append()



    positions = occupied_rad51['positions_microhomologies']
    pos2del = []
    indices = []
    for i in range(len(positions)):
        x1 = positions[i] - 7
        x2 = position[i] + 7
        if(x1 < 1):
           x1 = 1
        for j in range(x1, x2+1, 1):
            pos2del.append(j)

    if(additional_removals[0] != None):
        for i in range(len(additional_removals)):
            x1 = additional_removals[i] - 7
            x2 = additional_removals[i] + 7
            if (x1 < 1):
                x1 = 1
            for j in range(x1, x2 + 1, 1):
                pos2del.append(j)

    if(upper_window == 0 or upper_window > n-7):
        upper_window = n-7

    for w in range(lower_window, upper_window, 1):
        if(pos2del[w] == 0):
            indices.append(w)

    return(indices)




print('well done')
