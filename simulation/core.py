import numpy as np
import pandas as pd
import copy
from typing import Optional

from .proteins import RAD51
from .experiment import Occupancies
from .genome import Filament,  MicroHomology
from utils.tools import varange, split_sequence_in_subsequences
from utils.alignments import hamming_distance

"""
#########################################################################################################
#######                                 CORE FUNCTIONS                                            #######
#########################################################################################################
"""

""""
#####################################################################
#######           FIND FREE / UN-OCCUPIED SITES               #######
#####################################################################
"""


def find_occupancies(rad51_occupancies: RAD51,
                     current_filament: Filament,
                     additional_removals: Optional[np.array] = None,
                     lower_window: Optional[int] = -1,
                     upper_window: Optional[int] = 10 ** 6) -> np.array:

    """
    Find free sites on nucleo-protein filament that are not yet bound to a micro-homology

    :param rad51_occupancies: RAD51 Object that occupancies' information
    (positions of micro-homology, identities, bins etc ...)
    :param current_filament: Filament object with current filament uid, length, sequences, self-micros etc ...
    :param additional_removals: list of additional sites to set as occupied on the NPF
    :param lower_window: For tethering step, lower boundary to bound micro-homologies on the NPF
    :param upper_window: For tethering step, upper boundary to bound micro-homologies on the NPF
    :return: list of position of sites that are free on the NPF
    """

    indices = np.arange(current_filament.length - 7)

    if rad51_occupancies.state == "unbound":
        return indices

    pos_rm = varange(rad51_occupancies.positions, 7)

    lw_rm, up_rm, add_rm = (np.array([], dtype=int) for _ in range(3))

    if additional_removals is not None:
        add_rm = varange(additional_removals, 7)

    if lower_window < 0:
        lower_window = 0
    lw_rm = np.arange(lower_window)

    if upper_window > current_filament.length:
        upper_window = current_filament.length
    up_rm = np.arange(upper_window, current_filament.length)

    # pd.unique is faster than np.unique because it doesnt sort
    rm = pd.unique(np.concatenate([lw_rm, up_rm, pos_rm, add_rm]))
    rm = rm[np.where((rm >= 0) & (rm < len(indices)))[0]]
    new_indices = np.delete(indices, rm)

    return new_indices


""""
#####################################################################
#######       CHECK FOR MHs WITHIN THE FRAGMENT ITSELF        #######
#####################################################################
"""


def choose_self_micros(donor_index: np.ndarray,
                       current_filament: Filament) -> np.ndarray:

    """
    Choose the binding site of a 8nts micro-homology when this one occurs multiple times on the NPF itself
    :param donor_index: list of site's positions that will be bound
    :param current_filament: Filament object with current filament uid, length, sequences, self-micros etc ...
    :return: A modified donor_index that takes into account the positions of self-micro-homologies
    """

    new_donor_index = copy.deepcopy(donor_index)
    for idx, position in enumerate(donor_index):
        if position in current_filament.self_micros.keys():
            candidates = current_filament.self_micros[position]
            chosen_one = int(np.random.choice(candidates, replace=False, size=1))
            new_donor_index[idx] = chosen_one

    return new_donor_index

""""
#####################################################################
#######          GENOME WIDE SEARCH FOR HOMOLOGY              #######
#####################################################################
"""


def genome_wide_sei(rad51: RAD51,
                    initial_binding_tries: int,
                    filament: Filament,
                    kon: int | float,
                    bins_matrix: Optional[np.ndarray],
                    idx_to_bins: Optional[dict]) -> RAD51:

    new_rad51 = copy.deepcopy(rad51)
    # don't let those already occupied be chosen
    open_sites = find_occupancies(rad51_occupancies=rad51,
                                  current_filament=filament)  # indexes of unoccupied sites

    if len(open_sites) == 0:  # if all the sites are occupied
        return new_rad51

    matches = np.array([], dtype=int)
    bins = np.array([], dtype='<U22')
    donor_locations = np.array([], dtype='<U16')

    for binding_try in range(initial_binding_tries):
        if len(open_sites) == 1:
            # if there is only one available site,the last remaining site appends the vector matches
            current_match = open_sites[0]

        else:
            # We draw a site among those available which will be matched with an MH according to the respective
            # probabilities of the MHs :

            probs1 = \
                filament.mh_probabilities[open_sites] / np.sum(filament.mh_probabilities[open_sites])
            current_match = np.random.choice(open_sites, size=1, replace=False, p=probs1)[0]

        matches = np.append(matches, current_match)
        current_microhomology = filament.microhomologies[current_match]
        current_match_contact_freq = bins_matrix[current_match, :]
        bins_encounters_idx = np.where(current_match_contact_freq > 0)[0]
        candidate_bins = [idx_to_bins[x] for x in bins_encounters_idx]
        probs2 = \
            current_match_contact_freq[bins_encounters_idx] / np.sum(current_match_contact_freq[bins_encounters_idx])
        current_bin = np.random.choice(candidate_bins, replace=False, p=probs2)
        current_match_exact_location = current_microhomology.get_location_within_bin(current_bin)
        bins = np.append(bins, current_bin)
        donor_locations = np.append(donor_locations, current_match_exact_location)

        # Where there is a match with an MH, we consider that the site concerned is no longer available, we remove it
        # from the index open.sites; To be sure that the next matches will not overlap with the previous ones,
        # we have to remove from the index the 7 positions upstream and downstream of the match.

        open_sites = \
            np.delete(open_sites, np.where(np.isin(open_sites, np.arange(current_match - 7, current_match + 8))))
        if len(open_sites) == 0:
            break

    # Choose if/which binds; successes : list of sample position among the matches where the probability of
    # association is good enough to have a bound;
    successes = np.random.choice([True, False], replace=True, size=len(matches), p=[kon, 1 - kon])
    matches = matches[successes]
    bins = bins[successes]
    donor_locations = donor_locations[successes]
    identities = np.repeat('homology', len(matches))

    if len(matches) == 0:
        # if no one match has a good enough probability Kon to be binding site ;
        return new_rad51

    new_rad51.state = 'bound'
    new_rad51.bound_status[matches] = 'yes'
    new_rad51.bound_type[matches] = identities
    new_rad51.donor_bin[matches] = bins
    new_rad51.donor_location[matches] = donor_locations

    return new_rad51

























    # if len(open_sites) == 1:
    #     # if there is only one available site,the last remaining site appends the vector matches
    #     match = open_sites[0]
    #
    # else:
    #     # We draw a site among those available which will be matched with an MH according to the respective
    #     # probabilities of the MHs :
    #
    #     probs1 = \
    #         filament.mh_probabilities[open_sites] / np.sum(filament.mh_probabilities[open_sites])
    #     match = np.random.choice(open_sites, size=1, replace=False, p=probs1)[0]
    #
    # successes = np.random.choice([True, False], replace=True, size=1, p=[kon, 1 - kon])
    # if not successes:
    #     return RAD51(bound=rad51_occupancies.state,
    #                  donor_type=np.array([], dtype='<U12'),
    #                  donor_location=np.array([], dtype='<U16'),
    #                  mh_positions=np.array([], dtype=int),
    #                  span=np.array([], dtype=object),
    #                  genome_bins=np.array([], dtype='<U22'))
    #
    # microhomology = filament.microhomologies[match]
    # match_contact_freq = bins_matrix[match, :]
    # bins_encounters_idx = np.where(match_contact_freq > 0)[0]
    # candidate_bins = [idx_to_bins[x] for x in bins_encounters_idx]
    # probs2 = match_contact_freq[bins_encounters_idx] / np.sum(match_contact_freq[bins_encounters_idx])
    # donor_bin = np.random.choice(candidate_bins, replace=False, p=probs2)
    # donor_location = microhomology.get_location_within_bin(donor_bin)
    # donor_chr_id, donor_direction, donor_pos = donor_location.split('_')
    # donor_pos = int(donor_pos)
    # donor_chr_seq = ''
    # if donor_direction == '5to3':
    #     donor_chr_seq = genome.chr_sequences[donor_chr_id]
    # elif donor_direction == '3to5':
    #     donor_chr_seq = reverse_complement(genome.chr_sequences[donor_chr_id])
    #
    # open_sites = np.delete(open_sites, np.where(np.isin(open_sites, np.arange(match, match + 8))))
    #
    # closest_rad54_low = find_nearest(array=rad54_positions, key=match, mode='lower', filament=filament.sequence)
    # closest_rad54_or_rdh54_up = find_nearest(array=np.concatenate([rad54_positions, rdh54_positions]),
    #                                          key=match,
    #                                          mode='upper',
    #                                          filament=filament.sequence)
    #
    # tethering(current_filament=filament,
    #           current_match=match,
    #           current_microhomology=microhomology,
    #           chr_seq=donor_chr_seq,
    #           donor_pos=donor_pos,
    #           mismatches_threshold=mismatches,
    #           boundaries=[closest_rad54_low, closest_rad54_or_rdh54_up],
    #           open_sites=open_sites)
    #
    # print('DONE')


def tethering(current_filament: Filament,
              current_match: int,
              current_microhomology: MicroHomology,
              chr_seq: str,
              donor_pos: int,
              mismatches_threshold: int | float,
              boundaries: list[int],
              open_sites: np.ndarray):

    filament_seq = current_filament.sequence
    rad51_fragment = current_microhomology.sequence
    pattern_size = len(current_microhomology.sequence)
    subfilament = {'tethering_positions': np.arange(boundaries[0], boundaries[1]),
                   'sequence': filament_seq[boundaries[0]:boundaries[1]],
                   'sequence_split_left': split_sequence_in_subsequences(filament_seq[boundaries[0]:current_match],
                                                                         pattern_size, mode='left'),
                   'sequence_split_right': split_sequence_in_subsequences(filament_seq[current_match + 8:boundaries[1]],
                                                                          pattern_size, mode='right')}
    subdonor_start = donor_pos - (current_match - boundaries[0])
    subdonor_end = donor_pos + (boundaries[1] - current_match)
    subdonor = {'tethering_positions': np.arange(subdonor_start, subdonor_end),
                'sequence': chr_seq[subdonor_start:subdonor_end],
                'sequence_split_left': split_sequence_in_subsequences(chr_seq[subdonor_start:donor_pos],
                                                                      pattern_size, mode='left'),
                'sequence_split_right': split_sequence_in_subsequences(chr_seq[donor_pos+8:subdonor_end],
                                                                       pattern_size, mode='left')}

    mismatches_counter = 0
    growing_sequence_left = ''
    growing_pos_filament_left = []
    growing_pos_donor_left = []
    growing_sequence_right = ''
    growing_pos_filament_right = []
    growing_pos_donor_right = []

    for ii_l, (f, d) in enumerate(zip(subfilament['sequence_split_left'], subdonor['sequence_split_left'])):
        if ii_l % 2 == 0:
            mismatches_counter = 0
        mismatches_counter += hamming_distance(f, d)
        if mismatches_counter > mismatches_threshold:
            break
        else:
            growing_sequence_left = f + growing_sequence_left
            growing_pos_filament_left.append(subfilament['tethering_positions'])
            growing_pos_donor_left.append(0)
    for ii_r, (f, d) in enumerate(zip(subfilament['sequence_split_right'], subdonor['sequence_split_right'])):
        if ii_r % 2 == 0:
            mismatches_counter = 0
        mismatches_counter += hamming_distance(f, d)
        if mismatches_counter > mismatches_threshold:
            break
        else:
            growing_sequence_right += f
            growing_pos_filament_right.append(0)

            growing_pos_donor_right.append(0)
    growing_sequence = growing_sequence_left + current_microhomology.sequence + growing_sequence_right


    print('DONE')

""""
#####################################################################
#######          INVASION / ZIPPING / DLOOP FORMATION         #######
#####################################################################
"""


def invasion(current_rad54: int,
             donor_occupancy: Occupancies,
             current_filament: Filament,
             positions_rad54: list[int],
             positions_rdh54: list[int],
             basal_zip_length: int = 8) -> tuple[int, int] | None:

    """
    Dloop formation

    :param current_rad54: position of current rad54 that will zip the filament to another rad554/rdh54
    :param donor_occupancy: state of all well bound mh (heterologous or homologous)
    :param current_filament: Filament object with current filament uid, length, sequences, self-micros etc ...
    :param positions_rad54: list of position of all rad54
    :param positions_rdh54: list of position of all rdh54
    :param basal_zip_length: number of minimum required bound nucleotides to engage an invasion
    :return: tuple with position of beginning and position of ending of the invaded filament
    """

    if donor_occupancy.donor_type[current_rad54] != 'homology':
        return None

    # initialize the portion of nts to zip ;
    # start : current rad54 ;
    # stop : nearest rad54 or rdh54 from the start position ;
    # invaded_filament : sequence of nts between start and stop ;

    start_pos = current_rad54
    if start_pos == np.max(positions_rad54):
        # Terminal DLoop
        stop_pos = current_filament.length - 1
    else:
        # Internal DLoop
        nearest_stop = np.concatenate((positions_rad54[positions_rad54 > [start_pos]],
                                       positions_rdh54[positions_rdh54 > [start_pos]]))
        stop_pos = np.min(nearest_stop) - 1

    invaded_length = stop_pos - start_pos + 1
    if start_pos == stop_pos or invaded_length < basal_zip_length:
        return None
    else:
        return start_pos, stop_pos
