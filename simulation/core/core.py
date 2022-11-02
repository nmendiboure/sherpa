import numpy as np
import copy
from typing import Optional

from simulation.proteins import RAD51
from simulation.genome import Filament, Genome, Fragment
from utils.alignments import hamming_distance

"""
#########################################################################################################
#######                                 CORE FUNCTIONS                                            #######
#########################################################################################################
"""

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
    open_sites = rad51.find_occupancies(filament=filament)  # indexes of unoccupied sites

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

    remove = np.where(np.isin(rad51.microhomologies, matches))[0]
    matches = np.delete(matches, remove)
    new_rad51.microhomologies = np.append(rad51.microhomologies, matches)

    for ii_match, match in enumerate(matches):
        match_cover = np.arange(match, match + 8)
        chr_id, direction, pos = donor_locations[ii_match].split('_')
        match_donor_positions = [chr_id + '_' + direction + '_' + str(int(pos) + i) for i in range(8)]
        match_uid = filament.microhomologies[match].uid
        new_rad51.state = 'bound'
        new_rad51.bound_status[match_cover] = 'yes'
        new_rad51.bound_type[match_cover] = identities[ii_match]
        new_rad51.bound_uid[match_cover] = match_uid
        new_rad51.donor_bin[match_cover] = bins[ii_match]

        new_fragment = Fragment(sequence=filament.mh_sequences[match], uid=match_uid)
        new_fragment.positions = match_cover
        new_fragment.span = np.array([match_cover[0], match_cover[-1]])
        new_fragment.donor_locations = match_donor_positions
        new_fragment.donor_bins = bins[ii_match]
        new_rad51.fragments[match_uid] = new_fragment

    return new_rad51


""""
#####################################################################
#######              EXTENDABLE MICROHOMOLOGIES               #######
#####################################################################
"""


def is_extendable(rad51: RAD51,
                  filament: Filament,
                  genome: Genome,
                  mismatches_threshold: int,
                  extendable_size: int) -> RAD51:

    new_rad51 = copy.deepcopy(rad51)
    extendable = np.array([], dtype=int)
    current_uid = 0
    
    for fragment in rad51.fragments.values():
        if fragment.extendable == 'yes' or fragment.invaded == 'yes' or fragment.donor_type == 'potential':
            continue

        current_uid = fragment.uid
        fragment_size = fragment.size
        fragment_span = fragment.span
        fragment_sequence = fragment.sequence
        filament_left = filament.sequence[fragment_span[0] - extendable_size:fragment_span[0]]
        filament_right = filament.sequence[fragment_span[1] + 1:fragment_span[1] + 1 + extendable_size]

        donor_chr_id, donor_chr_seq, donor_direction, \
            donor_pos, donor_bin = fragment.get_donor_information(genome=genome)
        donor_left = donor_chr_seq[donor_pos - extendable_size:donor_pos]
        donor_right = donor_chr_seq[donor_pos + fragment_size:donor_pos + fragment_size + extendable_size]

        if len(filament_left) != len(donor_left):
            if filament_left == '' or donor_left == '':
                if filament_left == '':
                    if fragment_span[0] == 0:
                        filament_left = ''
                        donor_left = ''
                    else:
                        filament_left = filament.sequence[0:fragment_span[0]]
                        donor_left = donor_chr_seq[donor_pos - len(filament_left):donor_pos]

                elif donor_left == '':
                    if donor_pos == 0:
                        filament_left = ''
                        donor_left = ''
                    else:
                        donor_left = donor_chr_seq[0:donor_pos]
                        filament_left = filament.sequence[fragment_span[0] - len(donor_left):fragment_span[0]]

            elif len(filament_left) < len(donor_left):
                donor_left = donor_chr_seq[donor_pos - len(filament_left):donor_pos]

            elif len(donor_left) < len(filament_left):
                filament_left = filament.sequence[fragment_span[0] - len(donor_left):fragment_span[0]]

        if len(filament_right) != len(donor_right):
            if filament_right == '' or donor_right == '':
                if filament_right == '':
                    if fragment_span[1] == filament.length-1:
                        filament_right = ''
                        donor_right = ''
                    else:
                        filament_right = filament.sequence[fragment_span[1]+1:filament.length]
                        donor_right = donor_chr_seq[donor_pos + fragment_size:donor_pos + fragment_size + len(filament_right)]

                elif donor_right == '':
                    if donor_pos + fragment_size == len(donor_chr_seq)-1:
                        filament_right = ''
                        donor_right = ''
                    else:
                        donor_right = donor_chr_seq[donor_pos + fragment_size:len(donor_chr_seq)]
                        filament_right = filament.sequence[fragment_span[1]:fragment_span[1] + len(donor_right)]

            elif len(filament_right) < len(donor_right):
                donor_right = donor_chr_seq[
                              donor_pos + fragment_size:donor_pos + fragment_size + len(filament_right)]

            elif len(donor_right) < len(filament_right):
                filament_right = filament.sequence[fragment_span[1]:fragment_span[1] + len(donor_right)]

        fragment_filament = filament_left + fragment_sequence + filament_right
        fragment_donor = donor_left + fragment_sequence + donor_right

        if len(fragment_filament) != len(fragment_donor):
            print("ERROR")

        if hamming_distance(fragment_filament, fragment_donor) > mismatches_threshold:
            continue
        else:
            extendable = np.append(extendable, fragment.uid)
            new_rad51.fragments[current_uid].extendable = 'yes'

    new_rad51.extendable = extendable

    return new_rad51


""""
#####################################################################
#######          INVASION / ZIPPING / DLOOP FORMATION         #######
#####################################################################
"""

