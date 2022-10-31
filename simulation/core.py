import numpy as np
import copy
from typing import Optional, Tuple

from .proteins import RAD51, RAD54, RDH54
from .genome import Filament, Genome, Fragment
from utils.tools import find_nearest, is_debug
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
                  extendable_size: int,
                  microhomology_size: int = 8) -> RAD51:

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

        if filament_left == '':
            filament_left = filament.sequence[0:fragment]
        if donor_left == '':
            donor_left = donor_chr_seq[0:donor_pos]

        if len(filament_left) != len(donor_left):
            if len(filament_left) < len(donor_left):
                donor_left = donor_chr_seq[donor_pos - len(filament_left):donor_pos]
            elif len(donor_left) < len(filament_left):
                filament_left = filament.sequence[fragment - len(donor_left):fragment]

        if len(filament_right) != len(donor_right):
            if len(filament_right) < len(donor_right):
                donor_right = donor_chr_seq[donor_pos + microhomology_size:donor_pos + len(filament_right)]
            elif len(donor_left) < len(filament_left):
                filament_right = filament.sequence[fragment + microhomology_size:fragment + len(donor_right)]

        fragment_filament = filament_left + fragment_sequence + filament_right
        fragment_donor = donor_left + fragment_sequence + donor_right

        if hamming_distance(fragment_filament, fragment_donor) > mismatches_threshold:
            continue
        else:
            extendable = np.append(extendable, fragment)

    new_rad51.extendable = extendable
    new_rad51.fragments[current_uid].extendable = 'yes'

    return new_rad51


""""
#####################################################################
#######               MICROHOMOLOGIES TETHERING               #######
#####################################################################
"""


def tethering(rad51: RAD51,
              rad54: RAD54,
              rdh54: RDH54,
              filament: Filament,
              genome: Genome,
              mismatches_threshold: int | float) -> RAD51:
    new_rad51 = copy.deepcopy(rad51)
    correct_bindings = np.random.permutation(rad51.extendable)
    if len(correct_bindings) == 0:
        return new_rad51

    for ii_binding in correct_bindings:
        microhomology_sequence = filament.mh_sequences[ii_binding]
        microhomology_uid = filament.microhomologies[ii_binding].uid
        microhomology_positions = np.arange(ii_binding, ii_binding + 8, 1)

        donor_chr_id, donor_chr_seq, donor_direction, \
            donor_pos, donor_bin = rad51.get_donor_information(uid=ii_binding, genome=genome)

        boundaries = set_extension_boundaries(rad51=new_rad51, rad54=rad54, rdh54=rdh54, current_pos=ii_binding)

        filament_seq = filament.sequence
        pattern_size = 8
        subfilament = {'tethering_positions': np.arange(boundaries[0], boundaries[1] + 1),
                       'sequence': filament_seq[boundaries[0]:boundaries[1] + 1],
                       'sequence_left': filament_seq[boundaries[0]:ii_binding],
                       'sequence_right': filament_seq[ii_binding + 8:boundaries[1] + 1]}

        subdonor_start = donor_pos - (ii_binding - boundaries[0])
        subdonor_end = donor_pos + (boundaries[1] - ii_binding)
        subdonor = {'tethering_positions': np.arange(subdonor_start, subdonor_end + 1),
                    'sequence': donor_chr_seq[subdonor_start:subdonor_end + 1],
                    'sequence_left': donor_chr_seq[subdonor_start:donor_pos + 1],
                    'sequence_right': donor_chr_seq[donor_pos + 8:subdonor_end + 1]}

        fragment_positions, fragment_mismatches, donor_positions = \
            extend_microhomology(subfilament=subfilament, subdonor=subdonor, mh_position=ii_binding,
                                 mh_sequence=microhomology_sequence, donor_position=donor_pos,
                                 pattern_size=len(microhomology_sequence), mismatches_threshold=mismatches_threshold)

        complete_donor_positions = \
            [donor_chr_id + '_' + donor_direction + '_' + str(donor_positions[i]) for i in range(len(donor_positions))]
        identities = np.array(np.repeat('homology', len(fragment_positions)), dtype='<U12')
        heterologies = np.where(np.isin(fragment_positions, fragment_mismatches))[0]
        identities[heterologies] = 'heterology'

        if fragment_positions[0] == boundaries[0] and fragment_positions[-1] == boundaries[1]:
            donor_type = np.array(np.repeat('potential', len(fragment_positions)), dtype='<U12')
        else:
            donor_type = np.array(np.repeat('dispersed', len(fragment_positions)), dtype='<U12')

        overlaps = np.where(np.isin(new_rad51.microhomologies, fragment_positions))[0]
        new_rad51.microhomologies = np.delete(new_rad51.microhomologies, overlaps)

        new_rad51.bound_status[fragment_positions] = 'yes'
        new_rad51.bound_type[fragment_positions] = identities
        new_rad51.bound_uid[fragment_positions] = microhomology_uid
        new_rad51.donor_bin[fragment_positions] = donor_bin
        new_rad51.donor_location[fragment_positions] = complete_donor_positions
        new_rad51.donor_type[fragment_positions] = donor_type

    return new_rad51


""""
#####################################################################
#######                  EXTEND MICORHOMOLOGIES               #######
#####################################################################
"""


def extend_microhomology(subfilament: dict,
                         subdonor: dict,
                         mh_position: int,
                         mh_sequence: str,
                         donor_position: int,
                         pattern_size: int,
                         mismatches_threshold: int | float) -> Tuple:
    mismatches_counter = 0
    mismatches_pos_right = np.array([], dtype=int)
    growing_filament_sequence_right = ''
    growing_filament_sequence_pos_right = []
    growing_donor_sequence_right = ''
    growing_donor_pos_right = []
    for ii_r, (f, d) in enumerate(zip(subfilament['sequence_right'], subdonor['sequence_right'])):
        if ii_r % pattern_size == 0:
            mismatches_counter = 0
        if f != d:
            mismatches_counter += 1
            if mismatches_counter > mismatches_threshold:
                break
            else:
                mismatches_pos_right = np.append(mismatches_pos_right, mh_position + 8 + ii_r)
                growing_filament_sequence_right += f
                growing_donor_sequence_right += d
                growing_filament_sequence_pos_right.append(mh_position + 8 + ii_r)
                growing_donor_pos_right.append(donor_position + 8 + ii_r)
        else:
            growing_filament_sequence_right += f
            growing_donor_sequence_right += d
            growing_filament_sequence_pos_right.append(mh_position + 8 + ii_r)
            growing_donor_pos_right.append(donor_position + 8 + ii_r)

    mismatches_pos_left = np.array([], dtype=int)
    growing_filament_sequence_left = ''
    growing_filament_sequence_pos_left = []
    growing_donor_sequence_left = ''
    growing_donor_pos_left = []
    for ii_l, (f, d) in enumerate(zip(subfilament['sequence_left'][::-1], subdonor['sequence_left'][::-1])):
        if ii_l % pattern_size == 0:
            mismatches_counter = 0
        if f != d:
            mismatches_counter += 1
            if mismatches_counter > mismatches_threshold:
                break
            else:
                mismatches_pos_left = np.append(mismatches_pos_left, mh_position - ii_l - 1)
                growing_filament_sequence_left += f
                growing_donor_sequence_left += d
                growing_filament_sequence_pos_left.append(mh_position - ii_l - 1)
                growing_donor_pos_left.append(donor_position - ii_l - 1)
        else:
            growing_filament_sequence_left += f
            growing_donor_sequence_left += d
            growing_filament_sequence_pos_left.append(mh_position - ii_l - 1)
            growing_donor_pos_left.append(donor_position - ii_l - 1)

    growing_filament_sequence_left = growing_filament_sequence_left[::-1]
    growing_filament_sequence_pos_left = growing_filament_sequence_pos_left[::-1]
    growing_donor_sequence_left = growing_donor_sequence_left[::-1]
    growing_donor_pos_left = growing_donor_pos_left[::-1]
    mismatches_pos_left = mismatches_pos_left[::-1]

    if len(growing_filament_sequence_pos_left) == 0:
        fragment_start_pos = mh_position
        donor_start_pos = donor_position
    else:
        fragment_start_pos = growing_filament_sequence_pos_left[0]
        donor_start_pos = growing_donor_pos_left[0]

    if len(growing_filament_sequence_pos_right) == 0:
        fragment_end_pos = mh_position + 8
        donor_end_pos = donor_position + 8
    else:
        fragment_end_pos = growing_filament_sequence_pos_right[-1]
        donor_end_pos = growing_donor_pos_right[-1]

    fragment_positions = np.arange(fragment_start_pos, fragment_end_pos, 1)

    fragment_mismatches = np.array([], dtype=int)
    if mismatches_threshold > 0:
        fragment_mismatches = np.concatenate([mismatches_pos_left, mismatches_pos_right], dtype=int)
    if is_debug():
        fragment_sequence = growing_filament_sequence_left + mh_sequence + growing_filament_sequence_right
        donor_sequence = growing_donor_sequence_left + mh_sequence + growing_donor_sequence_right

    donor_positions = np.arange(donor_start_pos, donor_end_pos, 1)


    return fragment_positions, fragment_mismatches, donor_positions


""""
#####################################################################
#######                  SET EXTENSION BOUNDARIES             #######
#####################################################################
"""


def set_extension_boundaries(current_pos: int,
                             rad51: RAD51,
                             rad54: RAD54,
                             rdh54: RDH54) -> list[int]:
    boundaries = [
        find_nearest(array=rad54.positions, key=current_pos, mode='lower', _max=len(rad51.positions)),
        find_nearest(array=np.concatenate([rad54.positions, rdh54.positions]),
                     key=current_pos + 8, mode='upper', _max=len(rad51.positions))
    ]

    if len(np.where(rad51.donor_type == 'potential')[0]) > 0:
        nearest_potential_donor_pos_lower = find_nearest(array=np.where(rad51.donor_type == 'potential')[0],
                                                         key=current_pos, mode='lower', _max=len(rad51.positions))

        nearest_potential_donor_pos_upper = find_nearest(array=np.where(rad51.donor_type == 'potential')[0],
                                                         key=current_pos + 8, mode='upper', _max=len(rad51.positions))

        if nearest_potential_donor_pos_lower > boundaries[0]:
            boundaries[0] = nearest_potential_donor_pos_lower
        if nearest_potential_donor_pos_upper < boundaries[1]:
            boundaries[1] = nearest_potential_donor_pos_upper

    return boundaries


""""
#####################################################################
#######          INVASION / ZIPPING / DLOOP FORMATION         #######
#####################################################################
"""

