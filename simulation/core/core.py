import numpy as np
import copy
from typing import Optional, Tuple

from simulation.proteins import RAD51, RAD54
from simulation.genome import Filament, Genome, Fragment, Dloop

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
                    rad54: RAD54,
                    initial_binding_tries: int,
                    filament: Filament,
                    kon: int | float,
                    bins_matrix: Optional[np.ndarray],
                    idx_to_bins: Optional[dict]) -> RAD51:
    new_rad51 = copy.deepcopy(rad51)
    # don't let those already occupied be chosen
    open_sites = rad51.find_occupancies(filament=filament,
                                        rad54_and_rdh=list(rad54.positions.keys()))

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

    remove = np.where(np.isin(matches, np.unique(rad51.bound_uid)))[0]
    if len(remove) > 0:
        matches = np.delete(matches, remove)
        identities = np.delete(identities, remove)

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
    for fragment in rad51.fragments.values():
        if fragment.extendable == 'yes' or fragment.extendable == 'nomore':
            continue
        if fragment.invaded == 'yes' or fragment.donor_type == 'potential':
            continue

        donor_chr_id, donor_chr_seq, donor_direction, donor_pos, donor_bin = \
            fragment.get_donor_information(genome=genome)

        #   check right side
        mismatches_counter = 0
        fragment_pos_right = fragment.span[1]
        current_donor_pos_right = donor_pos + fragment.size
        nb_pos_counter = 0
        while True:
            fragment_pos_right += 1
            current_donor_pos_right += 1
            nb_pos_counter += 1
            if nb_pos_counter > extendable_size:
                break
            if fragment_pos_right >= filament.length:
                break
            if current_donor_pos_right >= len(donor_chr_seq):
                break
            f = filament.sequence[fragment_pos_right]
            d = donor_chr_seq[current_donor_pos_right]
            if f != d:
                mismatches_counter += 1
                if mismatches_counter > mismatches_threshold:
                    break

        if mismatches_counter > mismatches_threshold:
            continue

        #   check left side
        fragment_pos_left = fragment.span[0]
        current_donor_pos_left = donor_pos
        nb_pos_counter = 0
        while True:
            fragment_pos_left -= 1
            current_donor_pos_left -= 1
            nb_pos_counter += 1
            if nb_pos_counter > extendable_size:
                break
            if fragment_pos_left == -1:
                break
            if current_donor_pos_left == -1:
                break
            f = filament.sequence[fragment_pos_left]
            d = donor_chr_seq[current_donor_pos_left]
            if f != d:
                mismatches_counter += 1
                if mismatches_counter > mismatches_threshold:
                    break
        if mismatches_counter > mismatches_threshold:
            continue

        new_rad51.fragments[fragment.uid].extendable = 'yes'
    return new_rad51


""""
#####################################################################
#######          INVASION / ZIPPING / DLOOP FORMATION         #######
#####################################################################
"""


def invasion(rad51: RAD51,
             rad54: RAD54) -> Tuple[RAD51, RAD54]:
    new_rad51 = copy.deepcopy(rad51)
    new_rad54 = copy.deepcopy(rad54)
    if len(np.where((rad51.donor_type == 'potential') | (rad51.donor_type == 'partial'))[0]) == 0:
        return new_rad51, new_rad54

    zipped = [dloop.uid for dloop in rad54.dloops]
    for ii_item, (pos, prot) in enumerate(new_rad54.positions.items()):
        if pos in zipped:
            continue

        if rad51.donor_type[pos] == 'potential':
            fragment_uid = rad51.bound_uid[pos]
            fragment_positions = new_rad51.fragments[fragment_uid].positions
            if prot == 'RAD54':
                new_dloop = Dloop()
                new_dloop.uid = pos
                span = []
                comp = ''
                if ii_item == len(rad54.positions) - 1:
                    span = [0, pos]
                    comp = '0_rad54'
                elif list(rad54.positions.values())[ii_item + 1] == 'RAD54':
                    span = [list(rad54.positions.keys())[ii_item + 1], pos]
                    comp = 'rad54_rad54'
                elif list(rad54.positions.values())[ii_item + 1] == 'RDH54':
                    span = [list(rad54.positions.keys())[ii_item + 1], pos]
                    comp = 'rdh54_rad54'

                new_dloop.span = span
                new_dloop.comp = comp
                new_dloop.size = new_dloop.span[1] - new_dloop.span[0] + 1
                new_dloop.type = 'potential'
                new_dloop.fragment_uid = fragment_uid

                new_rad54.dloops.append(new_dloop)
                new_rad51.fragments[fragment_uid].invaded = 'yes'
                new_rad51.invasion_status[span[0]:span[1] + 1] = 'yes'

                if not np.array_equal(np.arange(span[0], span[1] + 1), fragment_positions):
                    pos_to_remove = [x for x in fragment_positions if x not in np.arange(span[0], span[1] + 1)]
                    idx_to_remove = np.where(np.isin(new_rad51.fragments[fragment_uid].positions, pos_to_remove))[0]
                    kept_positions = np.delete(new_rad51.fragments[fragment_uid].positions, idx_to_remove)
                    new_rad51.fragments[fragment_uid].positions = kept_positions

                    new_rad51.bound_status[pos_to_remove] = 'no'
                    new_rad51.bound_type[pos_to_remove] = 'null'
                    new_rad51.bound_uid[pos_to_remove] = -1
                    new_rad51.donor_bin[pos_to_remove] = 'null'

                    new_rad51.fragments[fragment_uid].span = np.array([kept_positions[0], kept_positions[-1]])
                    if 0 in idx_to_remove:
                        new_rad51.fragments[fragment_uid].sequence = \
                            new_rad51.fragments[fragment_uid].sequence[idx_to_remove[-1] + 1:]
                    else:
                        new_rad51.fragments[fragment_uid].sequence = \
                            new_rad51.fragments[fragment_uid].sequence[:idx_to_remove[0]]

                    new_rad51.fragments[fragment_uid].donor_locations = \
                        np.delete(new_rad51.fragments[fragment_uid].donor_locations, idx_to_remove)
                    new_rad51.fragments[fragment_uid].donor_bins = 'null'

                continue

        elif rad51.donor_type[pos] == 'partial':
            fragment_uid = rad51.bound_uid[pos]
            fragment_positions = new_rad51.fragments[fragment_uid].positions
            if prot == 'RAD54':
                new_dloop = Dloop()
                new_dloop.uid = pos
                span = [rad51.fragments[fragment_uid].span[0], pos]
                new_dloop.span = span
                new_dloop.comp = 'mm_rad54'
                new_dloop.size = span[1] - span[0] + 1
                new_dloop.type = 'partial'
                new_dloop.fragment_uid = fragment_uid

                new_rad54.dloops.append(new_dloop)
                new_rad51.fragments[fragment_uid].invaded = 'yes'
                new_rad51.invasion_status[span[0]:span[1] + 1] = 'yes'

                if not np.array_equal(np.arange(span[0], span[1] + 1), fragment_positions):
                    pos_to_remove = [x for x in fragment_positions if x not in np.arange(span[0], span[1] + 1)]
                    idx_to_remove = np.where(np.isin(new_rad51.fragments[fragment_uid].positions, pos_to_remove))[0]
                    kept_positions = np.delete(new_rad51.fragments[fragment_uid].positions, idx_to_remove)
                    new_rad51.fragments[fragment_uid].positions = kept_positions

                    new_rad51.bound_status[pos_to_remove] = 'no'
                    new_rad51.bound_type[pos_to_remove] = 'null'
                    new_rad51.bound_uid[pos_to_remove] = -1
                    new_rad51.donor_bin[pos_to_remove] = 'null'

                    new_rad51.fragments[fragment_uid].span = np.array([kept_positions[0], kept_positions[-1]])
                    if 0 in idx_to_remove:
                        new_rad51.fragments[fragment_uid].sequence = \
                            new_rad51.fragments[fragment_uid].sequence[idx_to_remove[-1]+1:]
                    else:
                        new_rad51.fragments[fragment_uid].sequence = \
                            new_rad51.fragments[fragment_uid].sequence[:idx_to_remove[0]]

                    new_rad51.fragments[fragment_uid].donor_locations = \
                        np.delete(new_rad51.fragments[fragment_uid].donor_locations, idx_to_remove)
                    new_rad51.fragments[fragment_uid].donor_bins = 'null'

                continue

    return new_rad51, new_rad54
