import numpy as np
import pickle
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

    """
    :param rad51: RAD51 object, contains information of formed fragments, bound microhomologies and NFP occupancies
    :param rad54: RAD54 object, contains information about the motor rad54 and paralogous rdh54, and formed dloops
    :param initial_binding_tries: int, maximum number of combination of binding sites
    :param filament: Filament object, contains current filament identity, length, sequence, and microhomologies
    :param kon: int or float, probability of association for a microhomology when the filament is sharing homology
    :param bins_matrix: np.ndarray, matrix of contacts weighted for each possible microhomology in the filament
    :param idx_to_bins: dict, keys are index and values correspond to genome bins
    :return: RAD51 object, a modified copy of the given one in argument,
        with new association and occupancies on the filament
    """
    #   Deepcopy of rad51 object to not affect the original
    new_rad51 = pickle.loads(pickle.dumps(rad51))

    #   Find on the filament the sites that have not been bound to a DNA molecule
    #   Don't let those already occupied be chosen
    open_sites = rad51.find_occupancies(filament=filament,
                                        rad54_and_rdh=list(rad54.positions.keys()))

    #   If all the sites are occupied
    if len(open_sites) == 0:
        return new_rad51

    #   Declare empty np.ndarray :
    #       matches : contains all the sites on the filament that will be bound to a microhomology
    #       bins : contains the donor bin (e.g 'chr2_50000_60000') for each match
    #       donor_locations : contains the exact donor location, ie : chromosome number + strand + positions
    #           for instance 'chr2_3to5_56984'
    matches = np.array([], dtype=int)
    bins = np.array([], dtype='<U22')
    donor_locations = np.array([], dtype='<U16')

    for binding_try in range(initial_binding_tries):
        if len(open_sites) == 1:
            # If there is only one available site,the last remaining site appends the vector matches
            current_match = open_sites[0]

        else:
            #   We draw a site at random among those available
            #   which will be matched with an MH according to :
            #       1) the probability for the filament to contact a specific bin
            #       2) the number of occurrence a microhomology occurs in that specific bin

            probs1 = \
                filament.mh_probabilities[open_sites] / np.sum(filament.mh_probabilities[open_sites])
            current_match = np.random.choice(open_sites, size=1, replace=False, p=probs1)[0]

        matches = np.append(matches, current_match)
        current_microhomology = filament.microhomologies[current_match]
        current_match_contact_freq = bins_matrix[current_match, :]

        #   Now for the current match we want to check every bin in which this microhomology may be present
        bins_encounters_idx = np.where(current_match_contact_freq > 0)[0]
        candidate_bins = [idx_to_bins[x] for x in bins_encounters_idx]
        #   To draw a bin at random, we weight the random choice by the number of occurrences of the
        #       microhomology in each bin + the contact frequency of filament in each bin
        probs2 = \
            current_match_contact_freq[bins_encounters_idx] / np.sum(current_match_contact_freq[bins_encounters_idx])

        current_bin = np.random.choice(candidate_bins, replace=False, p=probs2)
        current_match_exact_location = current_microhomology.choose_location_within_bin(current_bin)

        #   Thus we have for the current match, a bin location and an exact donor position
        bins = np.append(bins, current_bin)
        donor_locations = np.append(donor_locations, current_match_exact_location)

        #   Where there is a match with an MH, we consider that the site concerned is no longer available,
        #   we remove it from the index open.sites;
        #   To be sure that the next matches will not overlap with the previous ones,
        #   we have to remove from the index the 7 positions upstream and downstream of the match.

        open_sites = \
            np.delete(open_sites, np.where(np.isin(open_sites, np.arange(current_match - 7, current_match + 8))))
        if len(open_sites) == 0:
            break

    #   Choose if/which binds; successes : list of sample position among the matches where the probability of
    #   association is good enough to have a bound.
    successes = np.random.choice([True, False], replace=True, size=len(matches), p=[kon, 1 - kon])

    #   Only keep what is successful
    matches = matches[successes]
    bins = bins[successes]
    donor_locations = donor_locations[successes]

    #   Bound microhomology are considered as homologous, at least for a while ;
    #   Later, if we try to extend them they may become more and more heterologous because we're on the wrong donor ...
    identities = np.repeat('homology', len(matches))

    if len(matches) == 0:
        # if no one match has a good enough probability Kon to be binding site ;
        return new_rad51

    #   Remove what is already stored in the RAD51 object to prevent duplicates
    remove = np.where(np.isin(matches, np.unique(rad51.bound_uid)))[0]
    if len(remove) > 0:
        matches = np.delete(matches, remove)
        identities = np.delete(identities, remove)

    #   Keep up to date the filament constitution and the rad51 occupancies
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
        new_fragment.donor_bin = bins[ii_match]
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

    """
    :param rad51: RAD51 object, contains information of formed fragments, bound microhomologies and NFP occupancies
    :param filament: Filament object, contains current filament identity, length, sequence, and microhomologies
    :param genome: Genome object, contains the yeast_genome sequences per chromosome
    :param mismatches_threshold: int, the maximum number of mismatches allowed for the extendable fragment
    :param extendable_size: int, number of nucleotides we want to check their homology at both sides of each bound
        fragment or microhomology
    :return: RAD51 object, with information about the extendability of newly bound fragments/microhomologies
    """

    #   Deepcopy of rad51 object to not affect the original
    new_rad51 = pickle.loads(pickle.dumps(rad51))

    #   For each fragment in those we have bound to our filament
    #   We look is the current fragment has already been classified previously as extendable or if
    #   at the opposite it is no more extendable because of too high number of mismatches during tethering step

    #   For remember, a Fragment corresponds to a part of the invading filament that shares homology with a DNA
    #   molecule somewhere in the genome and which is bound to it.
    #   A microhomology is thus a fragment, and a fragment can be extended or not according to the quality of its donor

    for fragment in rad51.fragments.values():
        if fragment.extendable == 'yes' or fragment.extendable == 'nomore':
            continue
        if fragment.invaded == 'yes' or fragment.donor_type == 'potential':
            continue

        #   split fragment's attribute donor_location in multiple variables
        #   for instance : 'chr5_5to3_12123' -> 'chr5', '5to3', '12123', 'chr5_10000_20000'
        donor_chr_id, donor_chr_seq, donor_direction, donor_pos, donor_bin = \
            fragment.get_donor_information(genome=genome)

        #   Check first if the right side of the fragment is extendable
        mismatches_counter = 0
        fragment_pos_right = fragment.span[1]
        current_donor_pos_right = donor_pos + fragment.size
        nb_pos_counter = 0
        while True:
            fragment_pos_right += 1
            current_donor_pos_right += 1
            nb_pos_counter += 1
            #   Stop checking after reaching the wanted extendable size
            if nb_pos_counter > extendable_size:
                break
            #   Stop checking if we exceed the length of the filament (simply no more nts to check with)
            if fragment_pos_right >= filament.length:
                break
            #   Idem but for the donor, stop checking if we have exceeded the donor chromosome sequence length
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

        #   If the number of mismatches for the right side is below the threshold
        #   then check also the left side of the fragment
        fragment_pos_left = fragment.span[0]
        current_donor_pos_left = donor_pos
        nb_pos_counter = 0
        while True:
            fragment_pos_left -= 1
            current_donor_pos_left -= 1
            nb_pos_counter += 1
            if nb_pos_counter > extendable_size:
                break
            #   Stop checking if we are below the first position (generally 0) of the filament
            if fragment_pos_left == -1:
                break
            #   Idem but for the donor chromosome sequence, stop checking if we are below the first position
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

        #   Finally if the fragment is extendable at both side, it will become 'extendable' (self attribute)
        new_rad51.fragments[fragment.uid].extendable = 'yes'
    return new_rad51


""""
#####################################################################
#######          INVASION / ZIPPING / DLOOP FORMATION         #######
#####################################################################
"""


def invasion(rad51: RAD51,
             rad54: RAD54,
             current_timestep: int) -> Tuple[RAD51, RAD54]:

    """
    :param rad51: RAD51 object, contains information of formed fragments, bound microhomologies and NFP occupancies
    :param rad54: RAD54 object, contains information about the motor rad54 and paralogous rdh54, and formed dloops
    :param current_timestep, int, contains the current timestep of the simulation
    :return: tuple of RAD51 and RAD54, each of RAD object containing information about newly formed dloop,
        and invaded fragments
    """

    #   Deepcopy of rad51 and rad54 to not affect the original ones
    new_rad51 = pickle.loads(pickle.dumps(rad51))
    new_rad54 = pickle.loads(pickle.dumps(rad54))
    #   get the pos of all rad54/rdh as a list instead of a dict
    rad_rdh_positions = np.asarray(list(rad54.positions.keys()))
    #   get the nature of all protein ('rad54' or 'rdh54') as a list instead of a dict
    rad_rdh_id = np.asarray(list(rad54.positions.values()))
    #   First check if we have something to bound, otherwise it isn't worth to trying to form any dloop ...
    if len(np.where((rad51.donor_type == 'potential') | (rad51.donor_type == 'partial'))[0]) == 0:
        return new_rad51, new_rad54
    #   Fetch the rad54 that are already involved in an existing dloop
    zipped = [uid for uid in list(rad54.dloops.keys())]
    for ii_item, (pos, prot) in enumerate(zip(rad_rdh_positions, rad_rdh_id)):
        #   go next if the current rad54 already belongs to a formed dloop
        if pos in zipped:
            continue
        #   We cannot zip further (in the 3' to 5' sense) than the first position.
        if pos == 0:
            continue
        #   We cannot invade if the current rad54 does not belong to fragment which has a potential or a partial
        #       part of homology sharing with a donor
        if rad51.donor_type[pos-1] in ['dispersed', 'null']:
            continue
        #   Create a Dloop object
        #   For remember, they are some rules to form a Dloop :
        #       1) only rad54 may move, and only in the 3' to 5' direction on the filament
        #       2) rad54 is stopped by a too high number of mismatches (decided in the tethering step),
        #       i.e., heterology that make the fragment too weak to invade the donor

        new_dloop = Dloop(uid=pos)
        current_fragment_uid = rad51.bound_uid[pos-1]
        current_fragment = rad51.fragments[current_fragment_uid]
        #   'potential' means that we succeed to extend a fragment/microhomology to its nearest 3' rad54
        #   and its nearest other rad54 or rdh54 on its 5'
        if rad51.donor_type[pos-1] == 'potential':
            #   span defined the windows of the zipped fragment, i.e, first and last positions of the dloop
            #   comp defined the nature of the current dloop,
            #   for example 0-rad54, rad54-rad54, rdh54-rad54 for potential fragments
            if ii_item == len(rad_rdh_positions)-1:
                new_dloop.span = [0, current_fragment.span[1]]
                new_dloop.comp = '0' + prot
            else:
                new_dloop.span = [current_fragment.span[0], current_fragment.span[1]]
                new_dloop.comp = rad_rdh_id[ii_item + 1] + prot
            new_dloop.type = 'potential'
            new_dloop.size = new_dloop.span[1] - new_dloop.span[0] + 1
            new_dloop.fragment_uid = current_fragment_uid
            new_dloop.creation_time = current_timestep

            new_dloop.donor_locations = [current_fragment.donor_locations[0], current_fragment.donor_locations[-1]]
            new_dloop.donor_bin = current_fragment.donor_bin

        #   'partial' means that we succeed to extend a fragment/microhomology to its nearest 3' rad54
        #   but not toward its nearest rad/rdh54 on 5'. Instead, we extended it until a mismatch position,
        #   so the dloop cannot be fill full
        elif rad51.donor_type[pos-1] == 'partial':
            new_dloop.span = [current_fragment.span[0], current_fragment.span[1]]
            new_dloop.type = 'partial'
            new_dloop.size = new_dloop.span[1] - new_dloop.span[0] + 1
            new_dloop.fragment_uid = current_fragment_uid
            new_dloop.creation_time = current_timestep
            new_dloop.comp = 'mm' + prot
            new_rad51.fragments[current_fragment_uid].extendable = 'nomore'
            new_dloop.donor_locations = [current_fragment.donor_locations[0], current_fragment.donor_locations[-1]]
            new_dloop.donor_bin = current_fragment.donor_bin

        #   Just keep up to date the rad51 and rad54 occupancies
        new_rad51.fragments[current_fragment_uid].invaded = 'yes'
        new_rad51.invasion_status[current_fragment.positions] = 'yes'
        new_rad54.dloops[pos] = new_dloop

    return new_rad51, new_rad54


""""
#####################################################################
#######           PROBABILITY OF STARTING EXTENSION           #######
#####################################################################
"""


def trigger_extension(ke1: int | float,
                      ke2: int | float,
                      rad54: RAD54) -> dict:
    """
    :param ke1: int or float, probability to stop the homology search if we have a terminal dloop
    :param ke2: int or float, probability to stop the homology search if we have an internal dloop
    :param rad54: RAD54 object, contains information about the motor rad54 and paralogous rdh54, and formed dloops
    :return: dict with the position of starting recombination as key and if it is internal or terminal as value
    """
    cut_site = {}
    #   Fetch the rad54 that involved in an existing dloop
    zipped = [uid for uid in list(rad54.dloops.keys())]
    #   If not dloop are formed, return an empty dict, so no homology search trigger
    if len(zipped) == 0:
        return cut_site

    #   Idem if the user put null values for ke1 and ke2
    if ke1 == ke2 == 0:
        return cut_site

    #   If last rad54 (at the terminal position of filament) is making a dloop
    #   then try ke1
    last_rad54 = list(rad54.positions.keys())[0]
    if last_rad54 in zipped and ke1 > 0:
        yke1 = np.random.uniform(0, 1)
        if yke1 < ke1:
            cut_site[last_rad54] = 'terminal'
    #   Elif the terminal rad54 does not form dloop, but another internal rad54 does
    #   then try ke2
    elif ke2 > 0:
        current_dloop = np.random.choice(zipped)
        yke2 = np.random.uniform(0, 1)
        if yke2 < ke2:
            cut_site[current_dloop] = 'internal'

    return cut_site
