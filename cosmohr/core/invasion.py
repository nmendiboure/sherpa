import numpy as np
import random as rnd
from typing import Optional, Tuple

from classes.rad51 import OccupancyRAD51
from classes.rad54 import OccupancyRAD54
from classes.filament import Filament
from classes.fragment import Fragment
from classes.dloop import Dloop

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


def genome_wide_sei(
        rad51: OccupancyRAD51,
        rad54: OccupancyRAD54,
        initial_binding_tries: int,
        current_timestep: int,
        filament: Filament,
        kon: int | float,
        bins_matrix: Optional[np.ndarray],
        idx_to_bins: Optional[dict]
) -> OccupancyRAD51:

    """
    :param rad51: RAD51 object, contains information of formed fragments, bound microhomologies and NFP occupancies
    :param rad54: RAD54 object, contains information about the motor rad54 and paralogous rdh54, and formed dloops
    :param initial_binding_tries: int, maximum number of combination of binding sites
    :param current_timestep: int, timestep to save the creation time for the fragments
    :param filament: Filament object, contains current filament identity, length, sequence, and microhomologies
    :param kon: int or float, probability of association for a microhomology when the filament is sharing homology
    :param bins_matrix: np.ndarray, matrix of contacts weighted for each possible microhomology in the filament
    :param idx_to_bins: dict, keys are index and values correspond to genome bins
    :return: RAD51 object, a modified copy of the given one in argument,
        with new association and occupancies on the filament
    """
    #   Deepcopy of rad51 object to not affect the original
    new_rad51 = rad51.deepcopy()

    #   Find on the filament the sites that have not been bound to a DNA molecule
    #   Don't let those already occupied be chosen
    open_sites = rad51.find_occupancies(
        filament=filament,
        rad54_occupancies=rad54.occupancies)

    #   If all the sites are occupied
    if len(open_sites) == 0:
        return new_rad51

    #   Declare empty np.ndarray :
    #       matches : contains all the sites on the filament that will be bound to a microhomology
    #       bins : contains the donor bin (e.g 'chr2_50000_60000') for each match
    #       donor_locations : contains the exact donor location, ie : chromosome number + strand + positions
    #           for instance 'chr2_3to5_56984'

    # matches = np.array([], dtype=int)
    # bins = np.array([], dtype='<U22')
    # donor_locations = np.array([], dtype='<U16')

    matches = []
    bins = []
    donor_locations = []

    #   minimum distance between two MHs
    min_mh_gaps = 3

    for binding_try in range(initial_binding_tries):
        if len(open_sites) == 1:
            # If there is only one available site,the last remaining site appends the vector matches
            current_match = open_sites[0]

        else:
            #   We draw a site at random among those available
            #   which will be matched with an MH according to :
            #       1) the probability for the filament to contact a specific bin
            #       2) the number of occurrence a microhomology occurs in that specific bin

            current_match = rnd.choices(
                open_sites,
                weights=filament.micro_probabilities[open_sites])[0]

        current_microhomology = filament.microhomologies[current_match]
        current_match_contact_freq = bins_matrix[current_match, :]
        encountered_bins_idx = np.where(current_match_contact_freq > 0)[0]
        candidate_bins = [idx_to_bins[x] for x in encountered_bins_idx]

        current_bin = rnd.choices(
            candidate_bins,
            weights=current_match_contact_freq[encountered_bins_idx])[0]
        current_match_exact_location = current_microhomology.choose_location_within_bin(current_bin)

        matches.append(current_match)
        bins.append(current_bin)
        donor_locations.append(current_match_exact_location)

        open_sites = np.setdiff1d(
            open_sites, np.arange(current_match - (7 + min_mh_gaps),
                                  current_match + (8 + min_mh_gaps))
        )

        if len(open_sites) == 0:
            break

    #     matches = np.append(matches, current_match)
    #     current_microhomology = filament.microhomologies[current_match]
    #     current_match_contact_freq = bins_matrix[current_match, :]
    #
    #     #   Now for the current match we want to check every bin in which this microhomology may be present
    #     encountered_bins_idx = np.where(current_match_contact_freq > 0)[0]
    #     candidate_bins = [idx_to_bins[x] for x in encountered_bins_idx]
    #     #   To draw a bin at random, we weight the random choice by the number of occurrences of the
    #     #       microhomology in each bin + the contact frequency of filament in each bin
    #
    #     current_bin = rnd.choices(
    #         candidate_bins,
    #         weights=current_match_contact_freq[encountered_bins_idx])[0]
    #     current_match_exact_location = current_microhomology.choose_location_within_bin(current_bin)
    #
    #     #   Thus we have for the current match, a bin location and an exact donor position
    #     bins = np.append(bins, current_bin)
    #     donor_locations = np.append(donor_locations, current_match_exact_location)
    #
    #     #   Where there is a match with an MH, we consider that the site concerned is no longer available,
    #     #   we remove it from the index open.sites;
    #     #   To be sure that the next matches will not overlap with the previous ones,
    #     #   we have to remove from the index the 7 positions upstream and downstream of the match.
    #
    #     open_sites = np.setdiff1d(
    #         open_sites, np.arange(current_match - (7 + min_mh_gaps),
    #                               current_match + (8 + min_mh_gaps))
    #     )
    #
    #     if len(open_sites) == 0:
    #         break
    #
    # #   Choose if/which binds; successes : list of sample position among the matches where the probability of
    # #   association is good enough to have a bound.
    # successes = rnd.choices(
    #     [True, False],
    #     weights=[kon, 1 - kon], k=len(matches))
    #
    # #   Only keep what is successful
    # matches = matches[successes]
    # bins = bins[successes]
    # donor_locations = donor_locations[successes]
    #
    # if len(matches) == 0:
    #     # if no one match has a good enough probability Kon to be binding site ;
    #     return new_rad51

    successes = rnd.choices(
        [True, False],
        weights=[kon, 1 - kon], k=len(matches))

    matches = [match for success, match in zip(successes, matches) if success]
    bins = [bin_ for success, bin_ in zip(successes, bins) if success]
    donor_locations = [loc for success, loc in zip(successes, donor_locations) if success]

    if len(matches) == 0:
        return new_rad51

    #   Keep up to date the filament constitution and the rad51 occupancies
    for ii_match, match in enumerate(matches):
        match_cover = np.arange(match, match + 8)
        chr_id, direction, pos = donor_locations[ii_match].split('_')
        match_donor_positions = [chr_id + '_' + direction + '_' + str(int(pos) + i) for i in range(8)]
        match_uid = filament.microhomologies[match].uid

        new_fragment = Fragment(sequence=filament.micro_sequences[match], uid=match_uid)
        new_fragment.positions = match_cover
        new_fragment.creation_time = current_timestep
        new_fragment.span = np.array([match_cover[0], match_cover[-1]])
        new_fragment.donor_locations = match_donor_positions
        new_fragment.donor_bin = bins[ii_match]
        new_rad51.fragments[match_uid] = new_fragment

    return new_rad51


""""
#####################################################################
#######          INVASION / ZIPPING / DLOOP FORMATION         #######
#####################################################################
"""


def dloop_formation(
        rad51: OccupancyRAD51,
        rad54: OccupancyRAD54,
        current_timestep: int
) -> Tuple[OccupancyRAD51, OccupancyRAD54]:

    """
    :param rad51: RAD51 object, contains information of formed fragments, bound microhomologies and NFP occupancies
    :param rad54: RAD54 object, contains information about the motor rad54 and paralogous rdh54, and formed dloops
    :param current_timestep, int, contains the current timestep of the simulation
    :return: tuple of RAD51 and RAD54, each of RAD object containing information about newly formed dloop,
        and invaded fragments
    """

    #   Deepcopy of rad51 and rad54 to not affect the original ones
    new_rad51 = rad51.deepcopy()
    new_rad54 = rad54.deepcopy()

    zippable = []
    for fragment in rad51.fragments.values():
        if fragment.invaded == 'yes':
            continue
        if fragment.donor_type in ['potential', 'partial']:
            rad54_mask = fragment.positions[-rad54.size:]
            rad54_mismatches = [m for m in fragment.mismatches_positions if m in rad54_mask]
            if any(np.diff(rad54_mismatches) < rad54.footprint):
                continue
            else:
                zippable.append(fragment)

    if len(zippable) == 0:
        return new_rad51, new_rad54

    for fragment in zippable:
        current_rad54 = fragment.span[1]+1
        new_dloop = Dloop(uid=current_rad54)

        new_dloop.comp = fragment.ends_type
        new_dloop.span[0] = fragment.span[0]
        new_dloop.span[1] = fragment.span[1]
        new_dloop.type = fragment.donor_type
        new_dloop.size = new_dloop.span[1] - new_dloop.span[0] + 1
        new_dloop.fragment_uid = fragment.uid
        new_dloop.creation_time = current_timestep
        new_dloop.donor_positions = fragment.donor_locations
        new_dloop.donor_bin = fragment.donor_bin

        #   Just keep up to date the rad51 and rad54 occupancies
        new_rad51.fragments[fragment.uid].invaded = 'yes'
        new_rad54.dloops[current_rad54] = new_dloop

    return new_rad51, new_rad54


""""
#####################################################################
#######           PROBABILITY OF STARTING EXTENSION           #######
#####################################################################
"""


def trigger_extension(
        ke1: int | float,
        ke2: int | float,
        rad54: OccupancyRAD54
) -> dict:
    """
    :param ke1: int or float, probability to stop the homology search if we have a terminal dloop
    :param ke2: int or float, probability to stop the homology search if we have an internal dloop
    :param rad54: RAD54 object, contains information about the motor rad54 and paralogous rdh54, and formed dloops
    :return: dict with the position of starting recombination as key and if it is internal or terminal as value
    """

    dle = {}

    #   Fetch the rad54 that involved in an existing dloop
    zipped = [uid for uid in list(rad54.dloops.keys())]
    #   If not dloop are formed, return an empty dict, so no homology search trigger
    if len(zipped) == 0:
        return dle

    #   Idem if the user put null values for ke1 and ke2
    if ke1 == ke2 == 0:
        return dle

    #   If last rad54 (at the terminal position of filament) is making a dloop
    #   then try ke1
    last_rad54 = list(rad54.uid.keys())[0]
    if last_rad54 in zipped and ke1 > 0:
        last_dloop = rad54.dloops[last_rad54]
        yke1 = np.random.uniform(0, 1)
        if yke1 < ke1:
            dle['type'] = 'terminal'
            dle['start'] = last_rad54
            dle['donor_bin'] = last_dloop.donor_bin
            dle['dloop_size'] = last_dloop.size

    #   Elif the terminal rad54 does not form dloop, but another internal rad54 does
    #   then try ke2
    elif ke2 > 0:
        chosen_rad54 = np.random.choice(zipped)
        chosen_dloop = rad54.dloops[chosen_rad54]
        yke2 = np.random.uniform(0, 1)
        if yke2 < ke2:
            dle['type'] = 'internal'
            dle['start'] = chosen_dloop.span[1]
            dle['donor_bin'] = chosen_dloop.donor_bin
            dle['dloop_size'] = chosen_dloop.size

    return dle
