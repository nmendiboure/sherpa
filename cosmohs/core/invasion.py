import numpy as np
import random as rnd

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
        kon: float,
        bins_matrix: np.ndarray,
        idx_to_bins: dict
):
    """
    Search and find microhomologies (MH) for a given filament based on
    association probability (kon) and genomic bin contact information.

    Parameters
    ----------
    rad51 : OccupancyRAD51
        RAD51 object containing information on formed fragments,
        bound microhomologies, and NFP occupancies.
    rad54 : OccupancyRAD54
        RAD54 object containing information about rad54 motor,
        paralogous rdh54, and formed dloops.
    initial_binding_tries : int
        Maximum number of binding site combinations.
    current_timestep : int
        Timestep to save the creation time for the fragments.
    filament : Filament
        A filament object containing current filament identity, length,
        sequence, and microhomologies.
    kon : int | float
        Association probability for a microhomology when the filament
        is sharing homology.
    bins_matrix : np.ndarray
        Matrix of contacts weighted for each possible microhomology in the filament.
    idx_to_bins : dict
        Dictionary where keys are index and values correspond to genome bins.

    Returns
    -------
    None
        The OccupancyRAD51 given as input is directly modified with new association and occupancies on the filament.
    """
    #   Find on the filament the sites that have not been bound to a DNA molecule
    #   Don't let those already occupied be chosen
    open_sites: set = rad51.find_occupancies(
        filament=filament,
        rad54_occupancies=rad54.occupancies)

    #   If all the sites are occupied
    if len(open_sites) == 0:
        return

    #   Declare empty lists :
    #       matches : contains all the sites on the filament that will be bound to a microhomology
    #       bins : contains the donor bin (e.g 'chr2_50000_60000') for each match
    #       donor_locations : contains the exact donor location, ie : chromosome number + strand + positions
    #           for instance 'chr2_3to5_56984'
    matches = []
    bins = []
    donor_chr = []
    donor_strand = []
    donor_pos = []

    #   minimum distance between two MHs
    min_mh_gaps = 3

    for binding_try in range(initial_binding_tries):
        if len(open_sites) == 1:
            # If there is only one available site,the last remaining site appends the vector matches
            current_match = list(open_sites)[0]

        else:
            #   We draw a site at random among those available
            #   which will be matched with an MH according to :
            #       1) the probability for the filament to contact a specific bin
            #       2) the number of occurrence a microhomology occurs in that specific bin

            weights = filament.micro_probabilities[list(open_sites)]
            current_match = rnd.choices(list(open_sites), weights=weights)[0]

        #   Now for the current match we want to check every bin in which this microhomology may be present

        current_microhomology = filament.microhomologies[current_match]
        current_match_contact_freq = bins_matrix[current_match, :]
        encountered_bins_idx = np.where(current_match_contact_freq > 0)[0]
        candidate_bins = [idx_to_bins[x] for x in encountered_bins_idx]

        #   To draw a bin at random, we weight the random choice by the number of occurrences of the
        #       microhomology in each bin + the contact frequency of filament in each bin

        current_bin = rnd.choices(
            candidate_bins,
            weights=current_match_contact_freq[encountered_bins_idx])[0]
        current_match_chr, current_match_strand, current_match_pos = \
            current_microhomology.choose_location_within_bin(current_bin)

        #   Thus we have for the current match, a bin location and an exact donor position
        matches.append(current_match)
        bins.append(current_bin)
        donor_chr.append(current_match_chr)
        donor_strand.append(current_match_strand)
        donor_pos.append(current_match_pos)

        #   Where there is a match with an MH, we consider that the site concerned is no longer available,
        #   we remove it from the index open.sites;
        #   To be sure that the next matches will not overlap with the previous ones,
        #   we have to remove from the index the 7 positions upstream and downstream of the match.

        no_more_free_sites = set(range(current_match - (7 + min_mh_gaps),
                                       current_match + (8 + min_mh_gaps)))
        open_sites -= no_more_free_sites

        if len(open_sites) == 0:
            break

    #   Choose if/which binds; successes : list of sample position among the matches where the probability of
    #   association is good enough to have a bound.

    successes = rnd.choices(
        [True, False],
        weights=[kon, 1 - kon], k=len(matches))
    #   Only keep what is successful
    matches = [match for success, match in zip(successes, matches) if success]
    bins = [bin_ for success, bin_ in zip(successes, bins) if success]
    donor_chr = [ch for success, ch in zip(successes, donor_chr) if success]
    donor_strand = [st for success, st in zip(successes, donor_strand) if success]
    donor_pos = [pos for success, pos in zip(successes, donor_pos) if success]

    if len(matches) == 0:
        return

    #   Keep up to date the filament constitution and the rad51 occupancies
    for ii_match, match in enumerate(matches):
        match_cover = list(range(match, match + 8))
        match_uid = filament.microhomologies[match].uid

        new_fragment = Fragment(sequence=filament.micro_sequences[match], uid=match_uid)
        new_fragment.positions = match_cover
        new_fragment.creation_time = current_timestep
        new_fragment.span = [match_cover[0], match_cover[-1]]
        new_fragment.donor_positions = [donor_pos[ii_match] + i for i in range(8)]
        new_fragment.donor_chr = donor_chr[ii_match]
        new_fragment.donor_strand = donor_strand[ii_match]
        new_fragment.donor_bin = bins[ii_match]
        rad51.fragments[match_uid] = new_fragment


""""
#####################################################################
#######          INVASION / ZIPPING / DLOOP FORMATION         #######
#####################################################################
"""


def dloop_formation(
        rad51: OccupancyRAD51,
        rad54: OccupancyRAD54,
        current_timestep: int
):

    """
    Determine dloop formation based on the properties of RAD51 fragments
    and RAD54 object.

    Parameters
    ----------
    rad51 : OccupancyRAD51
        RAD51 object containing information on formed fragments,
        bound microhomologies, and NFP occupancies.
    rad54 : OccupancyRAD54
        RAD54 object containing information about rad54 motor,
        paralogous rdh54, and formed dloops.
    current_timestep : int
        Current timestep of the simulation.

    Returns
    -------
    None
        original rad51 and rad54 are directly modified
    """

    zippable = []
    for fragment in rad51.fragments.values():
        if fragment.invaded == 'yes':
            continue
        if fragment.donor_type in ['potential', 'partial']:
            rad54_mask = fragment.positions[-rad54.footprint:]
            rad54_inner_mismatches = [m for m in fragment.mismatches_positions if m in rad54_mask]
            if len(rad54_inner_mismatches) == 1 and rad54.tolerance <= 1:
                continue
            elif any(np.diff(rad54_inner_mismatches) <= rad54.tolerance):
                continue
            else:
                zippable.append(fragment)

    if len(zippable) == 0:
        return

    for fragment in zippable:
        current_rad54 = fragment.span[1]+1
        new_dloop = Dloop(uid=current_rad54)

        new_dloop.comp = fragment.ends_type
        new_dloop.span = fragment.span
        new_dloop.type = fragment.donor_type
        new_dloop.size = new_dloop.span[1] - new_dloop.span[0] + 1
        new_dloop.fragment_uid = fragment.uid
        new_dloop.creation_time = current_timestep
        new_dloop.donor_positions = fragment.donor_locations
        new_dloop.donor_bin = fragment.donor_bin

        #   Just keep up to date the rad51 and rad54 occupancies
        rad51.fragments[fragment.uid].invaded = 'yes'
        rad54.dloops[current_rad54] = new_dloop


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
    Determine the probability of starting an extension based on the given
    probabilities (ke1, ke2) and the properties of RAD54 object.

    Parameters
    ----------
    ke1 : int | float
        Probability to stop the homology search if we have a terminal dloop.
    ke2 : int | float
        Probability to stop the homology search if we have an internal dloop.
    rad54 : OccupancyRAD54
        RAD54 object containing information about rad54 motor,
        paralogous rdh54, and formed dloops.

    Returns
    -------
    dict
        A dictionary with the position of starting recombination as key and
        if it is internal or terminal as value.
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
