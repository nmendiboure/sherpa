import numpy as np
import random
import bisect
import itertools
from typing import List

from classes.filament import Filament
from classes.fragment import Fragment
from classes.donor import Donor
from classes.dloop import Dloop

"""
#########################################################################################################
#######                                 CORE FUNCTIONS                                            #######
#########################################################################################################
"""

""""
#####################################################################
#######                TOOLS - UTILS FUNCTIONS                #######
#####################################################################
"""


def weighted_choice(choices, weights):
    """
    Selects a single element from `choices` based on the corresponding `weights`.

    Parameters
    ----------
    choices : list
        List of elements to choose from.
    weights : list
        Contains weights for each element in `choices`. Elements with higher weights
        are more likely to be selected.

    Returns
    -------
    element
        A randomly selected element from `choices`.

    """
    # cum_weights = list(itertools.accumulate(weights))
    cum_weights = np.cumsum(weights)
    x = random.random() * cum_weights[-1]
    return choices[bisect.bisect(cum_weights, x)]


def generate_choices(kon, length):
    """
    Generates a sequence of boolean values based on a given probability.

    Parameters
    ----------
    kon : float
        Probability of generating `True`.
    length : int
        Number of boolean values to generate.

    Yields
    ------
    bool
        `True` with probability `kon`, `False` otherwise.
    """
    for _ in range(length):
        yield random.random() < kon


def filter_lists(choices, *lists):
    """
    Filters multiple lists based on a sequence of boolean values.

    Parameters
    ----------
    choices : iterable
        An iterable of boolean values.
    *lists : list
        One or more lists to filter.

    Returns
    -------
    list of lists
        A list containing the filtered lists. Each filtered list only includes
        the elements corresponding to `True` in `choices`.
    """
    return [[x for success, x in zip(choices, list_) if success] for list_ in lists]


""""
#####################################################################
#######          GENOME WIDE SEARCH FOR HOMOLOGY              #######
#####################################################################
"""


def genome_wide_sei(
        filament: Filament,
        donors: List[Donor],
        kon: float,
        bins_matrix: np.ndarray,
):
    """
    Search and find microhomologies (MH) for a given filament based on
    association probability (kon) and genomic bin contact information.

    Parameters
    ----------
    filament : Filament Object
        A filament object containing current filament identity, length,
        sequence, and microhomologies.
    donors : List
        A list of donor object(s) containing positions, name, bin information.
    kon : int | float
        Association probability for a microhomology when the filament
        is sharing homology.
    bins_matrix : np.ndarray
        Matrix of contacts weighted for each possible microhomology in the filament.

    Returns
    -------
    None
        The OccupancyRAD51 given as input is directly modified with new association and occupancies on the filament.
    """
    #   Find on the filament the sites that have not been bound to a DNA molecule
    #   Don't let those already occupied be chosen
    open_sites: dict = filament.find_open_sites()

    #   If all the sites are occupied
    if not open_sites:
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

    #   minimum distance between two microhomologies
    gaps = 3

    while open_sites:
        if len(open_sites) == 1:
            # If there is only one available site,the last remaining site appends the vector matches
            current_match = next(iter(open_sites))
        else:
            #   We draw a site at random among those available
            #   which will be matched with an MH according to :
            #       1) the probability for the filament to contact a specific bin
            #       2) the number of occurrence a microhomology occurs in that specific bin

            current_match = weighted_choice(list(open_sites.keys()), list(open_sites.values()))

        #   Now for the current match we want to check every bin in which this microhomology may be present
        current_microhomology = filament.microhomologies[current_match]
        current_match_contact_freq = bins_matrix[current_match, :]
        encountered_bins_idx = list(current_microhomology.encountered_bins.keys())
        candidate_bins = list(current_microhomology.encountered_bins.values())

        #   To draw a bin at random, we weight the random choice by the number of occurrences of the
        #       microhomology in each bin + the contact frequency of filament in each bin
        current_bin = weighted_choice(candidate_bins, current_match_contact_freq[encountered_bins_idx])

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
        sites_to_remove = set(range(current_match - (7 + gaps), current_match + (8 + gaps)))
        for site in sites_to_remove:
            open_sites.pop(site, None)

        if not open_sites:
            break

    #   Choose if/which binds; successes : list of sample position among the matches where the probability of
    #   association is good enough to have a bound.
    successes = list(generate_choices(kon, len(matches)))
    matches, bins, donor_chr, donor_strand, donor_pos = \
        filter_lists(successes, matches, bins, donor_chr, donor_strand, donor_pos)

    if len(matches) == 0:
        return

    #   Keep up to date the filament constitution and the filament occupancies
    for ii_match, match in enumerate(matches):
        match_cover = list(range(match, match + 8))
        match_uid = filament.microhomologies[match].uid
        match_seq = filament.microhomologies[match].sequence

        new_fragment = Fragment(sequence=match_seq, uid=match_uid)
        new_fragment.positions = match_cover
        new_fragment.creation_time = filament.global_vars.timepoint
        new_fragment.span = [match_cover[0], match_cover[-1]]
        new_fragment.donor_positions = [donor_pos[ii_match] + i for i in range(8)]
        new_fragment.donor_chr = donor_chr[ii_match]
        new_fragment.donor_strand = donor_strand[ii_match]
        new_fragment.donor_bin = bins[ii_match]
        filament.fragments[match_uid] = new_fragment

        #   Count the associations made on the donor(s)
        for donor in donors:
            if (new_fragment.donor_chr == donor.chr
                    and new_fragment.donor_strand == donor.strand
                    and new_fragment.donor_bin in donor.bins
                    and new_fragment.donor_positions[0] in donor.positions):
                filament.records.homologous_matches_count += 1
                break

        #   Count the overall associations made
        filament.records.matches_count += 1


""""
#####################################################################
#######          INVASION / ZIPPING / DLOOP FORMATION         #######
#####################################################################
"""


def dloop_formation(filament: Filament, donors: List[Donor]):

    """
    Engage dloop formation based on the properties of Filament object.

    Parameters
    ----------
    filament : Filament Object
        A filament object containing current filament identity, length,
        sequence, and microhomologies.
    donors : List
        A list of donor object(s) containing positions, name, bin information.
    Returns
    -------
    None
        original filament is directly modified
    """

    zippable = []
    for fragment in filament.fragments.values():
        if fragment.invaded == 'yes':
            continue
        if fragment.donor_type in ['potential', 'partial']:
            rad54_mask = fragment.positions[-filament.rad54_footprint:]
            rad54_inner_mismatches = [m for m in fragment.mismatches_positions if m in rad54_mask]
            if len(rad54_inner_mismatches) == 1 and filament.rad54_tolerance <= 1:
                continue
            elif any(np.diff(rad54_inner_mismatches) <= filament.rad54_tolerance):
                continue
            else:
                zippable.append(fragment)

    if len(zippable) == 0:
        return

    for fragment in zippable:
        current_rad54 = fragment.span[1]
        new_dloop = Dloop(uid=current_rad54)

        new_dloop.comp = fragment.ends_type
        new_dloop.span = fragment.span
        new_dloop.type = fragment.donor_type
        new_dloop.size = new_dloop.span[1] - new_dloop.span[0] + 1
        new_dloop.fragment_uid = fragment.uid
        new_dloop.creation_time = filament.global_vars.timepoint
        new_dloop.donor_positions = fragment.donor_positions
        new_dloop.donor_bin = fragment.donor_bin

        #   Just keep up to date the filament occupancies
        filament.fragments[fragment.uid].invaded = 'yes'
        filament.dloops[current_rad54] = new_dloop

        #   Count the number of overall formed dloop
        filament.records.dloops_count += 1

        #   Count the number of formed dloop on the expected donor
        #   and record the first time a dloop is made with it
        for donor in donors:
            if (fragment.donor_chr == donor.chr
                    and fragment.donor_strand == donor.strand
                    and fragment.donor_bin in donor.bins
                    and fragment.donor_positions[0] in donor.positions):

                filament.records.homologous_dloops_count += 1
                filament.records.homologous_dloops_size += new_dloop.size

                if np.isnan(filament.records.first_homologous_dloop_time):
                    filament.records.first_homologous_dloop_time = filament.global_vars.timepoint
                break

        # Here, the else after the for loop is executed only if the for loop ended normally
        # without encountering a break. This is a unique and useful feature of Python that is not often used.
        else:
            filament.records.heterologous_dloops_size += new_dloop.size

        #   and record the first time a dloop is made
        if np.isnan(filament.records.first_dloop_time):
            filament.records.first_dloop_time = filament.global_vars.timepoint


""""
#####################################################################
#######           PROBABILITY OF STARTING EXTENSION           #######
#####################################################################
"""


def trigger_extension(ke1: float, ke2: float, filament: Filament) -> bool:
    """
    Determine the probability of starting an extension based on the given
    probabilities (ke1, ke2) and the properties of Filament object.

    Parameters
    ----------
    ke1 : float
        Probability to stop the homology search if we have a terminal dloop.
    ke2 : float
        Probability to stop the homology search if we have an internal dloop.
    filament : Filament Object
        A filament object containing current filament identity, length,
        sequence, and microhomologies.

    Returns
    -------
    bool:
        True / False according to the simulation is triggered or not
        and the recombination process has been engaged
    """

    #   Fetch the rad54 that involved in an existing dloop
    zipped = [uid for uid in list(filament.dloops.keys())]
    #   If not dloop are formed, return an empty dict, so no homology search trigger
    if len(zipped) == 0:
        return False

    #   Idem if the user put null values for ke1 and ke2
    if ke1 == ke2 == 0:
        return False

    #   If last rad54 (at the terminal position of filament) is making a dloop
    #   then try ke1
    last_rad54 = filament.rad54_positions[-1, -1]
    if last_rad54 in zipped and ke1 > 0:
        last_dloop = filament.dloops[last_rad54]
        yke1 = np.random.uniform(0, 1)
        if yke1 < ke1:
            filament.records.recombination_start_time = filament.global_vars.timepoint
            filament.records.recombination_filament_location = last_dloop.span[1]
            filament.records.recombination_donor_location = last_dloop.donor_bin
            filament.records.recombination_type = "terminal"
            return True

    #   if the terminal rad54 does not form dloop, but another internal rad54 does
    #   then try ke2
    if ke2 > 0:
        chosen_rad54 = np.random.choice(zipped)
        chosen_dloop = filament.dloops[chosen_rad54]
        yke2 = np.random.uniform(0, 1)
        if yke2 < ke2:
            filament.records.recombination_start_time = filament.global_vars.timepoint
            filament.records.recombination_filament_location = chosen_dloop.span[1]
            filament.records.recombination_donor_location = chosen_dloop.donor_bin
            filament.records.recombination_type = "internal"
            return True

    return False
