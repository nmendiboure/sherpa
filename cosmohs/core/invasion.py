import numpy as np
import numba as nb
import random
import bisect
from typing import List

from classes.filament import Filament
from classes.fragment import Fragment, Dloop
from classes.genome import Genome
from classes.donor import Donor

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


def weighted_choice(choices: list, weights: list | np.ndarray, make_cumsum=True):
    """
    Selects a single element from `choices` based on the corresponding `weights`.

    Parameters
    ----------
    choices : list
        List of elements to choose from.
    weights : list
        Contains weights for each element in `choices`. Elements with higher weights
        are more likely to be selected.
    make_cumsum: bool
        if true, it means that the weights list is not a cum weighted list
        and then need to compute the cumsum

    Returns
    -------
    element
        A randomly selected element from `choices`.

    """

    if make_cumsum:
        cum_weights = np_cumsum_numba(weights)
    else:
        cum_weights = weights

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


@nb.njit
def np_cumsum_numba(arr):
    n = arr.shape[0]
    result = np.zeros(n, dtype=np.float64)
    result[0] = arr[0]
    for i in range(1, n):
        result[i] = result[i-1] + arr[i]
    return result


""""
#####################################################################
#######          GENOME WIDE SEARCH FOR HOMOLOGY              #######
#####################################################################
"""


def genome_wide_sei(
        genome: Genome,
        filament: Filament,
        donors: List[Donor],
        kon: float,
):
    """
    Search and find microhomologies (MH) for a given filament based on
    association probability (kon) and genomic bin contact information.

    Parameters
    ----------
    genome:
        reference genome with forward and reverse sequence for each chr
    filament : Filament Object
        A filament object containing current filament identity, length,
        sequence, and microhomologies.
    donors : List
        A list of donor object(s) containing positions, name, bin information.
    kon : int | float
        Association probability for a microhomology when the filament
        is sharing homology.

    Returns
    -------
    None
        The OccupancyRAD51 given as input is directly modified with new association and occupancies on the filament.
    """
    #   Find on the filament the sites that have not been bound to a DNA molecule
    #   Don't let those already occupied be chosen
    open_sites: set = filament.find_open_sites()

    #   nascent_fragments that will be formed at this time point
    filament.nascent_fragments = {}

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
    n = filament.microsize + filament.spacing - 1

    while open_sites:
        if len(open_sites) == 1:
            # If there is only one available site,the last remaining site appends the vector matches
            current_match = next(iter(open_sites))
        else:
            #   We draw a site at random among those available
            #   which will be matched with an MH according to :
            #       1) the probability for the filament to contact a specific bin
            #       2) the number of occurrence a microhomology occurs in that specific bin

            choices = list(open_sites)
            weights = filament.micro_probabilities[choices]
            current_match = weighted_choice(choices, weights)

        #   Now for the current match we want to check every bin in which this microhomology may be present
        current_microhomology = filament.microhomologies[current_match]
        current_bin = weighted_choice(
            list(filament.contacts_bins["bins_to_idx"].keys()),
            filament.contacts_bins["cum_weights"][current_match, :],
            make_cumsum=False
        )

        current_match_info = current_microhomology.choose_location_within_bin(genome=genome, current_bin=current_bin)
        current_match_chr, current_match_strand, current_match_pos = current_match_info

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
        sites_to_remove = range(current_match - n, current_match + n + 1)
        open_sites -= set(sites_to_remove)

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
        new_fragment.creation_time = filament.time
        new_fragment.span = [match_cover[0], match_cover[-1]]
        new_fragment.donor_positions = [donor_pos[ii_match] + i for i in range(8)]
        new_fragment.donor_chr = donor_chr[ii_match]
        new_fragment.donor_strand = donor_strand[ii_match]
        new_fragment.donor_bin = bins[ii_match]
        filament.fragments[match_uid] = new_fragment
        filament.nascent_fragments[match_uid] = new_fragment

        #   Count the associations made on the donor(s)
        for donor in donors:
            if (
                    new_fragment.donor_chr == donor.chr
                    and new_fragment.donor_strand == donor.strand
                    and new_fragment.donor_bin in donor.bins
                    and new_fragment.donor_positions[0] in donor.positions
            ):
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

    #  As we can not dynamically modify a dict while iterating over it,
    #  we create a list of the dloops to remove
    #  and list of mega_dloops to add
    mega_dloops = []
    dloops_to_remove = []

    zippable = list(filament.fragments_to_zip.values())
    for fragment in zippable:
        current_rad54 = fragment.span[1]
        new_dloop = Dloop(filament.time)
        #  We create a new dloop from the fragment
        #  Actually, we just copy the fragment attributes to the new_dloop object
        #  Note that we can also create a new_dloop from two dloops, to give a "merged" dloop or "mega_dloop"
        new_dloop.create_from_fragment(fragment)

        #   if the new_dloop as adjacent with an existing, we merge them into a "mega_dloop"
        #   and remove the old dloop from the filament.dloops dict
        for dloop in filament.dloops.values():
            if (
                    # if the new_dloop is adjacent with the current existing dloop
                    # if the new_dloop is located just before the current existing dloop (on the 5' end)
                    # if they share the same donor
                    dloop.span[0] == new_dloop.span[1] + 1
                    and dloop.donor_positions[0] == new_dloop.donor_positions[-1] + 1
                    and dloop.donor_chr == new_dloop.donor_chr
                    and dloop.donor_strand == new_dloop.donor_strand
            ):
                #   We create a new mega_dloop from the two dloops
                mega_dloop = Dloop(filament.time)
                mega_dloop.create_from_dloops(dloop1=new_dloop, dloop2=dloop)
                #   We add the new mega_dloop to the list of mega_dloops to add later
                mega_dloops.append(mega_dloop)
                #   We add the old dloop now contained in the mega_dloop to the list of dloops to remove
                dloops_to_remove.append(dloop)

            if (
                    # if the new_dloop is adjacent with the current existing dloop
                    # if the new_dloop is located just after the current existing dloop (on the 3' end)
                    # if they share the same donor
                    dloop.span[1] == new_dloop.span[0] - 1
                    and dloop.donor_positions[-1] == new_dloop.donor_positions[0] - 1
                    and dloop.donor_chr == new_dloop.donor_chr
                    and dloop.donor_strand == new_dloop.donor_strand
            ):
                # we do the same as above, but we switch the order of the dloops
                mega_dloop = Dloop(filament.time)
                mega_dloop.create_from_dloops(dloop1=dloop, dloop2=new_dloop)
                mega_dloops.append(mega_dloop)
                dloops_to_remove.append(dloop)

        # if the two mega_dloops are overlapping on the position of the new_dloop object
        # special case where the new_dloop is located just before an existing dloop (5' end)
        #  and thus form a 1st mega_dloop. But then, the new_dloop is also adjacent to another
        #  existing dloop (3' end) and thus form a 2nd mega_dloop. The 1st and 2nd mega_dloops
        #  are overlapping on the position of the new_dloop
        # in other words, the new_dloop is adjacent to two existing dloops, we have to merge them
        if len(mega_dloops) > 1:
            # same as for the dloops, we create a list of mega_dloops to remove if there are any
            mega_dloops_to_remove = []
            for i in range(len(mega_dloops)):
                if mega_dloops[i] not in mega_dloops_to_remove:
                    for j in range(i + 1, len(mega_dloops)):
                        if mega_dloops[j] not in mega_dloops_to_remove:
                            if new_dloop in mega_dloops[i].inception and new_dloop in mega_dloops[j].inception:
                                merged_mega_dloop = Dloop(filament.time)
                                if mega_dloops[i].span[0] <= mega_dloops[j].span[0] <= mega_dloops[i].span[1]:
                                    merged_mega_dloop.create_from_dloops(dloop1=mega_dloops[i], dloop2=mega_dloops[j])
                                elif mega_dloops[j].span[0] <= mega_dloops[i].span[0] <= mega_dloops[j].span[1]:
                                    merged_mega_dloop.create_from_dloops(dloop1=mega_dloops[j], dloop2=mega_dloops[i])

                                #   its like a mega_dloop of mega_dloops
                                mega_dloops_to_remove.append(mega_dloops[i])
                                mega_dloops_to_remove.append(mega_dloops[j])
                                mega_dloops.append(merged_mega_dloop)
            for dloop in mega_dloops_to_remove:
                mega_dloops.remove(dloop)

        if len(dloops_to_remove) > 0:
            for dloop in dloops_to_remove:
                filament.dloops.pop(dloop.span[1])
            filament.dloops.update({dloop.span[1]: dloop for dloop in mega_dloops})
            for donor in donors:
                if (
                        fragment.donor_chr == donor.chr
                        and fragment.donor_strand == donor.strand
                        and fragment.donor_bin in donor.bins
                        and fragment.donor_positions[0] in donor.positions
                ):
                    filament.records.homologous_dloops_cum_size += new_dloop.size
        else:

            filament.dloops[current_rad54] = new_dloop
            #   Count the number of overall formed dloop
            filament.records.dloops_count += 1

            #   Count the number of formed dloop on the expected donor
            #   and record the first time a dloop is made with it
            for donor in donors:
                if (
                        fragment.donor_chr == donor.chr
                        and fragment.donor_strand == donor.strand
                        and fragment.donor_bin in donor.bins
                        and fragment.donor_positions[0] in donor.positions
                ):

                    filament.records.homologous_dloops_count += 1
                    filament.records.homologous_dloops_cum_size += new_dloop.size

                if np.isnan(filament.records.first_homologous_dloop_time):
                    filament.records.first_homologous_dloop_time = filament.time
                break

            # Here, the else after the for loop is executed only if the for loop ended normally
            # without encountering a break. This is a unique and useful feature of Python that is not often used.
            else:
                filament.records.heterologous_dloops_cum_size += new_dloop.size

        #   and record the first time a dloop is made
        if np.isnan(filament.records.first_dloop_time):
            filament.records.first_dloop_time = filament.time

        filament.fragments.pop(fragment.uid)
        filament.fragments_to_zip.pop(fragment.uid)


""""
#####################################################################
#######           PROBABILITY OF STARTING EXTENSION           #######
#####################################################################
"""


def trigger_extension(ke1: float, ke2: float, filament: Filament, donors: List[Donor]) -> bool:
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
    donors : List
        A list of donor object(s) containing positions, name, bin information.

    Returns
    -------
    bool:
        True / False according to the simulation is triggered or not
        and the recombination process has been engaged
    """

    dloops_keys = filament.dloops.keys()
    # Short-circuiting
    if not dloops_keys or (ke1 == ke2 == 0):
        return False

    #   If last rad54 (at the terminal position of filament) is making a dloop
    #   then try ke1
    last_rad54 = filament.rad54_positions[-1, -1]
    if last_rad54 in dloops_keys and ke1 > 0:
        last_dloop = filament.dloops[last_rad54]
        yke1 = np.random.uniform(0, 1)
        if yke1 < ke1:
            filament.records.recombination_start_time = filament.time
            filament.records.recombination_filament_location = last_dloop.span[1]
            filament.records.recombination_donor_type = "homologous" if any(
                last_dloop.donor_bin in don.bins for don in donors) else "heterologous"

            filament.records.recombination_type = "terminal"
            return True

    #   if the terminal rad54 does not form dloop, but another internal rad54 does
    #   then try ke2
    if ke2 > 0:
        chosen_rad54 = np.random.choice(list(dloops_keys))
        chosen_dloop = filament.dloops[chosen_rad54]
        yke2 = np.random.uniform(0, 1)
        if yke2 < ke2:
            filament.records.recombination_start_time = filament.time
            filament.records.recombination_filament_location = chosen_dloop.span[1]
            filament.records.recombination_donor_type = "homologous" if any(
                chosen_dloop.donor_bin in don.bins for don in donors) else "heterologous"

            filament.records.recombination_type = "internal"
            return True

    return False
