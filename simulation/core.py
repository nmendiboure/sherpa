import numpy as np
import pandas as pd
import copy
from typing import Optional

from .proteins import RAD51
from .experiment import Occupancies
from .genome import Fragment
from .utils import varange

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


def find_occupancies(rad51_state: RAD51,
                     current_fragment: Fragment,
                     additional_removals: Optional[np.array] = None,
                     lower_window: Optional[int] = -1,
                     upper_window: Optional[int] = 10 ** 6) -> np.array:

    """
    Find free sites on nucleo-protein filament that are not yet bound to a micro-homology

    :param rad51_state: RAD51 Object that occupancies' information
    (positions of micro-homology, identities, bins etc ...)
    :param current_fragment: Fragment object with current fragment uid, length, sequences, self-micros etc ...
    :param additional_removals: list of additional sites to set as occupied on the NPF
    :param lower_window: For tethering step, lower boundary to bound micro-homologies on the NPF
    :param upper_window: For tethering step, upper boundary to bound micro-homologies on the NPF
    :return: list of position of sites that are free on the NPF
    """

    indices = np.arange(current_fragment.length - 7)

    if rad51_state.state == "unbound":
        return indices

    pos_rm = varange(rad51_state.lys2_microhomology, 7)

    lw_rm, up_rm, add_rm = (np.array([], dtype=int) for _ in range(3))

    if additional_removals is not None:
        add_rm = varange(additional_removals, 7)

    if lower_window < 0:
        lower_window = 0
    lw_rm = np.arange(lower_window)

    if upper_window > current_fragment.length:
        upper_window = current_fragment.length
    up_rm = np.arange(upper_window, current_fragment.length)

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
                       current_fragment: Fragment) -> np.ndarray:

    """
    Choose the binding site of a 8nts micro-homology when this one occurs multiple times on the NPF itself
    :param donor_index: list of site's positions that will be bound
    :param current_fragment: Fragment object with current fragment uid, length, sequences, self-micros etc ...
    :return: A modified donor_index that takes into account the positions of self-micro-homologies
    """

    new_donor_index = copy.deepcopy(donor_index)
    for idx, position in enumerate(donor_index):
        if position in current_fragment.self_micros.keys():
            candidates = current_fragment.self_micros[position]
            chosen_one = int(np.random.choice(candidates, replace=False, size=1))
            new_donor_index[idx] = chosen_one

    return new_donor_index


""""
#####################################################################
#######          GENOME WIDE SEARCH FOR HOMOLOGY              #######
#####################################################################
"""


def genome_wide_sei(initial_binding_tries: np.int64,
                    rad51_state: RAD51,
                    current_fragment: Fragment,
                    mode: str,
                    kon: int | float,
                    bins_matrix: Optional[np.ndarray],
                    idx_to_bins: Optional[dict]) -> RAD51:

    """
    Search micro-homologies to bind across the whole genome

    :param initial_binding_tries: number of maximum bindings tries that can be made
    :param rad51_state: RAD51 Object that occupancies' information
    (positions of micro-homology, identities, bins etc ...)
    :param current_fragment: Fragment object with current fragment uid, length, sequences, self-micros etc ...
    :param mode: precise if the simulation uses the experimental contact bins or not
    :param kon: probability for each binding try
    :param bins_matrix: if mode is set as 'bins', matrix of probability/frequence of contact for each 8nts sequences,
    in each chromosome bins
    :param idx_to_bins: dict that associates a number to a bin
    :return: RAD51 Object with new matches / bound
    """

    # don't let those already occupied be chosen
    open_sites = find_occupancies(rad51_state=rad51_state,
                                  current_fragment=current_fragment)  # indexes of unoccupied sites

    if len(open_sites) == 0:  # if all the sites are occupied
        return RAD51(bound=rad51_state.state,
                     strand=rad51_state.strand,
                     donor_invasion=np.array([], dtype='<U12'),
                     lys2_microhomology=np.array([], dtype=int),
                     genome_bins=np.array([], dtype='<U22'))

    matches = np.array([], dtype=int)
    bins = np.array([], dtype='<U22')

    for binding_try in range(initial_binding_tries):
        if len(open_sites) == 1:
            # if there is only one available site,the last remaining site appends the vector matches
            matches = np.append(matches, open_sites)

        else:
            # We draw a site among those available which will be matched with an MH according to the respective
            # probabilities of the MHs :

            probs1 = current_fragment.mh_probs[open_sites] / np.sum(current_fragment.mh_probs[open_sites])
            candidate = np.random.choice(open_sites, size=1, replace=False, p=probs1)
            matches = np.append(matches, candidate)

        if mode == 'bins':
            current_match_contact_freq = bins_matrix[matches[binding_try], :]
            encounters_idx = np.where(current_match_contact_freq > 0)[0]
            candidate_bins = [idx_to_bins[x] for x in encounters_idx]

            probs2 = current_match_contact_freq[encounters_idx] / np.sum(current_match_contact_freq[encounters_idx])
            bins = np.append(bins, np.random.choice(candidate_bins, replace=False, p=probs2))

        # Where there is a match with an MH, we consider that the site concerned is no longer available, we remove it
        # from the index open.sites; To be sure that the next matches will not overlap with the previous ones,
        # we have to remove from the index the 7 positions upstream and downstream of the match.

        open_sites = np.delete(open_sites, np.where(np.isin(open_sites, np.arange(matches[-1] - 7, matches[-1] + 8))))
        if len(open_sites) == 0:
            break

    # Choose if/which binds; successes : list of sample position among the matches where the probability of
    # association is good enough to have a bound;
    successes = np.random.choice([True, False], replace=True, size=len(matches), p=[kon, 1 - kon])
    matches = matches[successes]
    if len(bins) > 0:
        bins = bins[successes]

    if len(matches) == 0:
        # if no one match has a good enough probability Kon to be binding site ;
        return RAD51(bound=rad51_state.state,
                     strand='negative',
                     donor_invasion=np.array([], dtype='<U12'),
                     lys2_microhomology=np.array([], dtype=int,),
                     genome_bins=np.array([], dtype='<U22'))

    # Set IDs of each bound (Heterology (H) vs LYS);
    # If LYS, set as genomic position in + strand notation

    # id_probs : vector the matches which are among the self-MHs positions, divided by the total number of
    # apparitions in the genome for the MH itself;
    # identities : list of id (H or LYS) according the above id.probs for each match ;

    identities = np.array([], dtype='<U16')

    if mode == 'bins':
        for ii_bin in range(len(bins)):
            if bins[ii_bin] == 'chr2_470000_480000':
                identities = np.append(identities, 'LYS')
            else:
                identities = np.append(identities, 'H')
    else:
        id_probs = np.array([], dtype=int)
        for ii_match, match in enumerate(matches):
            if match in current_fragment.self_micros:
                nb_self_micros = len(current_fragment.self_micros[match])
                id_probs = np.append(id_probs, nb_self_micros / current_fragment.mh_occurrences[match])
            else:
                id_probs = np.append(id_probs, 1 / current_fragment.mh_occurrences[match])

            probs3 = [np.max([0, 1 - id_probs[ii_match]]), id_probs[ii_match]]
            choices = np.random.choice(['H', 'LYS'], replace=True, size=1, p=probs3)
            identities = np.append(identities, choices)

    # donor_ids : vector of extracted SE that invaded lys2 (and not heterology (H))
    donor_ids = matches[np.where(identities == 'LYS')[0]]
    if len(donor_ids) > 0:
        donor_ids = choose_self_micros(donor_index=donor_ids, current_fragment=current_fragment)

    # 473927 - donor.ids : position of the last nt for the ly_sequence
    # in the chr II - position of the donor where the MH is "LYS"
    if len(identities[identities == 'LYS']) > 0:
        ii_id = 0
        for idx in np.where(identities == 'LYS')[0]:
            identities[idx] = str(473927 - donor_ids[ii_id])
            ii_id += 1

    if rad51_state.state != "unbound":
        # remove MH ids that have already been counted as donor
        remove = np.where((identities != 'H') & (np.in1d(identities, rad51_state.donor_invasion)))
        if len(remove) > 0:
            identities = np.delete(identities, remove)
            matches = np.delete(matches, remove)
            if mode == 'bins':
                bins = np.delete(bins, remove)

    # LYS alignment or miss-alignments
    # for LYS, match to correct by heterology within lys already allowed
    return RAD51(bound=rad51_state.state,
                 strand='negative',
                 donor_invasion=identities,
                 lys2_microhomology=matches,
                 genome_bins=bins)


""""
#####################################################################
#######                MICROHOMOLOGIE TETHERING               #######
#####################################################################
"""


def tethering(rad51_state: RAD51,
              current_fragment: Fragment,
              mode: str,
              kon: int | float,
              window: int,
              bindings_per_tethering: int) -> RAD51:
    """
    When micro-homologies are bound to the NPF, we try to bind around each of them a few number of others

    :param rad51_state: RAD51 Object that occupancies' information
    (positions of micro-homology, identities, bins etc ...)
    :param current_fragment: Fragment object with current fragment uid, length, sequences, self-micros etc ...
    :param mode: precise if the simulation uses the experimental contact bins or not
    :param kon: probability for each binding try
    :param window: the genomic distance of the tethering effect (per side)
    :param bindings_per_tethering: bindings allowed to occur per tethering
    :return: RAD51 Object with new matches / bound obtained by tethering
    """

    new_bindings_rad51 = RAD51()
    correct_bindings = np.random.permutation(len(rad51_state.donor_invasion))

    if len(find_occupancies(rad51_state=rad51_state, current_fragment=current_fragment)) == 0:
        return new_bindings_rad51

    bindings = np.array([], dtype=int)
    identities = np.array([], dtype='<U12')
    bins = np.array([], dtype='<U22')

    for bindings_index in correct_bindings:
        # if all the sites are occupied once we add the binding has additional removals :
        if len(bindings) > 0:
            if len(find_occupancies(rad51_state=rad51_state,
                                    current_fragment=current_fragment,
                                    additional_removals=bindings)) == 0:
                break
        else:
            if len(find_occupancies(rad51_state=rad51_state,
                                    current_fragment=current_fragment)) == 0:
                break

        # current_ph_position : index of a lys2_microhomologie;
        current_mh_position = rad51_state.lys2_microhomology[bindings_index]
        current_identity = rad51_state.donor_invasion[bindings_index]
        current_bin = None
        if mode == 'bins':
            current_bin = rad51_state.genome_bins[bindings_index]

        if len(bindings) == 0:
            additional = None
        else:
            additional = bindings

        # We look if we have available open sites around the current MH locus, i.e. into the search windows around it;
        open_sites = find_occupancies(rad51_state=rad51_state,
                                      current_fragment=current_fragment,
                                      lower_window=current_mh_position - window,
                                      upper_window=current_mh_position + window,
                                      additional_removals=additional)

        if len(open_sites) == 0:
            continue
        else:
            current_bindings = np.array([], dtype=int)
            # Here we want for each tethering, bound an open site located in the search window of our current locus
            for j in range(bindings_per_tethering):
                if len(open_sites) == 1:
                    candidate = open_sites
                else:
                    candidate = np.random.choice(open_sites, replace=False, size=1)

                yy = np.random.uniform(0, 1)
                if yy <= kon:
                    current_bindings = np.append(current_bindings, candidate)
                    identities = np.append(identities, current_identity)
                    bins = np.append(bins, current_bin)

                # We have to remove the candidate from the open sites and the 7 positions upstream and downstream it ;
                if len(current_bindings) > 0 and current_bindings[-1] == candidate:
                    rm_open_sites = np.where(np.isin(open_sites, np.array(np.arange(candidate - 7, candidate + 8))))
                    open_sites = np.delete(open_sites, rm_open_sites)

                    if len(open_sites) == 0:
                        break
            bindings = np.append(bindings, current_bindings)

    donor_ids = bindings
    if len(donor_ids) > 0:
        donor_ids = choose_self_micros(donor_index=donor_ids, current_fragment=current_fragment)

    for ii_idt, idt in enumerate(identities):
        if idt != 'H':
            identities[ii_idt] = str(473927 - donor_ids[ii_idt])

    new_bindings_rad51.lys2_microhomology = np.append(new_bindings_rad51.lys2_microhomology, donor_ids)
    new_bindings_rad51.donor_invasion = np.append(new_bindings_rad51.donor_invasion, identities)
    new_bindings_rad51.genome_bins = np.append(new_bindings_rad51.genome_bins, bins)

    if rad51_state.state != "unbound" and len(new_bindings_rad51.donor_invasion) > 0:
        # remove MH ids that have already been counted as donor
        remove = np.where(np.isin(bindings, rad51_state.lys2_microhomology))[0]
        if len(remove) > 0:
            new_bindings_rad51.donor_invasion = np.delete(new_bindings_rad51.donor_invasion, remove)
            new_bindings_rad51.lys2_microhomology = np.delete(new_bindings_rad51.lys2_microhomology, remove)
            new_bindings_rad51.genome_bins = np.delete(new_bindings_rad51.genome_bins, remove)

    return new_bindings_rad51


""""
#####################################################################
#######          INVASION / ZIPPING / DLOOP FORMATION         #######
#####################################################################
"""


def invasion(current_rad54: int,
             donor_occupancy: Occupancies,
             current_fragment: Fragment,
             positions_rad54: list[int],
             positions_rdh54: list[int],
             basal_zip_length: int = 8) -> tuple[int, int] | None:

    """
    Dloop formation

    :param current_rad54: position of current rad54 that will zip the fragment to another rad554/rdh54
    :param donor_occupancy: state of all well bound mh (heterologous or homologous)
    :param current_fragment: Fragment object with current fragment uid, length, sequences, self-micros etc ...
    :param positions_rad54: list of position of all rad54
    :param positions_rdh54: list of position of all rdh54
    :param basal_zip_length: number of minimum required bound nucleotides to engage an invasion
    :return: tuple with position of beginning and position of ending of the invaded fragment
    """

    if donor_occupancy.id[current_rad54] != 'homology':
        return None

    # initialize the portion of nts to zip ;
    # start : current rad54 ;
    # stop : nearest rad54 or rdh54 from the start position ;
    # invaded_fragment : sequence of nts between start and stop ;

    start_pos = current_rad54
    if start_pos == np.max(positions_rad54):
        # Terminal DLoop
        stop_pos = current_fragment.length - 1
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
