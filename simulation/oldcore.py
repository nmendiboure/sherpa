import copy
import numpy as np
import pandas as pd
from typing import Optional
from simulation.proteins import RAD51
from simulation.genome import Filament
from utils.tools import varange

"""
#########################################################################################################
#######                             OLD/FORMER CORE FUNCTIONS                                     #######
#########################################################################################################
"""

""""
#####################################################################
#######           FIND FREE / UN-OCCUPIED SITES               #######
#####################################################################
"""


def find_occupancies(rad51_state: RAD51,
                     current_filament: Filament,
                     additional_removals: Optional[np.array] = None,
                     lower_window: Optional[int] = -1,
                     upper_window: Optional[int] = 10 ** 6) -> np.array:

    """
    Find free sites on nucleo-protein filament that are not yet bound to a micro-homology
    :param rad51_state: RAD51 Object that occupancies' information
    (positions of micro-homology, identities, bins etc ...)
    :param current_filament: Fragment object with current fragment uid, length, sequences, self-micros etc ...
    :param additional_removals: list of additional sites to set as occupied on the NPF
    :param lower_window: For tethering step, lower boundary to bound micro-homologies on the NPF
    :param upper_window: For tethering step, upper boundary to bound micro-homologies on the NPF
    :return: list of position of sites that are free on the NPF
    """

    indices = np.arange(current_filament.length - 7)

    if rad51_state.state == "unbound":
        return indices

    pos_rm = varange(rad51_state.microhomologies_positions, 7)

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


def genome_wide_sei(initial_binding_tries: np.int64,
                    rad51_state: RAD51,
                    current_filament: Filament,
                    kon: int | float,
                    bins_matrix: Optional[np.ndarray],
                    idx_to_bins: Optional[dict]) -> RAD51:

    """
    Search micro-homologies to bind across the whole genome

    :param initial_binding_tries: number of maximum bindings tries that can be made
    :param rad51_state: RAD51 Object that occupancies' information
    (positions of micro-homology, identities, bins etc ...)
    :param current_filament: Filament object with current filament uid, length, sequences, self-micros etc ...
    :param kon: probability for each binding try
    :param bins_matrix: if mode is set as 'bins', matrix of probability/frequence of contact for each 8nts sequences,
    in each chromosome bins
    :param idx_to_bins: dict that associates a number to a bin
    :return: RAD51 Object with new matches / bound
    """

    # don't let those already occupied be chosen
    open_sites = find_occupancies(rad51_state=rad51_state,
                                  current_filament=current_filament)  # indexes of unoccupied sites

    if len(open_sites) == 0:  # if all the sites are occupied
        return RAD51(bound=rad51_state.state,
                     strand=rad51_state.strand,
                     donor_type=np.array([], dtype='<U12'),
                     donor_location=np.array([], dtype='<U16'),
                     mh_positions=np.array([], dtype=int),
                     genome_bins=np.array([], dtype='<U22'))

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
                current_filament.mh_probabilities[open_sites] / np.sum(current_filament.mh_probabilities[open_sites])
            current_match = np.random.choice(open_sites, size=1, replace=False, p=probs1)[0]

        matches = np.append(matches, current_match)
        current_microhomology = current_filament.microhomologies[current_match]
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

        open_sites = np.delete(open_sites, np.where(np.isin(open_sites, np.arange(matches[-1] - 7, matches[-1] + 8))))
        if len(open_sites) == 0:
            break

    # Choose if/which binds; successes : list of sample position among the matches where the probability of
    # association is good enough to have a bound;
    successes = np.random.choice([True, False], replace=True, size=len(matches), p=[kon, 1 - kon])
    matches = matches[successes]
    bins = bins[successes]
    donor_locations = donor_locations[successes]

    if len(matches) == 0:
        # if no one match has a good enough probability Kon to be binding site ;
        return RAD51(bound=rad51_state.state,
                     strand='negative',
                     donor_type=np.array([], dtype='<U12'),
                     mh_positions=np.array([], dtype=int,),
                     genome_bins=np.array([], dtype='<U22'))

    # Set IDs of each bound (Heterology (H) vs LYS);
    # If LYS, set as genomic position in + strand notation

    # id_probs : vector the matches which are among the self-MHs positions, divided by the total number of
    # apparitions in the genome for the MH itself;
    # identities : list of id (H or LYS) according the above id.probs for each match ;

    identities = np.array([], dtype='<U16')

    for ii_bin in range(len(bins)):
        if bins[ii_bin] == 'chr2_470000_480000':
            identities = np.append(identities, 'LYS')
        else:
            identities = np.append(identities, 'H')

    # donor_ids : vector of extracted SE that invaded lys2 (and not heterology (H))
    donor_ids = matches[np.where(identities == 'LYS')[0]]
    if len(donor_ids) > 0:
        donor_ids = choose_self_micros(donor_index=donor_ids, current_filament=current_filament)

    # 473927 - donor.ids : position of the last nt for the ly_sequence
    # in the chr II - position of the donor where the MH is "LYS"
    if len(identities[identities == 'LYS']) > 0:
        ii_id = 0
        for idx in np.where(identities == 'LYS')[0]:
            identities[idx] = str(473927 - donor_ids[ii_id])
            ii_id += 1

    if rad51_state.state != "unbound":
        # remove MH ids that have already been counted as donor
        remove = np.where((identities != 'H') & (np.in1d(identities, rad51_state.donor_type)))
        if len(remove) > 0:
            identities = np.delete(identities, remove)
            matches = np.delete(matches, remove)
            bins = np.delete(bins, remove)
            donor_locations = np.delete(donor_locations, remove)

    # LYS alignment or miss-alignments
    # for LYS, match to correct by heterology within lys already allowed
    return RAD51(bound=rad51_state.state,
                 strand='negative',
                 donor_type=identities,
                 donor_location=donor_locations,
                 mh_positions=matches,
                 genome_bins=bins)

""""
#####################################################################
#######               MICROHOMOLOGIEs TETHERING               #######
#####################################################################
"""


def tethering(rad51_state: RAD51,
              current_filament: Filament,
              mode: str,
              kon: int | float,
              window: int,
              bindings_per_tethering: int) -> RAD51:
    """
    When micro-homologies are bound to the NPF, we try to bind around each of them a few number of others

    :param rad51_state: RAD51 Object that occupancies' information
    (positions of micro-homology, identities, bins etc ...)
    :param current_filament: Filament object with current filament uid, length, sequences, self-micros etc ...
    :param mode: precise if the simulation uses the experimental contact bins or not
    :param kon: probability for each binding try
    :param window: the genomic distance of the tethering effect (per side)
    :param bindings_per_tethering: bindings allowed to occur per tethering
    :return: RAD51 Object with new matches / bound obtained by tethering
    """

    new_bindings_rad51 = RAD51()
    correct_bindings = np.random.permutation(len(rad51_state.donor_invasion))

    if len(find_occupancies(rad51_state=rad51_state, current_filament=current_filament)) == 0:
        return new_bindings_rad51

    bindings = np.array([], dtype=int)
    identities = np.array([], dtype='<U12')
    bins = np.array([], dtype='<U22')

    for bindings_index in correct_bindings:
        # if all the sites are occupied once we add the binding has additional removals :
        if len(bindings) > 0:
            if len(find_occupancies(rad51_state=rad51_state,
                                    current_filament=current_filament,
                                    additional_removals=bindings)) == 0:
                break
        else:
            if len(find_occupancies(rad51_state=rad51_state,
                                    current_filament=current_filament)) == 0:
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
                                      current_filament=current_filament,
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
        donor_ids = choose_self_micros(donor_index=donor_ids, current_filament=current_filament)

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


if __name__ == '__main__':
    # """"
    # #####################################################################
    # #######         TETHERING / MICRO-HOMOLOGIZER     (MAIN)      #######
    # #####################################################################
    # """
    # if occupied_rad51.state != 'unbound':
    #     if len(np.where(occupied_rad51.donor_invasion != 'H')[0]) >= 1:
    #         new_bindings = tethering(rad51_state=occupied_rad51,
    #                                  current_filament=filament,
    #                                  mode=sim_protocol.mode,
    #                                  kon=sim_protocol.kon,
    #                                  window=sim_protocol.sw,
    #                                  bindings_per_tethering=sim_protocol.tethering)
    #
    #         occupied_rad51.donor_invasion = np.append(occupied_rad51.donor_invasion,
    #                                                   new_bindings.donor_invasion)
    #
    #         occupied_rad51.lys2_microhomology = np.append(occupied_rad51.lys2_microhomology,
    #                                                       new_bindings.lys2_microhomology)
    #         if sim_protocol.mode == 'bins':
    #             occupied_rad51.genome_bins = np.append(occupied_rad51.genome_bins,
    #                                                    new_bindings.genome_bins)
    pass
