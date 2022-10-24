import numpy as np
import pandas as pd
import copy
from typing import Optional

from .proteins import RAD51, RAD54, RDH54
from .experiment import Occupancies
from .genome import Filament, Genome
from utils.tools import varange, find_nearest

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


def find_occupancies(rad51_occupancies: RAD51,
                     current_filament: Filament,
                     additional_removals: Optional[np.array] = None,
                     lower_window: Optional[int] = -1,
                     upper_window: Optional[int] = 10 ** 6) -> np.array:

    """
    Find free sites on nucleo-protein filament that are not yet bound to a micro-homology

    :param rad51_occupancies: RAD51 Object that occupancies' information
    (positions of micro-homology, identities, bins etc ...)
    :param current_filament: Filament object with current filament uid, length, sequences, self-micros etc ...
    :param additional_removals: list of additional sites to set as occupied on the NPF
    :param lower_window: For tethering step, lower boundary to bound micro-homologies on the NPF
    :param upper_window: For tethering step, upper boundary to bound micro-homologies on the NPF
    :return: list of position of sites that are free on the NPF
    """

    indices = np.arange(current_filament.length - 7)

    if rad51_occupancies.state == "unbound":
        return indices

    pos_rm = varange(rad51_occupancies.mh_positions, 7)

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


def genome_wide_sei(rad51_occupancies: RAD51,
                    rad54_positions: np.ndarray,
                    rdh54_positions: np.ndarray,
                    current_filament: Filament,
                    genome: Genome,
                    kon: int | float,
                    mismatches: list[int],
                    bins_matrix: Optional[np.ndarray],
                    idx_to_bins: Optional[dict]) -> RAD51:

    # don't let those already occupied be chosen
    open_sites = find_occupancies(rad51_occupancies=rad51_occupancies,
                                  current_filament=current_filament)  # indexes of unoccupied sites

    if len(open_sites) == 0:  # if all the sites are occupied
        return RAD51(bound=rad51_occupancies.state,
                     donor_type=np.array([], dtype='<U12'),
                     donor_location=np.array([], dtype='<U16'),
                     mh_positions=np.array([], dtype=int),
                     span=np.array([], dtype=object),
                     genome_bins=np.array([], dtype='<U22'))

    if len(open_sites) == 1:
        # if there is only one available site,the last remaining site appends the vector matches
        match = open_sites[0]

    else:
        # We draw a site among those available which will be matched with an MH according to the respective
        # probabilities of the MHs :

        probs1 = \
            current_filament.mh_probabilities[open_sites] / np.sum(current_filament.mh_probabilities[open_sites])
        match = np.random.choice(open_sites, size=1, replace=False, p=probs1)[0]

    successes = np.random.choice([True, False], replace=True, size=1, p=[kon, 1 - kon])
    if not successes:
        return RAD51(bound=rad51_occupancies.state,
                     donor_type=np.array([], dtype='<U12'),
                     donor_location=np.array([], dtype='<U16'),
                     mh_positions=np.array([], dtype=int),
                     span=np.array([], dtype=object),
                     genome_bins=np.array([], dtype='<U22'))

    microhomology = current_filament.microhomologies[match]
    match_contact_freq = bins_matrix[match, :]
    bins_encounters_idx = np.where(match_contact_freq > 0)[0]
    candidate_bins = [idx_to_bins[x] for x in bins_encounters_idx]
    probs2 = match_contact_freq[bins_encounters_idx] / np.sum(match_contact_freq[bins_encounters_idx])
    donor_bin = np.random.choice(candidate_bins, replace=False, p=probs2)
    donor_location = microhomology.get_location_within_bin(donor_bin)
    donor_chr_id, donor_direction, donor_pos = donor_location.split('_')
    donor_pos = int(donor_pos)
    donor_chr_seq = genome.chr_sequences[donor_chr_id]

    open_sites = np.delete(open_sites, np.where(np.isin(open_sites, np.arange(match, match + 8))))

    closest_rad54_low = find_nearest(rad54_positions, match, 'lower')
    closest_rad54_up = find_nearest(rad54_positions, match, 'upper')
    closest_rdh54_up = find_nearest(rdh54_positions, match, 'upper')
    filament_dloop_candidate = np.arange(closest_rad54_low, min(closest_rad54_up, closest_rdh54_up))

    counter = 0
    mismatch_counter = 0
    mismatches_allowed = mismatches[0]
    mismatches_reset = mismatches[1]
    if donor_direction == '5to3':
        donor_dloop_candidate = np.arange(donor_pos-(match-filament_dloop_candidate[0]),
                                          donor_pos+(filament_dloop_candidate[1]-match))
        for (nt_filament, nt_donor) in zip(filament_dloop_candidate, donor_dloop_candidate):
            print(nt_filament, nt_donor)
            if current_filament.sequence[nt_filament] == donor_chr_seq[nt_filament]:
                print('YEEAH')


    print('DONE')



""""
#####################################################################
#######          INVASION / ZIPPING / DLOOP FORMATION         #######
#####################################################################
"""


def invasion(current_rad54: int,
             donor_occupancy: Occupancies,
             current_filament: Filament,
             positions_rad54: list[int],
             positions_rdh54: list[int],
             basal_zip_length: int = 8) -> tuple[int, int] | None:

    """
    Dloop formation

    :param current_rad54: position of current rad54 that will zip the filament to another rad554/rdh54
    :param donor_occupancy: state of all well bound mh (heterologous or homologous)
    :param current_filament: Filament object with current filament uid, length, sequences, self-micros etc ...
    :param positions_rad54: list of position of all rad54
    :param positions_rdh54: list of position of all rdh54
    :param basal_zip_length: number of minimum required bound nucleotides to engage an invasion
    :return: tuple with position of beginning and position of ending of the invaded filament
    """

    if donor_occupancy.donor_type[current_rad54] != 'homology':
        return None

    # initialize the portion of nts to zip ;
    # start : current rad54 ;
    # stop : nearest rad54 or rdh54 from the start position ;
    # invaded_filament : sequence of nts between start and stop ;

    start_pos = current_rad54
    if start_pos == np.max(positions_rad54):
        # Terminal DLoop
        stop_pos = current_filament.length - 1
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
