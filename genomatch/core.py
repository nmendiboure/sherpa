import numpy as np
import random
import bisect
from typing import List, Dict

from classes.filament import Filament
from classes.fragment import Fragment
from classes.dloop import Dloop
from classes.genome import Genome
from classes.donor import Donor


def kmer_sampling(genome: Genome, filament: Filament, kon: float) -> Fragment | None:
    """
    ##################################################
    #######   GENOME WIDE SEARCH KMER SEEDING  #######
    ##################################################
    """

    if random.random() >= kon:
        return

    open_sites: np.ndarray = filament.sites[filament.open_sites]
    if open_sites.size == 0:
        return

    index: int = int(random.random() * open_sites.size)
    match: int = open_sites[index]

    if random.random() >= filament.kmers_proba[match]:
        return

    kmer = filament.kmers[match]
    bins_names: List[str] = genome.bins_names
    bins_cum_weights = filament.cumulative_sum_matrix

    x = random.random() * bins_cum_weights[match, :][-1]
    bin_: str = bins_names[bisect.bisect(bins_cum_weights[match, :], x)]
    donor_chr = int(bin_.split(":")[0])
    donor_bin = int(bin_.split(":")[1])
    donor_strand, donor_start = kmer.compute_locus(chr_id=donor_chr, bin_id=donor_bin)

    match_seq = filament.kmers[match].sequence
    fragment = Fragment(uid=match, sequence=match_seq, )
    fragment.creation_time = filament.time
    fragment.start = match
    fragment.end = match + filament.ksize - 1
    fragment.size = filament.ksize
    fragment.positions = [m for m in range(match, match + filament.ksize)]
    fragment.donor_chr = donor_chr
    fragment.donor_strand = donor_strand
    fragment.donor_bin = donor_bin
    fragment.donor_start = donor_start
    fragment.donor_end = donor_start + filament.ksize - 1
    fragment.donor_positions = [donor_start + i for i in range(filament.ksize)]

    return fragment


def find_closest_lower(array: np.ndarray, value: int) -> int:
    if value <= np.min(array):
        return 0
    else:
        return array[array < value].max()


def find_closest_upper(array: np.ndarray, value: int) -> int:
    if value >= np.max(array):
        return 10**5
    else:
        return array[array > value].min()


def check_for_overlaps(filament: Filament, fragment: Fragment):
    """
    ####################################
    #####    CHECK FOR OVERLAPS    #####
    ####################################
    """

    frag_a = fragment
    frag_a_pos = set(fragment.positions)
    frag_to_remove = []
    for frag_b in list(filament.fragments.values()):
        if frag_a.uid == frag_b.uid:
            continue

        overlapped_pos = frag_a_pos.intersection(frag_b.positions)
        if overlapped_pos:
            if len(overlapped_pos) == frag_b.size:
                frag_to_remove.append(frag_b)
            else:
                overlapped_pos_list = list(overlapped_pos)
                idx = [frag_b.positions.index(pos) for pos in overlapped_pos_list]
                frag_b.positions = [pos for pos in frag_b.positions if pos not in overlapped_pos_list]
                frag_b.mismatches = [pos for pos in frag_b.mismatches if pos not in overlapped_pos_list]
                frag_b.donor_positions = [pos for i, pos in enumerate(frag_b.donor_positions) if i not in idx]
                frag_b.start = frag_b.positions[0]
                frag_b.end = frag_b.positions[-1]
                frag_b.size -= len(overlapped_pos_list)

    for frag in frag_to_remove:
        filament.pop_fragment(frag)
        filament.occupied_nts[frag.positions] = 0
        held_sites = [p for p in range(frag.start - 7, frag.start) if not filament.occupied_nts[p]]
        held_sites += [q for q in frag.positions if q in filament.sites]
        filament.open_sites[held_sites] = 1


def extension(genome: Genome, filament: Filament, donors: List[Donor],
              fragment: Fragment, n_triplet: int, n_contiguous: int):

    """
    ##################################################
    ###########     KMER ELONGATION       ############
    ##################################################
    """

    invaded_positions: np.array = filament.get_zipped_nts()
    rad54_array: np.array = filament.rad54_array
    rdh54_array: np.array = filament.rdh54_array
    prot54_array: np.array = filament.prot54_array

    closest_stop_idx: Dict[str, int] = {
        '5': find_closest_lower(array=prot54_array, value=fragment.uid) if len(prot54_array) else 0,
        '3': find_closest_upper(array=prot54_array, value=fragment.uid) if len(prot54_array) else filament.size - 1
    }

    if closest_stop_idx['5'] == 0 and closest_stop_idx['5'] not in rad54_array:
        closest_stop_idx['5'] = -1
        
    closest_stop_type: Dict[str, str] = {
        '5': 'rad54'
        if closest_stop_idx['5'] in rad54_array else 'rdh54' if closest_stop_idx['5'] in rdh54_array else '0',
        '3': 'rad54'
        if closest_stop_idx['3'] in rad54_array else 'rdh54' if closest_stop_idx['3'] in rdh54_array else 'filament_end'
    }

    donor_chr: int = fragment.donor_chr
    donor_strand: int = fragment.donor_strand
    donor_start: int = fragment.donor_start
    donor_chr_seq: str = genome.chr_sequences[donor_chr][donor_strand]

    """
    ####################################
    ####  RIGHT SIDE EXTENSION  (3') ###
    ####################################
    """

    mm_triplet: int = 0
    fragment_pos_right: int = fragment.end
    current_donor_pos_right: int = donor_start + fragment.size - 1

    triplet_counter: int = 0
    first_right: bool = True
    while True:
        fragment_pos_right += 1
        current_donor_pos_right += 1
        triplet_counter += 1

        if fragment_pos_right > closest_stop_idx['3']:
            stop_right = closest_stop_type['3']
            break
        if fragment_pos_right in invaded_positions:
            stop_right = 'zip'
            break
        if current_donor_pos_right >= len(donor_chr_seq):
            stop_right = 'donor_end'
            break

        if triplet_counter % 3 == 0:
            mm_triplet = 0

        f = filament.sequence[fragment_pos_right]
        d = donor_chr_seq[current_donor_pos_right]
        if f != d:
            if first_right:
                stop_right = 'mismatch'
                break

            mm_triplet += 1
            if mm_triplet > n_triplet:
                stop_right = 'mismatch'
                break

            if all(fragment_pos_right - i in fragment.mismatches for i in range(1, n_contiguous + 2)):
                stop_right = 'mismatch'
                break

            fragment.mismatches.add(fragment_pos_right)

        first_right = False
        fragment.sequence += f
        fragment.size += 1
        fragment.end = fragment_pos_right
        fragment.positions.append(fragment_pos_right)
        fragment.donor_positions.append(current_donor_pos_right)

    """
    ####################################
    #####    LEFT SIDE EXTENSION   #####
    ####################################
    """

    mm_triplet = 0
    fragment_pos_left = fragment.start
    new_positions_left: list = []
    current_donor_pos_left = donor_start
    donor_positions_left: list = []

    triplet_counter = 0
    first_left = True
    while True:
        fragment_pos_left -= 1
        current_donor_pos_left -= 1
        triplet_counter += 1

        if fragment_pos_left <= closest_stop_idx['5']:
            stop_left = closest_stop_type['5']
            break
        if current_donor_pos_left <= -1:
            stop_left = 'donor_0'
            break

        if triplet_counter % 3 == 0:
            mm_triplet = 0

        f = filament.sequence[fragment_pos_left]
        d = donor_chr_seq[current_donor_pos_left]
        if f != d:
            if first_left:
                stop_left = 'mismatch'
                break

            mm_triplet += 1
            if mm_triplet > n_triplet:
                stop_left = 'mismatch'
                break

            if all(fragment_pos_left + i in fragment.mismatches for i in range(1, n_contiguous + 2)):
                stop_left = 'mismatch'
                break

            fragment.mismatches.add(fragment_pos_left)

        first_left = False
        fragment.sequence = f + fragment.sequence
        fragment.size += 1
        fragment.start = fragment_pos_left
        new_positions_left.append(fragment_pos_left)
        donor_positions_left.append(current_donor_pos_left)

    fragment.positions = new_positions_left[::-1] + fragment.positions
    fragment.donor_positions = donor_positions_left[::-1] + fragment.donor_positions

    check_for_overlaps(filament=filament, fragment=fragment)

    for donor in donors:
        if donor.is_matched(fragment):
            filament.records_data["associations_homologous_count"] += 1
            break

    fragment.edge3prime = stop_right
    fragment.edge5prime = stop_left
    filament.records_data["associations_count"] += 1
    filament.add_fragment(fragment)


def dloop_formation(genome: Genome, filament: Filament, fragment: Fragment, donors: List[Donor]):
    """
    ####################################
    #####     D-LOOP FORMATION     #####
    ####################################
    """

    mega_dloops = []
    dloops_to_remove = []

    current_rad54 = fragment.end
    #  We create a new dloop from the fragment
    #  Actually, we just copy the fragment attributes to the new_dloop object
    #  Note that we can also create a new_dloop from two dloops, to give a "merged" dloop or "mega_dloop"

    new_dloop = Dloop.from_fragment(fragment, filament.time)

    #   Count the number of formed dloop on the expected donor
    #   and record the first time a dloop is made with it
    for donor in donors:
        if donor.is_matched(new_dloop):
            filament.records_data["dloops_homologous_count"] += 1
            filament.records_data["dloops_homologous_total_size"] += new_dloop.size

        if np.isnan(filament.records_data["1st_dloop_homologous_timepoint"]):
            filament.records_data["1st_dloop_homologous_timepoint"] = filament.time
        break

    # Here, the else after the for loop is executed only if the for loop ended normally
    else:
        filament.records_data["dloops_heterologous_total_size"] += new_dloop.size

    #   and record the first time a dloop is made
    if np.isnan(filament.records_data["1st_dloop_timepoint"]):
        filament.records_data["1st_dloop_timepoint"] = filament.time

    #  update the dloop contact matrix (count and size of dloops)
    bins_to_idx = genome.bins_to_idx
    dloop_bin_idx: int = bins_to_idx[f"{new_dloop.donor_chr}:{new_dloop.donor_bin}"]
    filament.timeseries.dloops_count[dloop_bin_idx] += 1
    filament.timeseries.dloops_sizes[dloop_bin_idx] += new_dloop.size

    filament.pop_fragment(fragment)
    filament.add_dloop(new_dloop)


def invasion(genome: Genome, filament: Filament, donors: List[Donor], kon: float, n_triplet: int, n_contiguous: int):

    """
    Parameters
    Returns
    -------
    """

    fragment = kmer_sampling(genome=genome, filament=filament, kon=kon)
    if not fragment:
        return

    extension(
        genome=genome, filament=filament, donors=donors,
        fragment=fragment, n_triplet=n_triplet, n_contiguous=n_contiguous
    )

    go_dloop = False
    if fragment.edge3prime == "rad54":
        rad54_mask = fragment.positions[-filament.rad54_footprint:]
        rad54_inner_mismatches = [m for m in fragment.mismatches if m in rad54_mask]
        if np.any(np.diff(rad54_inner_mismatches) <= filament.rad54_alpha):
            return
        go_dloop = True

    if not go_dloop:
        return
    else:
        dloop_formation(filament=filament, fragment=fragment, donors=donors, genome=genome)


""""
###########################################################
#######      PROBABILITY OF STARTING EXTENSION      #######
###########################################################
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
    last_rad54: int = filament.rad54_array[-1]
    if last_rad54 in dloops_keys and ke1 > 0:
        last_dloop = filament.dloops[last_rad54]
        yke1 = np.random.uniform(0, 1)
        if yke1 < ke1:
            filament.records_data["recombination_trigger_timepoint"] = filament.time
            filament.records_data["recombination_filament_location"] = last_dloop.end
            filament.records_data["recombination_donor_type"] = "homologous" if any(
                last_dloop.donor_bin in donor.bins for donor in donors) else "heterologous"
            filament.records_data["recombination_type"] = "terminal"
            return True

    #   if the terminal rad54 does not form dloop, but another internal rad54 does then try ke2
    if ke2 > 0:
        chosen_rad54 = np.random.choice(list(dloops_keys))
        chosen_dloop = filament.dloops[chosen_rad54]
        yke2 = np.random.uniform(0, 1)
        if yke2 < ke2:
            filament.records_data["recombination_trigger_timepoint"] = filament.time
            filament.records_data["recombination_filament_location"] = chosen_dloop.end
            filament.records_data["recombination_donor_type"] = "homologous" if any(
                chosen_dloop.donor_bin in donor.bins for donor in donors) else "heterologous"
            filament.records_data["recombination_type"] = "internal"
            return True

    return False


def fragment_disruption(filament: Filament, koff1: float):

    if not filament.fragments:
        return

    index: int = int(random.random() * len(filament.fragments))
    fragment = list(filament.fragments.values())[index]
    f_size: int = fragment.size

    if f_size < 8:
        koff1 = 1
    elif f_size == 8:
        koff1 = koff1
    elif f_size == 9:
        koff1 /= 2
    elif f_size <= 12:
        koff1 /= 4
    elif f_size <= 15:
        koff1 /= 8
    elif f_size <= 18:
        koff1 /= 16
    elif f_size <= 21:
        koff1 /= 32
    else:
        koff1 /= 64

    if random.random() < koff1:
        filament.records_data["koff1_disruptions_count"] += 1
        filament.records_data["koff1_disruptions_total_size"] += fragment.size
        filament.pop_fragment(fragment)
        
        
def dloop_disruption(filament: Filament, koff2: float):

    if not filament.dloops:
        return

    index: int = int(random.random() * len(filament.dloops))
    dloop = list(filament.dloops.values())[index]
    d_size: int = dloop.size

    if 9 <= d_size < 24:
        koff2 = koff2
    elif 25 <= d_size < 48:
        koff2 /= 2
    elif 49 <= d_size < 96:
        koff2 /= 4
    elif 97 <= d_size < 152:
        koff2 /= 8
    elif 153 <= d_size < 256:
        koff2 /= 32
    else:
        koff2 /= 64

    if random.random() < koff2:
        filament.records_data["koff2_disruptions_count"] += 1
        filament.records_data["koff2_disruptions_total_size"] += dloop.size
        filament.pop_dloop(dloop)
