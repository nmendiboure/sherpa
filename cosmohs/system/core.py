import numpy as np
import random
import bisect
from typing import List

import system.experiment as exp
from classes.filament import Filament
from classes.fragment import Fragment, Dloop
from classes.genome import Genome
from classes.donor import Donor
import utils.tools as tools


def kmer_sampling(genome: Genome, filament: Filament, kon: float) -> Fragment | None:
    """
    ##################################################
    #######   GENOME WIDE SEARCH KMER SEEDING  #######
    ##################################################
    """

    open_sites: np.ndarray = filament.sites[filament.open_sites]
    if open_sites.size == 0:
        return

    index = int(random.random() * open_sites.size)
    match = open_sites[index]
    proba = kon * filament.micro_probabilities[match]

    if random.random() >= proba:
        return

    kmer = filament.microhomologies[match]
    bins_to_idx_list = list(filament.contacts_bins["bins_to_idx"].keys())
    bins_cum_weights = filament.contacts_bins["cum_weights"]

    x = random.random() * bins_cum_weights[match, :][-1]
    match_bin = bins_to_idx_list[bisect.bisect(bins_cum_weights[match, :], x)]
    match_info = kmer.set_location(genome=genome, current_bin=match_bin)
    match_chr, match_strand, match_pos = match_info
    match_seq = filament.microhomologies[match].sequence

    fragment = Fragment(sequence=match_seq, uid=match)
    fragment.positions = [m for m in range(match, match + filament.microsize)]
    fragment.creation_time = filament.time
    fragment.start = match
    fragment.end = match + filament.microsize - 1
    fragment.donor_positions = [match_pos + i for i in range(filament.microsize)]
    fragment.donor_chr = match_chr
    fragment.donor_strand = match_strand
    fragment.donor_bin = match_bin

    return fragment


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
                frag_b.mismatches_positions = \
                    [pos for pos in frag_b.mismatches_positions if pos not in overlapped_pos_list]
                frag_b.donor_positions = [pos for i, pos in enumerate(frag_b.donor_positions) if i not in idx]
                frag_b.start = frag_b.positions[0]
                frag_b.end = frag_b.positions[-1]
                frag_b.size -= len(overlapped_pos_list)

    for frag in frag_to_remove:
        filament.fragments.pop(frag.uid)
        filament.occupied_sites[frag.positions] = 0
        held_sites = [p for p in range(frag.start - 7, frag.start) if not filament.occupied_sites[p]]
        held_sites += [q for q in frag.positions if q in filament.sites]
        filament.open_sites[held_sites] = 1


def extension(
        genome: Genome,
        filament: Filament,
        donors: List[Donor],
        fragment: Fragment,
        n_triplet: int,
        n_contiguous: int
):
    """
    ##################################################
    ###########     KMER ELONGATION       ############
    ##################################################
    """

    invaded_pos = filament.get_invaded_nts()
    rad54_pos, rdh54_pos, rad_rdh54_pos = [np.array([]) for _ in range(3)]
    if len(filament.rad54_rdh54_positions[:, -1]) > 0:
        if len(filament.rad54_positions) > 0:
            rad54_pos = filament.rad54_positions[:, -1]
        if len(filament.rdh54_positions):
            rdh54_pos = filament.rdh54_positions[:, -1]
        rad_rdh54_pos = filament.rad54_rdh54_positions[:, -1]

    boundary_left = 0
    boundary_right = filament.length - 1
    if len(rad_rdh54_pos):
        boundary_left = tools.find_nearest(array=rad_rdh54_pos, key=fragment.uid, mode='lower', mini=0)
        boundary_right = tools.find_nearest(
            array=rad_rdh54_pos, key=fragment.uid, mode='upper', maxi=filament.length - 1)

    if boundary_left == 0 and boundary_left not in rad54_pos:
        boundary_left -= 1

    nearest_boundaries = {
        boundary_left: "rad54"
        if boundary_left in rad54_pos else "rdh54" if boundary_left in rdh54_pos else "0",
        boundary_right: "rad54"
        if boundary_right in rad54_pos else "rdh54" if boundary_right in rdh54_pos else "filament_end",
    }

    donor_chr_id = fragment.donor_chr
    donor_chr_seq = ""
    donor_direction = fragment.donor_strand
    donor_pos = fragment.donor_positions[0]
    if donor_direction == '5to3':
        donor_chr_seq = genome.chr_sequences[donor_chr_id][0]
    elif donor_direction == '3to5':
        donor_chr_seq = genome.chr_sequences[donor_chr_id][1]

    """
    ####################################
    #####   RIGHT SIDE EXTENSION   #####
    ####################################
    """

    mm_triplet = 0
    fragment_pos_right = fragment.end
    current_donor_pos_right = donor_pos + fragment.size - 1

    triplet_counter = 0
    first_right = True
    while True:
        fragment_pos_right += 1
        current_donor_pos_right += 1
        triplet_counter += 1

        if fragment_pos_right > boundary_right:
            stop_right = nearest_boundaries[boundary_right]
            break
        if fragment_pos_right in invaded_pos:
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
                stop_right = 'mm'
                break

            mm_triplet += 1
            if mm_triplet > n_triplet:
                stop_right = 'mm'
                break

            if all(fragment_pos_right - i in fragment.mismatches_positions for i in range(1, n_contiguous + 2)):
                stop_right = 'mm'
                break

            fragment.mismatches_positions.append(fragment_pos_right)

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
    current_donor_pos_left = donor_pos
    donor_positions_left: list = []
    mismatches_positions_left: list = []

    triplet_counter = 0
    first_left = True
    while True:
        fragment_pos_left -= 1
        current_donor_pos_left -= 1
        triplet_counter += 1

        if fragment_pos_left <= boundary_left:
            stop_left = nearest_boundaries[boundary_left]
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
                stop_left = 'mm'
                break

            mm_triplet += 1
            if mm_triplet > n_triplet:
                stop_left = 'mm'
                break

            if all(fragment_pos_left + i in mismatches_positions_left for i in range(1, n_contiguous + 2)):
                stop_left = 'mm'
                break

            mismatches_positions_left.append(fragment_pos_left)

        first_left = False
        fragment.sequence = f + fragment.sequence
        fragment.size += 1
        fragment.start = fragment_pos_left
        new_positions_left.append(fragment_pos_left)
        donor_positions_left.append(current_donor_pos_left)

    fragment.positions = new_positions_left[::-1] + fragment.positions
    fragment.donor_positions = donor_positions_left[::-1] + fragment.donor_positions
    fragment.mismatches_positions = mismatches_positions_left[::-1] + fragment.mismatches_positions

    check_for_overlaps(filament=filament, fragment=fragment)

    for donor in donors:
        if donor.is_matched(fragment):
            filament.records.homologous_matches_count += 1
            break

    fragment.edges = [stop_left, stop_right]
    filament.records.matches_count += 1
    filament.update(fragment, "add")


def dloop_formation(
        filament: Filament,
        fragment: Fragment,
        donors: List[Donor],
        dloop_mat: exp.DloopContacts
):
    """
    ####################################
    #####     D-LOOP FORMATION     #####
    ####################################
    """

    mega_dloops = []
    dloops_to_remove = []

    current_rad54 = fragment.end
    new_dloop = Dloop(filament.time)
    #  We create a new dloop from the fragment
    #  Actually, we just copy the fragment attributes to the new_dloop object
    #  Note that we can also create a new_dloop from two dloops, to give a "merged" dloop or "mega_dloop"
    new_dloop.create_from_fragment(fragment)

    for dloop in filament.dloops.values():
        adjacent = dloop.is_adjacent(new_dloop)
        if adjacent == 0:
            continue
        else:
            #   if the new_dloop as adjacent with an existing, we merge them into a "mega_dloop"
            #   and remove the old dloop from the filament.dloops dict
            mega_dloop = Dloop(filament.time)
            if adjacent == 1:
                #   if the new_dloop is located just after the current existing dloop (on the 3' end)
                mega_dloop.create_from_dloops(dloop1=dloop, dloop2=new_dloop)
            elif adjacent == 2:
                #  if the new_dloop is located just before the current existing dloop (on the 5' end)
                mega_dloop.create_from_dloops(dloop1=new_dloop, dloop2=dloop)

            #   We add the new mega_dloop to the list of mega_dloops to add later
            #   We add the old dloop now contained in the mega_dloop to the list of dloops to remove later
            mega_dloops.append(mega_dloop)
            dloops_to_remove.append(dloop)

    # If the two mega_dloops are overlapping on the position of the new_dloop object,
    # special case where the new_dloop is located just before an existing dloop (5' end)
    #  and thus form a 1st mega_dloop. But then, the new_dloop is also adjacent to another
    #  existing dloop (3' end) and thus forms a 2nd mega_dloop. The 1st and 2nd mega_dloops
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
                            if mega_dloops[i].start <= mega_dloops[j].start <= mega_dloops[i].end:
                                merged_mega_dloop.create_from_dloops(dloop1=mega_dloops[i], dloop2=mega_dloops[j])
                            elif mega_dloops[j].start <= mega_dloops[i].start <= mega_dloops[j].end:
                                merged_mega_dloop.create_from_dloops(dloop1=mega_dloops[j], dloop2=mega_dloops[i])

                            #   its like a mega_dloop of mega_dloops
                            mega_dloops_to_remove.append(mega_dloops[i])
                            mega_dloops_to_remove.append(mega_dloops[j])
                            mega_dloops.append(merged_mega_dloop)
        for dloop in mega_dloops_to_remove:
            #  it is necessary to remove 1 to the list of homologous_dloops_count when we merge two mega_dloops
            #  to not count the same dloop twice, and not bias the dloop average size at the end of the simulation
            for donor in donors:
                if donor.is_matched(new_dloop):
                    filament.records.homologous_dloops_count -= 1
            else:
                filament.records.dloops_count -= 1
            mega_dloops.remove(dloop)

    # if the list dloops_to_remove is not empty,
    # it means that the new_dloop is adjacent to at least one existing dloop
    if len(dloops_to_remove) > 0:
        #   we remove the dloop that have been merged into a mega_dloop
        for dloop in dloops_to_remove:
            filament.dloops.pop(dloop.end)
        filament.dloops.update({dloop.end: dloop for dloop in mega_dloops})

        for donor in donors:
            if donor.is_matched(new_dloop):
                filament.records.homologous_dloops_cum_size += new_dloop.size
    else:

        #   if the new_dloop is not adjacent to any existing dloop, we add it to the filament.dloops dict
        filament.dloops[current_rad54] = new_dloop
        #   Count the number of overall formed dloop
        filament.records.dloops_count += 1

        #   Count the number of formed dloop on the expected donor
        #   and record the first time a dloop is made with it
        for donor in donors:
            if donor.is_matched(new_dloop):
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

    #  update the dloop contact matrix (count and size of dloops)
    bins_to_idx = filament.contacts_bins['bins_to_idx']
    for dloop in filament.dloops.values():
        if dloop.creation_time == filament.time:
            dloop_bin_idx = bins_to_idx[dloop.donor_bin]
            dloop_mat.dloop_counter[filament.name][filament.cell, dloop_bin_idx] += 1
            dloop_mat.dloop_size[filament.name][dloop.donor_bin].append(dloop.size)

    filament.fragments.pop(fragment.uid)


def invasion(
        genome: Genome,
        filament: Filament,
        donors: List[Donor],
        dloop_mat: exp.DloopContacts,
        kon: float,
        n_triplet: int,
        n_contiguous: int,
):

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
    if fragment.edges[1] == "rad54":
        rad54_mask = fragment.positions[-filament.rad54_footprint:]
        rad54_inner_mismatches = [m for m in fragment.mismatches_positions if m in rad54_mask]
        if np.any(np.diff(rad54_inner_mismatches) <= filament.rad54_alpha):
            return
        go_dloop = True

    if not go_dloop:
        return
    else:
        dloop_formation(filament=filament, fragment=fragment, donors=donors, dloop_mat=dloop_mat)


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
    last_rad54 = filament.rad54_positions[-1, -1]
    if last_rad54 in dloops_keys and ke1 > 0:
        last_dloop = filament.dloops[last_rad54]
        yke1 = np.random.uniform(0, 1)
        if yke1 < ke1:
            filament.records.recombination_start_time = filament.time
            filament.records.recombination_filament_location = last_dloop.end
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
            filament.records.recombination_filament_location = chosen_dloop.end
            filament.records.recombination_donor_type = "homologous" if any(
                chosen_dloop.donor_bin in don.bins for don in donors) else "heterologous"

            filament.records.recombination_type = "internal"
            return True

    return False


""""
#####################################################################
#######            KOFF1 / FRAGMENT DISRUPTION                #######
#####################################################################
"""


def compute_koff1(koff: float, x: int) -> float:
    """
    Calculate a weighted koff1 value based on the number of homologies.

    Parameters
    ----------
    koff : float
        koff1 value.
    x : int
        Size of the current fragment.

    Returns
    -------
    float
        Weighted koff1 value according to the number of homologies.

    Notes
    ______
        Higher is the size and the number of homologies that composes the fragment
        Lower will be the koff1 probability
        According to Qi et al. Cell 2015
    """

    if x < 8:
        return 1
    elif x == 8:
        return koff
    elif x == 9:
        return koff / 2
    elif x <= 12:
        return koff / 4
    elif x <= 15:
        return koff / 8
    elif x <= 18:
        return koff / 16
    elif x <= 21:
        return koff / 32
    elif x <= 24:
        return koff / 64
    else:
        return koff / 128


def compute_koff2(koff: float, x: int) -> float:
    """
    Calculate a weighted koff1 value based on the size of the dloop.

    Parameters
    ----------
    koff : float
        koff1 value.
    x : int
        Size of the current fragment.

    Returns
    -------
    float
        Weighted koff1 value according to the number of homologies.

    Notes
    ______
        Higher is the size and the number of homologies that composes the fragment
        Lower will be the koff1 probability
        According to Qi et al. Cell 2015
    """

    if 9 <= x < 24:
        return koff
    elif 25 <= x < 48:
        return koff / 2
    elif 49 <= x < 96:
        return koff / 4
    elif 97 <= x < 152:
        return koff / 8
    elif 153 <= x < 256:
        return koff / 16
    elif 257 <= x < 352:
        return koff / 32
    else:
        return koff / 100


def fragment_disruption(filament: Filament, koff1: float):
    """
    Remove fragments and micro-homologies from a RAD51 object that have been
    disrupted based on the koff1 probability.

    Parameters
    ----------
    filament : Filament Object
        A filament object containing current filament identity, length,
        sequence, and micro-homologies.
    koff1 : float
        Basal dissociation probability for micro-homology and fragment.
    """

    if not filament.fragments:
        return
    elif len(filament.fragments) == 1:
        fragment = list(filament.fragments.values())[0]
    else:
        index = int(random.random() * len(filament.fragments))
        fragment = list(filament.fragments.values())[index]

    nb_homologies = fragment.size - len(fragment.mismatches_positions)
    weighted_koff1 = compute_koff1(koff=koff1, x=nb_homologies)

    # Draw at random a float between [0, 1[ with uniform low
    if random.random() < weighted_koff1:
        filament.records.koff1_disruptions_count += 1
        filament.records.koff1_disruptions_cum_size += fragment.size

        filament.update(fragment, "pop")


""""
#####################################################################
#######               KOFF2 / DLOOP DISRUPTION                #######
#####################################################################
"""


def dloop_disruption(filament: Filament, koff2: int | float):
    """
    Disrupt dloops in RAD51 and RAD54 objects based on the koff2 probability.

    Parameters
    ----------
    filament : Filament Object
        A filament object containing current filament identity, length,
        sequence, and micro-homologies.
    koff2 : int | float
        Basal dissociation probability for dloops.
    """

    if not filament.dloops:
        return
    elif len(filament.dloops) == 1:
        dloop = list(filament.dloops.values())[0]
    else:
        index = int(random.random() * len(filament.dloops))
        dloop = list(filament.dloops.values())[index]

    weighted_koff2 = compute_koff2(koff2, dloop.size)
    #   Draw at random a float between [0, 1[ with uniform low
    if random.random() < weighted_koff2:
        filament.records.koff2_disruptions_count += 1
        filament.records.koff2_disruptions_cum_size += filament.dloops[dloop.uid].size

        filament.update(dloop, "pop")
