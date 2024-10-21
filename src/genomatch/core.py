"""
#################################################################################################
####### #######                                                                   ####### #######
#######                            SIMULATION CORE  METHODS                               #######
####### #######                                                                   ####### #######
#################################################################################################
"""


import random
import bisect
import numpy as np
from collections import defaultdict

from numpy.distutils.system_info import triplet

import genomatch.classes.filament as fl
import genomatch.classes.fragment as fg
import genomatch.classes.dloop as dl
import genomatch.classes.track as tr
import genomatch.classes.genome as gn
import genomatch.classes.donor as dn
import genomatch.common.utils as ut


def bind_rad51_on_filament(kon2: float, filament: fl.Filament) -> None:
    if not filament.rpa_sites:
        return

    index = int(random.random() * len(filament.rpa_sites))
    if random.random() < kon2:
        filament.rpa_sites.pop(index)
    return


def check_for_overlaps(filament: fl.Filament, fragment: fg.Fragment) -> None:
    """

    """
    """
    -------------------------------------------------------------------------
    CHECK FOR OVERLAPS
    -------------------------------------------------------------------------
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
        filament.fragments.pop(frag.uid)


def dloop_disruption(filament: fl.Filament, koff2: float, track: tr.SingleTrack) -> None:
    if not filament.dloops:
        return

    index: int = int(random.random() * len(filament.dloops))
    dloop: dl.Dloop = list(filament.dloops.values())[index]
    if random.random() < koff2:
        adjusted_start_ = max(dloop.start - filament.ksize + 1, 0)
        adjusted_end_ = min(dloop.end + filament.ksize, filament.n_sites)
        locked_rad51_sites = np.arange(adjusted_start_, adjusted_end_)

        filament.rpa_sites.append(locked_rad51_sites)
        filament.dloops.pop(dloop.uid)
        track.record["koff2_disruptions_count"] += 1


def dloop_formation(
        filament: fl.Filament,
        fragment: fg.Fragment,
        donors: list[dn.Donor],
        t: int,
        track: tr.SingleTrack
) -> None:
    #  We create a new dloop from the fragment
    #  Actually, we just copy the fragment attributes to the new_dloop object
    #  Note that we can also create a new_dloop from two dloops,
    #  to give a "merged" dloop or "mega_dloop"

    new_dloop = dl.Dloop.from_fragment(fragment, t)

    # recording dloop information
    for donor in donors:
        if donor.is_matched(new_dloop):
            track.record["dloops_homologous_count"] += 1
            track.record["dloops_homologous_average_size"] += new_dloop.size

        if track.record["1st_dloop_homologous_timepoint"] == -1:
            track.record["1st_dloop_homologous_timepoint"] = t
        break

    # Here, the else after the for loop is executed only if the for loop ended normally
    else:
        track.record["dloops_heterologous_average_size"] += new_dloop.size

    #   and record the first time a dloop is made
    if track.record["1st_dloop_timepoint"] == -1:
        track.record["1st_dloop_timepoint"] = t

    track.record["dloops_count"] += 1

    #  update filament occupancy
    filament.fragments.pop(fragment.uid)
    filament.dloops[new_dloop.uid] = new_dloop




def extension(
        genome: gn.Genome,
        filament: fl.Filament,
        donors: list[dn.Donor],
        track: tr.SingleTrack,
        k_ext: float,
        mm_rad51: int,
        mm_rad54: int
) -> None:

    index: int = int(random.random() * len(filament.candidates))
    fragment_id = filament.candidates[index]
    fragment = filament.fragments[fragment_id]

    """
    -------------------------------------------------------------------------
    KMER ELONGATION
    -------------------------------------------------------------------------
    """

    invaded_positions: set[int] = filament.get_zipped_nts()
    rad54_array: np.array = filament.rad54_array
    rdh54_array: np.array = filament.rdh54_array
    prot54_array: np.array = filament.prot54_array

    closest_stop_idx: dict[str, int] = {}
    if len(prot54_array):
        closest_stop_idx['5'] = ut.find_closest_lower(array=prot54_array, value=fragment.uid)
        closest_stop_idx['3'] = ut.find_closest_upper(array=prot54_array, value=fragment.uid)
    else:
        closest_stop_idx['5'] = 0
        closest_stop_idx['3'] = filament.size - 1

    if closest_stop_idx['5'] == 0 and closest_stop_idx['5'] not in rad54_array:
        closest_stop_idx['5'] = -1

    closest_stop_type: dict[str, str] = {}
    if closest_stop_idx['5'] in rad54_array:
        closest_stop_type['5'] = 'rad54'
    elif closest_stop_idx['5'] in rdh54_array:
        closest_stop_type['5'] = 'rdh54'
    else:
        closest_stop_type['5'] = '0'

    if closest_stop_idx['3'] in rad54_array:
        closest_stop_type['3'] = 'rad54'
    elif closest_stop_idx['3'] in rdh54_array:
        closest_stop_type['3'] = 'rdh54'
    else:
        closest_stop_type['3'] = 'filament_end'

    donor_chr: int = fragment.donor_chr
    donor_strand: int = fragment.donor_strand
    donor_start: int = fragment.donor_start
    donor_chr_seq: str = genome.chr_sequences[donor_chr][donor_strand]

    extend: bool = True
    while extend:
        extend = random.random() < k_ext
        if not extend:
            break

        side = '3' if random.random() < 0.5 else '5'

        if fragment.edge3prime != "" and fragment.edge5prime != "":
            # Cannot extend the fragment anymore
            return

        if side == '3':
            if fragment.edge3prime == 'dloop' and (fragment.end + 1) not in invaded_positions:
                # Keep 'side' as '3'
                pass
            else:
                side = '5'
        elif side == '5' and fragment.edge5prime != "":
            side = '3'

        """
        o-----------------------o
        3' SIDE EXTENSION (RIGHT)
        o-----------------------o
        """
        if side == '3':
            stop_3_prime: str = ""
            if fragment.size % 3 != 0:
                triplet_counter: int = fragment.size % 3
            else:
                triplet_counter = 0

            recombinase: str = "rad51"
            if fragment.end + 1 in rad54_array:
                recombinase = "rad54"

            """
            o-----------------------o
            RAD54 FOOTPRINT EXTENSION
            o-----------------------o
            """
            # todo: implement the rad54 extension
            # similar but different to rad51 extension
            if recombinase == "rad54":
                rad54_3_prime_pos = closest_stop_idx['3']
                while True:
                    pass


            """
            o-----------------------o
            RAD51 TRIPLET EXTENSION
            o-----------------------o
            """
            if recombinase == "rad51":
                mm_triplet: int = 0
                fragment_3_prime_pos: int = fragment.end
                donor_3_prime_pos: int = donor_start + fragment.size - 1
                while triplet_counter < 3:
                    fragment_3_prime_pos += 1
                    donor_3_prime_pos += 1
                    triplet_counter += 1

                    if fragment_3_prime_pos in invaded_positions:
                        stop_3_prime = 'dloop'
                        break
                    if donor_3_prime_pos >= len(donor_chr_seq):
                        stop_3_prime = 'donor_end'
                        break

                    f = filament.sequence[fragment_3_prime_pos]
                    d = donor_chr_seq[donor_3_prime_pos]
                    if f != d:

                        mm_triplet += 1
                        if mm_triplet > mm_rad51:
                            stop_3_prime = 'mismatch'
                            break

                        fragment.mismatches.add(fragment_3_prime_pos)

                    fragment.sequence += f
                    fragment.size += 1
                    fragment.end = fragment_3_prime_pos
                    fragment.positions.append(fragment_3_prime_pos)
                    fragment.donor_positions.append(donor_3_prime_pos)

                fragment.edge3prime = stop_3_prime



        """
        o-----------------------o
        5' SIDE EXTENSION (LEFT)
        o-----------------------o
        """
        if side == '5':
            stop_5_prime: str = ""
            if fragment.size % 3 != 0:
                triplet_counter: int = fragment.size % 3
            else:
                triplet_counter = 0

            mm_triplet: int = 0
            fragment_5_prime_pos = fragment.start
            new_positions_5_prime: list = []
            donor_5_prime_pos = donor_start
            donor_positions_5_prime: list = []
            while triplet_counter < 3:
                fragment_5_prime_pos -= 1
                donor_5_prime_pos -= 1
                triplet_counter += 1

                if fragment_5_prime_pos <= closest_stop_idx['5']:
                    stop_5_prime = closest_stop_type['5']
                    break
                if donor_5_prime_pos <= -1:
                    stop_5_prime = 'donor_0'
                    break

                f = filament.sequence[fragment_5_prime_pos]
                d = donor_chr_seq[donor_5_prime_pos]
                if f != d:

                    mm_triplet += 1
                    if mm_triplet > mm_rad51:
                        stop_5_prime = 'mismatch'
                        break

                    fragment.mismatches.add(fragment_5_prime_pos)

                fragment.sequence = f + fragment.sequence
                fragment.size += 1
                fragment.start = fragment_5_prime_pos
                new_positions_5_prime.append(fragment_5_prime_pos)
                donor_positions_5_prime.append(donor_5_prime_pos)

            fragment.edge5prime = stop_5_prime
            fragment.positions = new_positions_5_prime[::-1] + fragment.positions
            fragment.donor_positions = donor_positions_5_prime[::-1] + fragment.donor_positions

        check_for_overlaps(filament=filament, fragment=fragment)





def extension_old(
     genome: gn.Genome,
     filament: fl.Filament,
     fragment: fg.Fragment,
     donors: list[dn.Donor],
     track: tr.SingleTrack,
     mm_rad51: int
) -> None:
    """

    """
    """
    -------------------------------------------------------------------------
    KMER ELONGATION
    -------------------------------------------------------------------------
    """
    invaded_positions: np.array = filament.get_zipped_nts()
    rad54_array: np.array = filament.rad54_array
    rdh54_array: np.array = filament.rdh54_array
    prot54_array: np.array = filament.prot54_array

    closest_stop_idx: dict[str, int] = {}
    if len(prot54_array):
        closest_stop_idx['5'] = ut.find_closest_lower(array=prot54_array, value=fragment.uid)
        closest_stop_idx['3'] = ut.find_closest_upper(array=prot54_array, value=fragment.uid)
    else:
        closest_stop_idx['5'] = 0
        closest_stop_idx['3'] = filament.size - 1

    if closest_stop_idx['5'] == 0 and closest_stop_idx['5'] not in rad54_array:
        closest_stop_idx['5'] = -1

    closest_stop_type: dict[str, str] = {}
    if closest_stop_idx['5'] in rad54_array:
        closest_stop_type['5'] = 'rad54'
    elif closest_stop_idx['5'] in rdh54_array:
        closest_stop_type['5'] = 'rdh54'
    else:
        closest_stop_type['5'] = '0'

    if closest_stop_idx['3'] in rad54_array:
        closest_stop_type['3'] = 'rad54'
    elif closest_stop_idx['3'] in rdh54_array:
        closest_stop_type['3'] = 'rdh54'
    else:
        closest_stop_type['3'] = 'filament_end'

    donor_chr: int = fragment.donor_chr
    donor_strand: int = fragment.donor_strand
    donor_start: int = fragment.donor_start
    donor_chr_seq: str = genome.chr_sequences[donor_chr][donor_strand]

    """
    -------------------------------------------------------------------------
    RIGHT SIDE EXTENSION  (3') 
    -------------------------------------------------------------------------
    """
    
    # determine the unfinished triplet (rad51 works in triplets)
    # native length of micro homology is 8, which is not a multiple of 3
    # therefore, we need to determine the unfinished triplet
    # 1/2 chance of being 5' or 3'
    unfinished_triplet: str = '5' if random.random() < 0.5 else '3'
    
    mm_triplet: int = 0
    fragment_3_prime_pos: int = fragment.end
    donor_3_prime_pos: int = donor_start + fragment.size - 1

    triplet_counter: int = 2 if unfinished_triplet == '3' else 0
    while True:
        fragment_3_prime_pos += 1
        donor_3_prime_pos += 1
        triplet_counter += 1

        if fragment_3_prime_pos > closest_stop_idx['3']:
            stop_3_prime = closest_stop_type['3']
            break
        if fragment_3_prime_pos in invaded_positions:
            stop_3_prime = 'dloop'
            break
        if donor_3_prime_pos >= len(donor_chr_seq):
            stop_3_prime = 'donor_end'
            break

        if triplet_counter % 3 == 0:
            mm_triplet = 0

        f = filament.sequence[fragment_3_prime_pos]
        d = donor_chr_seq[donor_3_prime_pos]
        if f != d:

            mm_triplet += 1
            if mm_triplet > mm_rad51:
                stop_3_prime = 'mismatch'
                break

            fragment.mismatches.add(fragment_3_prime_pos)

        fragment.sequence += f
        fragment.size += 1
        fragment.end = fragment_3_prime_pos
        fragment.positions.append(fragment_3_prime_pos)
        fragment.donor_positions.append(donor_3_prime_pos)

    """
    -------------------------------------------------------------------------
     LEFT SIDE EXTENSION (5') 
    -------------------------------------------------------------------------
    """

    mm_triplet = 0
    fragment_5_prime_pos = fragment.start
    new_positions_5_prime: list = []
    donor_5_prime_pos = donor_start
    donor_positions_5_prime: list = []

    triplet_counter = 2 if unfinished_triplet == '5' else 0
    while True:
        fragment_5_prime_pos -= 1
        donor_5_prime_pos -= 1
        triplet_counter += 1

        if fragment_5_prime_pos <= closest_stop_idx['5']:
            stop_5_prime = closest_stop_type['5']
            break
        if donor_5_prime_pos <= -1:
            stop_5_prime = 'donor_0'
            break

        if triplet_counter % 3 == 0:
            mm_triplet = 0

        f = filament.sequence[fragment_5_prime_pos]
        d = donor_chr_seq[donor_5_prime_pos]
        if f != d:

            mm_triplet += 1
            if mm_triplet > mm_rad51:
                stop_5_prime = 'mismatch'
                break

            fragment.mismatches.add(fragment_5_prime_pos)

        fragment.sequence = f + fragment.sequence
        fragment.size += 1
        fragment.start = fragment_5_prime_pos
        new_positions_5_prime.append(fragment_5_prime_pos)
        donor_positions_5_prime.append(donor_5_prime_pos)

    fragment.positions = new_positions_5_prime[::-1] + fragment.positions
    fragment.donor_positions = donor_positions_5_prime[::-1] + fragment.donor_positions

    """
    -------------------------------------------------------------------------
    FINISHING THE EXTENSION
    -------------------------------------------------------------------------
    """

    check_for_overlaps(filament=filament, fragment=fragment)

    for donor in donors:
        if donor.is_matched(fragment):
            track.record["associations_homologous_count"] += 1
            break

    fragment.edge3prime = stop_3_prime
    fragment.edge5prime = stop_5_prime
    track.record["associations_count"] += 1

    filament.fragments[fragment.uid] = fragment


def fragment_disruption(filament: fl.Filament, koff1: float, track: tr.SingleTrack) -> None:
    if not filament.fragments:
        return

    index: int = int(random.random() * len(filament.fragments))
    fragment = list(filament.fragments.values())[index]
    size: int = fragment.size
    adjusted_koff1: dict[int, float] = {
        8: 1,
        9: 1 / 2,
        10: 1 / 2,
        11: 1 / 2,
        12: 1 / 4,
        13: 1 / 4,
        14: 1 / 4,
        15: 1 / 8,
        16: 1 / 8,
        17: 1 / 8
    }
    koff1: float = koff1 * adjusted_koff1.get(size, koff1) if koff1 < 18 else koff1 / 16
    if random.random() < koff1:
        filament.fragments.pop(fragment.uid)
        track.record["koff1_disruptions_count"] += 1


def homology_percentage(filament: fl.Filament, homologies: int, t: int, track: tr.SingleTrack) -> None:
    """
    Calculate and record the percentage of homologies at different levels.
    """
    homology_percentage = (homologies / filament.size) * 100

    if homology_percentage >= 10:
        if track.record["10%_homologous_timepoint"] == -1:
            track.record["10%_homologous_timepoint"] = t

            if homology_percentage >= 25:
                if track.record["25%_homologous_timepoint"] == -1:
                    track.record["25%_homologous_timepoint"] = t

                if homology_percentage >= 50:
                    if track.record["50%_homologous_timepoint"] == -1:
                        track.record["50%_homologous_timepoint"] = t


def invasion(
        genome: gn.Genome,
        filament: fl.Filament,
        donors: list[dn.Donor],
        time: int,
        kon: float,
        mm_rad51: int,
        track: tr.SingleTrack
) -> None:
    """
    """
    fragment = kmer_sampling(genome=genome, filament=filament, t=time, kon=kon)
    if not fragment:
        return

    extension_old(
        genome=genome,
        filament=filament,
        fragment=fragment,
        track=track,
        donors=donors,
        mm_rad51=mm_rad51
    )

    go_dloop = False
    if fragment.edge3prime == "rad54":
        rad54_mask = fragment.positions[-filament.rad54_footprint:]
        rad54_inner_mismatches = [m for m in fragment.mismatches if m in rad54_mask]
        if len(rad54_inner_mismatches) <= filament.mm_rad54:
            return
        go_dloop = True

    if not go_dloop:
        return
    else:
        dloop_formation(
            filament=filament,
            fragment=fragment,
            donors=donors,
            t=time,
            track=track
        )


def kmer_sampling(
        genome: gn.Genome,
        filament: fl.Filament,
        t: int,
        kon: float,
        donors: list[dn.Donor],
        track: tr.SingleTrack
) -> None:
    """

    """
    """
    -------------------------------------------------------------------------
    GENOME WIDE SEARCH KMER SEEDING 
    -------------------------------------------------------------------------
    """

    if random.random() >= kon:
        return

    open_sites: np.array = filament.get_open_sites()
    if open_sites.size == 0:
        return

    # o-----------------o
    # Deprecated method
    # index: int = int(random.random() * open_sites.size)
    # match: int = open_sites[index]
    #
    # if random.random() >= filament.kmers_x_hic_proba[match]:
    #     return
    #
    # kmer: str = filament.kmers_list[match]

    # choose which kmer to use
    kmers_weights = filament.kmers_x_hic_proba[open_sites]
    kmers_cumu_weights = np.cumsum(kmers_weights)
    x1 = random.random() * kmers_cumu_weights[-1]
    match = open_sites[bisect.bisect(kmers_cumu_weights, x1)]
    kmer = filament.kmers_list[match]

    # choose the donor site (which bin/loci)
    bins_names: list[str] = genome.bins_names
    bins_cumu_weights = filament.kmers_x_hic_cumu_matrix
    x2 = random.random() * bins_cumu_weights[match, :][-1]
    bin_: str = bins_names[bisect.bisect(bins_cumu_weights[match, :], x2)]
    donor_chr = int(bin_.split(":")[0])
    donor_bin = int(bin_.split(":")[1])
    donor_strand, donor_start = filament.get_kmer_locus(kmer, chr_id=donor_chr, bin_id=donor_bin)

    fragment = fg.Fragment(uid=match, sequence=kmer)
    fragment.creation_time = t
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

    # update associations count (and homologous ones)
    for donor in donors:
        if donor.is_matched(fragment):
            track.record["associations_homologous_count"] += 1
            break
    track.record["associations_count"] += 1

    # add the fragment to the filament
    filament.fragments[fragment.uid] = fragment
    filament.candidates.append(fragment.uid)



def recombine(
        filament: fl.Filament,
        donors: list[dn.Donor],
        t: int,
        kre1: float,
        kre2: float,
        track: tr.SingleTrack) -> bool:
    """
    Determine the probability of starting an extension based on the given
    probabilities (kre1, kre2) and the properties of fl.Filament object.
    """

    if not filament.dloops or (kre1 == kre2 == 0.):
        return False

    key = random.choice(list(filament.dloops.keys()))
    dloop = filament.dloops[key]

    recombination_type = "terminal" if dloop.end == filament.size - 1 else "internal"
    ke = kre1 if recombination_type == "terminal" else kre2

    if random.random() < ke:
        for donor in donors:
            if donor.is_matched(dloop):
                track.record["recombination_donor"] = donor.name
                break
        else:
            track.record["recombination_donor"] = "heterologous"

        track.record["recombination_trigger_timepoint"] = t
        track.record["recombination_location"] = recombination_type
        return True

    return False


def update_records(
        t: int,
        genome: gn.Genome,
        filament: fl.Filament,
        donors: list[dn.Donor],
        track: tr.SingleTrack,
        crosslink_density: int = 500
) -> None:
    """
    Update the filament occupancy state and contact matrices based on the current state
    of fragments and D-loops. Count the number of contacts in every genome bins.
    Calculate the number of bound, heterologous, and homologous nucleotides.
    This involves updating the binding states of proteins
    and fragments and updating the contacts between proteins and fragments.

    Parameters

    Notes
    -----
    Get the state of the filament for each nucleotide to see the dynamic along timepoints:
        0 : free site
        1 : heterologous but not invaded (no dloop at this point)
        2 : homologous but not invade
        3 : heterologous and invaded
        4 : homologous and invaded
    """

    cross_linking: int = crosslink_density
    bins_to_idx: dict[str, int] = genome.bins_to_idx
    occupancy_mapping: dict[tuple[bool, bool], int] = {
        (False, False): 1, (True, False): 2, (False, True): 3, (True, True): 4}

    # Use default dict with int as the default value type
    prob_detect: dict = defaultdict(int)

    #   For each fragment, compute binding state and update occupancy state
    for fragment in filament.fragments.values():
        is_homologous = False
        for donor in donors:
            if donor.is_matched(fragment):
                is_homologous = True
                break

        occupancy_key: tuple[bool, bool] = (is_homologous, False)
        filament.occupancy.mat[t, fragment.positions] = occupancy_mapping[occupancy_key]
        fragment_bin_idx: int = bins_to_idx[f"{fragment.donor_chr}:{fragment.donor_bin}"]
        track.bins_contacts[t][fragment_bin_idx] += fragment.size

    #   For each dloop (zipped fragment)
    for dloop in filament.dloops.values():
        is_homologous = False
        for donor in donors:
            if donor.is_matched(dloop):
                is_homologous = True
                prob_detect[donor.name] += dloop.size / cross_linking
                break

        occupancy_key: tuple[bool, bool] = (is_homologous, True)
        filament.occupancy.mat[t, dloop.positions] = occupancy_mapping[occupancy_key]
        dloop_bin_idx = bins_to_idx[f"{dloop.donor_chr}:{dloop.donor_bin}"]
        track.bins_contacts_dloops_only[t][dloop_bin_idx] += dloop.size
        track.bins_contacts[t][dloop_bin_idx] += dloop.size

    for ii_d, (donor, prob) in enumerate(prob_detect.items()):
        prob = 1 if prob > 1 else prob
        track.donors_dloops[ii_d][t] += prob

    # Update the binding timeseries
    n_heterologies = np.sum(np.logical_or(filament.occupancy.mat[t] == 1, filament.occupancy.mat[t] == 3))
    n_homologies = np.sum(np.logical_or(filament.occupancy.mat[t] == 2, filament.occupancy.mat[t] == 4))
    n_associations = n_heterologies + n_homologies

    track.heterologies[t] = n_heterologies
    track.homologies[t] = n_homologies
    track.associations[t] = n_associations

    homology_percentage(filament, n_homologies, t, track=track)
