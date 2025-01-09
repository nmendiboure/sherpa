"""
#################################################################################################
####### #######                                                                   ####### #######
#######                            SIMULATION CORE  METHODS                               #######
####### #######                                                                   ####### #######
#################################################################################################
"""

import random
import numpy as np

import genomatch.classes.filament as fl
import genomatch.classes.fragment as fg
import genomatch.classes.dloop as dl
import genomatch.classes.track as tr
import genomatch.classes.genome as gn
import genomatch.classes.donor as dn


def bind_rad51_on_filament(
        t: int,
        kon2: float,
        filament: fl.Filament,
        track: tr.SingleTrack
) -> None:

    if not filament.rpa_sites:
        return

    index = int(random.random() * len(filament.rpa_sites))
    if random.random() < kon2:
        filament.rpa_sites.pop(index)

    track.actions["success"][t] += 1
    return


def dloop_disruption(
        filament: fl.Filament,
        t: int,
        koff2: float,
        crosslink_d: int,
        track: tr.SingleTrack
) -> None:

    if not filament.dloops:
        return

    index: int = int(random.random() * len(filament.dloops))
    dloop: dl.Dloop = list(filament.dloops.values())[index]
    if random.random() < koff2:
        n = filament.ksize + 1
        s = 3
        adjusted_start_ = max(dloop.start - n - s, 0)
        adjusted_end_ = min(dloop.end + 1 + s, filament.n_kmer_sites)
        locked_rad51_sites = np.arange(adjusted_start_, adjusted_end_)

        # TRACK PART
        track.actions["success"][t] += 1
        track.actions["koff2"][t] += 1
        track.trajectories["n_dloops"][t] -= 1
        track.trajectories["n_bp_dloops"][t] -= dloop.size
        track.trajectories["n_bp_associated"][t] -= dloop.size
        if dloop.donor_name != "H":
            track.trajectories["n_bp_homologous"][t] -= dloop.size
            track.trajectories[f"{dloop.donor_name}_n_bp_associated"][t] -= dloop.size
            track.trajectories[f"{dloop.donor_name}_n_dloops"][t] -= 1
            track.trajectories[f"{dloop.donor_name}_n_bp_dloops"][t] -= dloop.size
            track.trajectories["n_bp_homologous_dloops"][t] -= dloop.size
            updated_dlc = track.trajectories[f"{dloop.donor_name}_n_bp_dloops"][t] / crosslink_d
            if updated_dlc < 1:
                track.trajectories[f"{dloop.donor_name}_DLC"][t] = updated_dlc
        else:
            track.trajectories["n_bp_heterologous"][t] -= dloop.size
            track.trajectories["n_bp_heterologous_dloops"][t] -= dloop.size

        filament.rpa_sites.append(locked_rad51_sites)
        filament.dloops.pop(dloop.uid)


def dloop_formation(
        filament: fl.Filament,
        fragment: fg.Fragment,
        roadblock: int,
        crosslink_d: int,
        t: int,
        track: tr.SingleTrack
) -> None:
    #  We create a new dloop from the fragment
    #  Actually, we just copy the fragment attributes to the new_dloop object
    #  Note that we can also create a new_dloop from two dloops,
    #  to give a "merged" dloop or "mega_dloop"

    roadblock_type = "rad54" if roadblock in filament.rad54_3_prime_array else "rdh54"
    new_dloop = dl.Dloop(
        start=roadblock,
        end=fragment.end,
        roadblock=roadblock_type,
        creation_time=t,
        d_chr=fragment.donor_chr,
        d_strand=fragment.donor_strand,
        d_end=fragment.donor_end,
        d_bin=fragment.donor_bin,
        d_name=fragment.donor_name
    )

    ##  Update filament occupancy
    #  add the new dloop to the filament
    filament.dloops[new_dloop.uid] = new_dloop

    #  TRACK PART
    track.actions["dloop"][t] += 1
    track.trajectories["n_dloops"][t] += 1
    track.trajectories["n_bp_associated"][t] += new_dloop.size
    if new_dloop.donor_name != "H":
        # Add dloop new information
        track.trajectories["n_homologous_dloops"][t] += 1
        track.trajectories["n_bp_homologous_dloops"][t] += new_dloop.size
        track.trajectories["n_bp_homologous"][t] += new_dloop.size
        track.trajectories[f"{new_dloop.donor_name}_n_bp_associated"][t] += new_dloop.size
        track.trajectories[f"{new_dloop.donor_name}_n_dloops"][t] += 1
        track.trajectories[f"{new_dloop.donor_name}_n_bp_dloops"][t] += new_dloop.size
        if track.trajectories[f"{new_dloop.donor_name}_DLC"][t] < 1:
            track.trajectories[f"{new_dloop.donor_name}_DLC"][t] += new_dloop.size / crosslink_d

    else:
        # Add dloop new information
        track.trajectories["n_heterologous_dloops"][t] += 1
        track.trajectories["n_bp_heterologous_dloops"][t] += new_dloop.size
        track.trajectories["n_bp_heterologous"][t] += new_dloop.size

    # remove all the fragments that have been
    # ditched by the dloop formation and Rad54 translocation
    # it contains the fragment that have moved itself into the dloop
    keys, vals = list(filament.fragments.keys()), list(filament.fragments.values())
    for f_uid, frag in zip(keys, vals):
        if roadblock < f_uid < new_dloop.end:
            filament.fragments.pop(f_uid)
            track.trajectories["n_fragments"][t] -= 1
            track.trajectories["n_bp_associated"][t] -= frag.size
            if frag.donor_name != "H":
                track.trajectories[f"{frag.donor_name}_n_bp_associated"][t] -= frag.size
                track.trajectories["n_bp_homologous"][t] -= frag.size
            else:
                track.trajectories["n_bp_heterologous"][t] -= frag.size

            if f_uid in filament.extending:
                filament.extending.remove(f_uid)


def extension(
        genome: gn.Genome,
        filament: fl.Filament,
        track: tr.SingleTrack,
        k_ext: float,
        t: int,
        crosslink_d: int,
        mm_rad51_every: int,
        mm_rad54: int
) -> None:

    if not filament.extending:
        return

    index: int = int(random.random() * len(filament.extending))
    fragment_starts: list[int] = list(filament.fragments.keys())
    fragment_id = filament.extending[index]
    fragment = filament.fragments[fragment_id]

    """
    -------------------------------------------------------------------------
    KMER ELONGATION
    -------------------------------------------------------------------------
    """

    rad54_5_prime: np.array = filament.rad54_5_prime_array
    rdh54_5_prime: np.array = filament.rdh54_5_prime_array
    prot54_3_prime: np.array = filament.prot54_3_prime_array

    while True:
        donor_chr: int = fragment.donor_chr
        donor_strand: int = fragment.donor_strand
        donor_chr_seq: str = genome.chr_sequences[donor_chr][donor_strand]

        # break if we can't extend the fragment anymore
        if fragment.edge != "":
            if fragment.edge == "rad54":
                rad54_index = np.where(prot54_3_prime == fragment.end)[0][0]
                if rad54_index > 0:
                    roadblock = prot54_3_prime[rad54_index - 1] + 1
                else:
                    roadblock = 0
                dloop_formation(
                    filament=filament,
                    fragment=fragment,
                    roadblock=roadblock,
                    t=t,
                    track=track,
                    crosslink_d=crosslink_d
                )
                break

            elif isinstance(fragment.edge, int):
                if fragment.edge in fragment_starts:
                    break
                else:
                    fragment.edge = ""

            else:
                filament.extending.remove(fragment.uid)
                break

        if random.random() >= k_ext:
            break

        track.actions["kext"][t] += 1

        """
        o-----------------------o
        3' SIDE EXTENSION (RIGHT)
        o-----------------------o
        """
        stop: str = ""

        triplet_counter: int = 0
        if fragment.size == filament.ksize:
            triplet_counter: int = fragment.size % 3

        recombinase: str = "rad51"

        # RAD51 extension
        if recombinase == "rad51":
            fragment_pos: int = fragment.end
            donor_pos: int = fragment.donor_end
            while triplet_counter < 3:
                fragment_pos += 1
                donor_pos += 1
                triplet_counter += 1

                if fragment_pos in fragment_starts:
                    stop = fragment_pos
                    break

                if fragment_pos in rdh54_5_prime:
                    stop = 'rdh54'
                    break

                if fragment_pos in rad54_5_prime:
                    recombinase = "rad54"
                    break

                if donor_pos >= len(donor_chr_seq):
                    stop = 'donor_end'
                    break

                if fragment_pos >= filament.size:
                    stop = 'filament_end'
                    break

                f = filament.sequence[fragment_pos]
                d = donor_chr_seq[donor_pos]
                if f != d:
                    if len(fragment.mismatches) == 0:
                        fragment.mismatches.append(fragment_pos)
                    else:
                        distance_mm = fragment_pos - fragment.mismatches[-1]
                        if distance_mm > mm_rad51_every:
                            fragment.mismatches.append(fragment_pos)
                        else:
                            stop = 'mismatch'
                            break

                fragment.sequence += f
                fragment.size += 1
                fragment.end = fragment_pos
                fragment.donor_end = donor_pos
                fragment.positions.append(fragment_pos)
                fragment.donor_positions.append(donor_pos)

                track.trajectories["n_bp_associated"][t] += 1
                if fragment.donor_name != "H":
                    track.trajectories[f"{fragment.donor_name}_n_bp_associated"][t] += 1
                    track.trajectories["n_bp_homologous"][t] += 1
                else:
                    track.trajectories["n_bp_heterologous"][t] += 1

            fragment.edge = stop


        # RAD54 extension
        if recombinase == "rad54":
            rad54_start = fragment.end + 1
            rad54_stop = rad54_start + filament.rad54_footprint - 1

            mm_counter: int = 0
            fragment_pos: int = fragment.end
            donor_pos: int = fragment.donor_end
            while True:
                fragment_pos += 1
                donor_pos += 1
                triplet_counter += 1

                if fragment_pos > rad54_stop:
                    stop = 'rad54'
                    break

                if donor_pos >= len(donor_chr_seq):
                    stop = 'donor_end'
                    break

                f = filament.sequence[fragment_pos]
                d = donor_chr_seq[donor_pos]
                if f != d:
                    mm_counter += 1
                    fragment.mismatches.append(fragment_pos)
                    if mm_counter > mm_rad54:
                        stop = 'mismatch'
                        break

                fragment.sequence += f
                fragment.size += 1
                fragment.end = fragment_pos
                fragment.donor_end = donor_pos
                fragment.positions.append(fragment_pos)
                fragment.donor_positions.append(donor_pos)

                track.trajectories["n_bp_associated"][t] += 1
                if fragment.donor_name != "H":
                    track.trajectories[f"{fragment.donor_name}_n_bp_associated"][t] += 1
                    track.trajectories["n_bp_homologous"][t] += 1
                else:
                    track.trajectories["n_bp_heterologous"][t] += 1

            fragment.edge = stop

    track.actions["success"][t] += 1


def fragment_disruption(
        filament: fl.Filament,
        t: int,
        koff1: float,
        track: tr.SingleTrack
) -> None:

    if not filament.fragments:
        return

    index: int = int(random.random() * len(filament.fragments))
    fragment = list(filament.fragments.values())[index]
    size: int = fragment.size
    adjusted_koff1: dict[int, float] = {
        8: 1,
        9: 1 * 2/3,
        10: 1 * 2/3,
        11: 1 * 2/3,
        12: 1 * 1/2,
        13: 1 * 1/2,
        14: 1 * 1/2,
        15: 1 * 1/3,
        16: 1 * 1/3,
        17: 1 * 1/3,
        18: 1 * 1/4,
        19: 1 * 1/4,
        20: 1 * 1/4
    }
    koff1: float = koff1 * adjusted_koff1.get(size, koff1) if size < 21 else koff1 * 1/6
    if random.random() < koff1:

        # TRACK PART
        track.actions["success"][t] += 1
        track.actions["koff1"][t] += 1
        track.trajectories["n_fragments"][t] -= 1
        track.trajectories["n_bp_associated"][t] -= fragment.size
        if fragment.donor_name != "H":
            track.trajectories[f"{fragment.donor_name}_n_bp_associated"][t] -= fragment.size
            track.trajectories["n_bp_homologous"][t] -= fragment.size
        else:
            track.trajectories["n_bp_heterologous"][t] -= fragment.size

        filament.fragments.pop(fragment.uid)
        if fragment.uid in filament.extending:
            filament.extending.remove(fragment.uid)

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


    # /* DEPRECATED */
    # choose a kmer (on the filament)
    # index: int = int(random.random() * open_sites.size)
    # match: int = open_sites[index]
    #
    # if random.random() >= filament.kmers_x_hic_proba[match]:
    #     return
    # kmer: str = filament.kmers_list[match]

    # choose which kmer to use
    kmers_weights = filament.kmers_x_hic_proba[open_sites]
    kmers_cumu_weights = np.cumsum(kmers_weights)
    x1 = random.random() * kmers_cumu_weights[-1]
    idx = np.searchsorted(kmers_cumu_weights, x1, side='right')
    idx = min(int(idx), len(open_sites) - 1)
    match = open_sites[idx]
    kmer = filament.kmers_list[match]

    # choose the donor site (which bin/loci)
    bins_names: list[str] = genome.bins_names
    bins_cumu_weights = filament.kmers_x_hic_cumu_matrix
    x2 = random.random() * bins_cumu_weights[match, :][-1]
    bin_idx = np.searchsorted(bins_cumu_weights[match, :], x2, side='right')
    bin_idx = min(int(bin_idx), len(bins_names) - 1)
    bin_ = bins_names[bin_idx]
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

    for donor in donors:
        if donor.is_matched(fragment):
            fragment.donor_name = donor.name

    # TRACK PART
    track.actions["success"][t] += 1
    track.actions["kon1"][t] += 1
    track.trajectories["n_fragments"][t] += 1
    track.trajectories["n_bp_associated"][t] += fragment.size

    if fragment.donor_name != "H":
        track.trajectories[f"{fragment.donor_name}_n_bp_associated"][t] += fragment.size
        track.trajectories["n_bp_homologous"][t] += fragment.size
    else:
        track.trajectories["n_bp_heterologous"][t] += fragment.size


    filament.fragments[fragment.uid] = fragment
    filament.extending.append(fragment.uid)


def recombine(
        filament: fl.Filament,
        donors: list[dn.Donor],
        t: int,
        kre: float,
        track: tr.SingleTrack
) -> bool:
    """
    Determine the probability of starting an extension based on the given
    probability kre and the properties of fl.Filament object.
    """

    if not filament.dloops or kre == 0:
        return False

    rr = int(random.random() * len(filament.dloops))
    key = list(filament.dloops.keys())[rr]
    dloop = filament.dloops[key]

    recombination_type = "terminal" if dloop.end == filament.size - 1 else "internal"
    if random.random() < kre:
        for donor in donors:
            if donor.is_matched(dloop):
                track.recombination_donor = donor.name
                break
        else:
            track.recombination_donor = "heterologous"

        track.actions["success"][t] += 1
        track.t_recombination = t
        track.recombination_location = recombination_type
        return True
    return False


def resection(
        n_timepoints: int,
        tot_time_h: int,
        filament_size: int,
        exo1_speed_bph: int
) -> int:
    """
    Determine the timepoint at which the resection process ends.

    In D-loop capture (DLC) we start at timepoint 0h and capture at 2h and 4h (somtimes 6h).
    At t=0h the filament undergoes first the DSB induction (~1/4h) and then the resection process by
    the Exo1 enzyme. The resection process is known to be 4 kb/hour
    but maybe faster or slower depending on the cells (stochastics).

    That is why we use a normal distribution to simulate the resection process.
    The simulation of homology search will actually start at the end of the resection process.
    """

    # 1. Calculate 1 hour in timepoints
    # 2. Calculate the speed of the Exo1 enzyme in timepoints
    # 3. Calculate the timepoints needed for the resection process of the filament
    # 4. Simulate the end of the resection process using a normal distribution, with
    #   sigma being 1/4 h for the DSB induction.
    one_hour_timepoints = n_timepoints / tot_time_h
    exo1_speed_timepoints = exo1_speed_bph / one_hour_timepoints
    resection_timepoints = int(filament_size / exo1_speed_timepoints)

    mu = resection_timepoints
    sigma = 1/4 * one_hour_timepoints
    resection_end = abs(int(np.random.normal(mu, sigma)))
    if resection_end > n_timepoints:
        resection_end = n_timepoints
    return resection_end



def update_records(
        t: int,
        genome: gn.Genome,
        filament: fl.Filament,
        track: tr.SingleTrack,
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

    bins_to_idx: dict[str, int] = genome.bins_to_idx
    occupancy_mapping: dict[tuple, int] = {(False, False): 1, (True, False): 2, (False, True): 3, (True, True): 4}


    #   For each fragment, compute binding state and update occupancy state
    for fragment in filament.fragments.values():
        occupancy_key: tuple[bool, bool] = (fragment.donor_name != "H", False)
        filament.occupancy.mat[t, fragment.positions] = occupancy_mapping[occupancy_key]
        fragment_bin_idx: int = bins_to_idx[f"{fragment.donor_chr}:{fragment.donor_bin}"]
        track.bins_contacts["all"][t][fragment_bin_idx] += fragment.size

    #   For each dloop (zipped fragment)
    for dloop in filament.dloops.values():
        occupancy_key: tuple[bool, bool] = (dloop.donor_name != "H", True)
        filament.occupancy.mat[t, dloop.positions] = occupancy_mapping[occupancy_key]
        dloop_bin_idx = bins_to_idx[f"{dloop.donor_chr}:{dloop.donor_bin}"]
        track.bins_contacts["dloops"][t][dloop_bin_idx] += dloop.size
        track.bins_contacts["all"][t][dloop_bin_idx] += dloop.size