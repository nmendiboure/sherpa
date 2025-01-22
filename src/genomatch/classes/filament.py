import math
import time
import random
import numpy as np
from itertools import product
import plotly.graph_objs as go
from numpy.lib.npyio import NpzFile

import genomatch.classes.dloop as dl
import genomatch.classes.donor as dn
import genomatch.classes.track as tr
import genomatch.classes.genome as gn
import genomatch.classes.fragment as fg

DEFAULT_SEQUENCE = "CHANGE-ME-NOW!"
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
RAD51_SIZE_NT = 3

class Filament(object):

    @classmethod
    def default(cls):
        return cls(name="default", sequence=DEFAULT_SEQUENCE, ksize=8)

    def __init__(self, name: str, sequence: str, ksize: int):

        self.name: str = name
        self.sequence: str = sequence.lower()
        self.size: int = len(sequence)
        self.sites = np.arange(self.size, dtype=np.uint16)
        self.ksize: int = ksize
        self.kmer_spacing: int = RAD51_SIZE_NT - self.ksize % RAD51_SIZE_NT
        self.n_kmer_sites = self.size - ksize + 1
        self.kmer_sites: np.array(int) = np.arange(self.n_kmer_sites, dtype=np.uint16)

        self._open_sites_mask: np.array(bool) = np.zeros(self.n_kmer_sites, dtype=np.bool)
        self._open_sites: np.array(int) = np.arange(self.n_kmer_sites, dtype=np.uint16)

        self.current_bin_id: int = 0
        self.location_type: str = "proximal"

        self.kmers_index: dict[str, np.array] = {}
        self.kmers_list: list[str] = [str.lower(self.sequence[i: i + self.ksize]) for i in range(self.n_kmer_sites)]
        self.kmers_tot_occ: np.array(int) = np.zeros(self.n_kmer_sites, dtype=np.uint32)
        self.kmers_occ_freq_matrix: np.ndarray = np.array([], dtype=np.float64)

        # These attributes will change every time a
        # new locus will be randomly reached by the filament
        self.kmers_x_hic_matrix: np.ndarray = np.array([], dtype=np.float64)
        self.kmers_x_hic_cumu_matrix = np.array([], dtype=np.float64)
        self.kmers_x_hic_proba: np.array(float) = np.zeros(self.size, dtype=np.bool)

        self.fragments: dict[int: fg.Fragment] = {}
        self.dloops: dict[int: dl.Dloop] = {}
        self.extending: list[int] = []

        self.nb_rad54: int = 0
        self.nb_rdh54: int = 0
        self.rad54_footprint: int = 0
        self.mm_rad54: int = 0

        self.rpa_sites: list[np.array] = []
        self.prot54_locked_sites: np.array(int) = np.array([], dtype=np.uint16)
        self.prot54_matrix: np.ndarray = np.array([], dtype=np.uint16)
        self.rad54_matrix: np.ndarray = np.array([], dtype=np.uint16)
        self.rdh54_matrix: np.ndarray = np.array([], dtype=np.uint16)
        self.prot54_3_prime_array: np.array(int) = np.array([], dtype=np.uint16)
        self.prot54_5_prime_array: np.array(int) = np.array([], dtype=np.uint16)
        self.rad54_3_prime_array: np.array(int) = np.array([], dtype=np.uint16)
        self.rad54_5_prime_array: np.array(int) = np.array([], dtype=np.uint16)
        self.rdh54_3_prime_array: np.array(int) = np.array([], dtype=np.uint16)
        self.rdh54_5_prime_array: np.array(int) = np.array([], dtype=np.uint16)

        self.occupancy: tr.Occupancy = tr.Occupancy.default()

    def _check_rad54_footprint(self):
        """
        Check if RAD54 footprint is less than or equal to RAD54 alpha.
        If the footprint is zero, it's set to 1. If the footprint is less than or equal to alpha,
        alpha is set to 1. This function helps maintain the stability of the filament.
        """
        if self.rad54_footprint == 0:
            self.rad54_footprint = 1
        if self.rad54_footprint <= self.mm_rad54:
            self.mm_rad54 = self.rad54_footprint - 1

    def _place_prot54(self):
        """
        Randomly place RAD54 and RDH54 proteins on the filament.

        This function randomly places RAD54 and RDH54 proteins across the filament,
        ensuring that they do not overlap and that a RAD54 protein is always at the 3' end.
        The proteins are represented by their positions on the filament.

        The function also sets the protein-occupied positions in `_proteins_locked_sites` attribute
        by considering the size of the proteins, in order to prevent overlapping of other proteins and D-loops.

        If the method fails to place all proteins on the filament within a given time limit,
        it places as many as it can and updates the attributes accordingly.        """

        # Force placement of a RAD54 at the 3' end of the filament
        if self.nb_rad54 == 0:
            return

        to_place = self.nb_rad54 + self.nb_rdh54 - 1
        rad54_3_prime = np.arange(self.size - self.rad54_footprint, self.size)
        positions = np.zeros((to_place, self.rad54_footprint), dtype=np.uint16)
        occupied_positions = set(rad54_3_prime)

        # set a maximum time for the loop (in seconds)
        max_loop_time = 10
        start_loop = time.time()
        current_prot_id = 0
        while current_prot_id < to_place:
            if time.time() - start_loop > max_loop_time:
                break
            start_index = random.randint(0, self.size - self.rad54_footprint)
            end_index = start_index + self.rad54_footprint
            new_positions = np.arange(start_index, end_index)
            if not occupied_positions.intersection(new_positions):
                positions[current_prot_id] = new_positions
                occupied_positions.update(new_positions)
                current_prot_id += 1

        if current_prot_id < to_place:
            print("Could not place all RAD54 and RDH54 proteins on the filament.")
            percent_rad54 = (self.nb_rad54 - 1) / to_place

            # Determine how many of each protein type to place
            nb_placed = current_prot_id
            nb_rad54_placed = int(nb_placed * percent_rad54)
            positions = positions[:nb_placed, :]

        else:
            nb_rad54_placed = self.nb_rad54 - 1

        rad54_positions = positions[:nb_rad54_placed, :]
        rdh54_positions = positions[nb_rad54_placed:, :]

        # Add the 3' RAD54 positions
        positions = np.vstack((positions, rad54_3_prime))
        rad54_positions = np.vstack((rad54_positions, rad54_3_prime))

        # Sort by first column
        positions = positions[np.argsort(positions[:, 0])]
        rad54_positions = rad54_positions[np.argsort(rad54_positions[:, 0])]
        rdh54_positions = rdh54_positions[np.argsort(rdh54_positions[:, 0])]

        self.prot54_matrix = positions
        self.rad54_matrix = rad54_positions
        self.rdh54_matrix = rdh54_positions

        self.prot54_3_prime_array = positions[:, -1]
        self.rad54_3_prime_array = rad54_positions[:, -1]
        self.rdh54_3_prime_array = rdh54_positions[:, -1]

        self.prot54_5_prime_array = positions[:, 0]
        self.rad54_5_prime_array = rad54_positions[:, 0]
        self.rdh54_5_prime_array = rdh54_positions[:, 0]

        locked_sites: set[int] = set(positions.ravel())
        n = self.ksize - 1
        for p in positions[:, 0]:
            for j in range(p - n, p):
                locked_sites.add(j)

        for p in positions[:, -1]:
            for j in range(p, p + 1):
                locked_sites.add(j)

        locked_sites = locked_sites.intersection(set(self.kmer_sites))
        self.prot54_locked_sites = np.sort(np.array(list(locked_sites), dtype=np.int16))

    def _reset_kmers_attributes(self):
        self.kmers_index = {}
        self.kmers_list = [str.lower(self.sequence[i: i + self.ksize]) for i in range(self.n_kmer_sites)]
        self.kmers_tot_occ = np.zeros(self.n_kmer_sites, dtype=np.uint32)
        self.kmers_x_hic_matrix: np.ndarray = np.array([], dtype=np.float64)
        self.kmers_x_hic_cumu_matrix = np.array([], dtype=np.float64)
        self.kmers_x_hic_proba: np.array(float) = np.zeros(self.n_kmer_sites, dtype=np.float64)

    def bind_rad51_on_filament(self, kon2: float) -> None:
        if not self.rpa_sites:
            return

        if random.random() >= kon2:
            return

        n_rpa_segments = len(self.rpa_sites)
        if n_rpa_segments == 1:
            index = 0
        else:
            index = int(random.random() * n_rpa_segments)

        self.rpa_sites.pop(index)

        # update the open sites
        self.update_open_sites_full()
        return

    def dloop_disruption(self, t: int, koff2: float, crosslink_d: int, track: tr.SingleTrack) -> None:

        if not self.dloops:
            return

        if random.random() >= koff2:
            return

        n_dloops = len(self.dloops)
        if n_dloops == 1:
            index = 0
        else:
            index = int(random.random() * n_dloops)

        dloop: dl.Dloop = list(self.dloops.values())[index]
        n = self.ksize + 1
        s = 3
        adjusted_start_ = max(dloop.start - n - s, 0)
        adjusted_end_ = min(dloop.end + 1 + s, self.n_kmer_sites)
        locked_rad51_sites = np.arange(adjusted_start_, adjusted_end_)

        # TRACK PART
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

        self.rpa_sites.append(locked_rad51_sites)
        self.dloops.pop(dloop.uid)


    def dloop_formation(
            self, fragment: fg.Fragment, roadblock: int, crosslink_d: int, t: int, track: tr.SingleTrack) -> None:
        
        #  We create a new dloop from the fragment
        #  Actually, we just copy the fragment attributes to the new_dloop object
        #  Note that we can also create a new_dloop from two dloops,
        #  to give a "merged" dloop or "mega_dloop"
        roadblock_type = "rad54" if roadblock in self.rad54_3_prime_array else "rdh54"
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
        self.dloops[new_dloop.uid] = new_dloop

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
        keys, vals = list(self.fragments.keys()), list(self.fragments.values())
        for f_uid, frag in zip(keys, vals):
            if roadblock < f_uid < new_dloop.end:
                self.fragments.pop(f_uid)
                track.trajectories["n_fragments"][t] -= 1
                track.trajectories["n_bp_associated"][t] -= frag.size
                if frag.donor_name != "H":
                    track.trajectories[f"{frag.donor_name}_n_bp_associated"][t] -= frag.size
                    track.trajectories["n_bp_homologous"][t] -= frag.size
                else:
                    track.trajectories["n_bp_heterologous"][t] -= frag.size

                if f_uid in self.extending:
                    self.extending.remove(f_uid)

        # update the open sites
        self.update_open_sites_lite(new_dloop.positions)

    def extension(
            self, 
            genome: gn.Genome, 
            track: tr.SingleTrack, 
            k_ext: float, 
            t: int, 
            crosslink_d: int, 
            mm_rad51_every: int, 
            mm_rad54: int
    ) -> None:

        if not self.extending:
            return

        n_extending: int = len(self.extending)
        if n_extending == 1:
            index = 0
        else:
            index = int(random.random() * n_extending)

        fragment_starts: list[int] = list(self.fragments.keys())
        fragment_id = self.extending[index]
        fragment = self.fragments[fragment_id]
        fragment_initial_size = fragment.size

        """
        -------------------------------------------------------------------------
        KMER ELONGATION
        -------------------------------------------------------------------------
        """

        rad54_5_prime: np.array = self.rad54_5_prime_array
        rdh54_5_prime: np.array = self.rdh54_5_prime_array
        prot54_3_prime: np.array = self.prot54_3_prime_array

        donor_chr: int = fragment.donor_chr
        donor_strand: int = fragment.donor_strand
        donor_chr_seq: str = genome.chr_sequences[donor_chr][donor_strand]

        dloop_status: bool = False

        while True:
            # break if we can't extend the fragment anymore
            if fragment.edge != "":
                if fragment.edge == "rad54":
                    rad54_index = np.where(prot54_3_prime == fragment.end)[0][0]
                    if rad54_index > 0:
                        roadblock = prot54_3_prime[rad54_index - 1] + 1
                    else:
                        roadblock = 0
                    self.dloop_formation(
                        fragment=fragment,
                        roadblock=roadblock,
                        t=t,
                        track=track,
                        crosslink_d=crosslink_d
                    )
                    dloop_status = True
                    break

                elif isinstance(fragment.edge, int):
                    if fragment.edge in fragment_starts:
                        break
                    else:
                        fragment.edge = ""

                else:
                    self.extending.remove(fragment.uid)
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
            if fragment.size == self.ksize:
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
                        stop = int(fragment_pos)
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

                    if fragment_pos >= self.size:
                        stop = 'filament_end'
                        break

                    f = self.sequence[fragment_pos]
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
                rad54_stop = rad54_start + self.rad54_footprint - 1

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

                    f = self.sequence[fragment_pos]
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

        if not dloop_status and fragment.size > fragment_initial_size:
            self.update_open_sites_lite(fragment.positions)

    def fragment_disruption(self, t: int, r_koff1: float, koff1: float, track: tr.SingleTrack) -> None:

        if not self.fragments:
            return

        n_fragments: int = len(self.fragments)
        if n_fragments == 1:
            index = 0
        else:
            index = int(random.random() * n_fragments)

        fragment = list(self.fragments.values())[index]
        size: int = fragment.size
        adjusted_koff1_dict: dict[int, float] = {
            8: 1,
            9: 1 * 2 / 3,
            10: 1 * 2 / 3,
            11: 1 * 2 / 3,
            12: 1 * 1 / 2,
            13: 1 * 1 / 2,
            14: 1 * 1 / 2,
            15: 1 * 1 / 3,
            16: 1 * 1 / 3,
            17: 1 * 1 / 3,
            18: 1 * 1 / 4,
            19: 1 * 1 / 4,
            20: 1 * 1 / 4
        }
        adjusted_koff1: float = koff1 * adjusted_koff1_dict[size] if size < 21 else koff1 * 1 / 6

        if r_koff1 >= adjusted_koff1:
            return

        # TRACK PART
        track.actions["koff1"][t] += 1
        track.trajectories["n_fragments"][t] -= 1
        track.trajectories["n_bp_associated"][t] -= fragment.size
        if fragment.donor_name != "H":
            track.trajectories[f"{fragment.donor_name}_n_bp_associated"][t] -= fragment.size
            track.trajectories["n_bp_homologous"][t] -= fragment.size
        else:
            track.trajectories["n_bp_heterologous"][t] -= fragment.size

        # remove the fragment from the filament
        if fragment.uid in self.extending:
            self.extending.remove(fragment.uid)
        self.fragments.pop(fragment.uid)

        # update the open sites
        self.update_open_sites_full()

    def get_kmer_locus(self, kmer: str, chr_id: int, bin_id: int) -> tuple[int, int]:
        if kmer not in self.kmers_index:
            raise ValueError(f"Kmer {kmer} not found in the index.")

        all_candidates = self.kmers_index[kmer][
            (self.kmers_index[kmer][:, 0] == chr_id) &
            (self.kmers_index[kmer][:, 3] == bin_id)
        ]

        n_candidates: int = len(all_candidates)
        if n_candidates == 1:
            index = 0
        else:
            index = int(random.random() * n_candidates)

        row = all_candidates[index]
        strand = row[1]
        pos = row[2]

        return strand, pos

    def get_total_trials(self, a: int, b: int, c: int, d: int, e: int) -> tuple[int, int, int, int, int, int]:

        """
        Calculate the total number of trials per time point.
        h_free : maximum number of binding trials on the whole filament
        h_bound : number of bound micro-homologies (extended or not)
        h_ext : number of candidate fragments to extend
        h_dloop : number of D-loops on the whole filament.
        h_rpa : number of empty sites. After a dloop disruption, the site is empty until Rad51 binds again.

        The stoichiometric coefficients a, b, c, d, e, f are used according
        to the number of possible outcomes for each state :

        a. free site (h_free) -> 1 pathway : can bind a micro-homology (kon1)
        b. all bound fragments / MHs (h_bound) -> 1 pathway : can be dissociated (koff1)
        c. extending fragment (h_ext) -> 1 pathway : extend as long as possible (kext)
        d. dloop (h_dloop) -> 2 pathways : can be dissociated (koff2) or trigger the recombination (kre)
        e. rpa site (h_rpa) -> 1 pathway : can be occupied by Rad51 (kon2)

        Parameters
        ----------
        a: int
            stoichiometric coefficient of free sites.
        b: int
            stoichiometric coefficient of all bound fragments.
        c: int
            stoichiometric coefficient of extending fragments.
        d: int
            stoichiometric coefficient of d-loops.
        e: int
            stoichiometric coefficient of rpa sites.
        """

        open_sites = self.get_open_sites()
        # n_free is the number of kmers we can bind on the free portion of the NPF.
        # But we need to divide it by the ksize to get the number of free possible kmers.
        # Actually, if we had been the most precise, we should have take into account
        # every overlapping possibilities, especially when the length of open_sites is becoming lower.
        # But it would have take lot of compute time for a very small gain in precision (see previous commit).
        # So n_free will remain an 'average' value of the number of kmers we can ideally bind.
        n_free = len(open_sites) // (self.ksize + self.kmer_spacing)
        n_bound = len(self.fragments)
        n_ext = len(self.extending)
        n_dloop = len(self.dloops)
        n_rpa = len(self.rpa_sites)

        n_trials = a * n_free + b * n_bound + c * n_ext + d * n_dloop + e * n_rpa
        return n_trials, n_free, n_bound, n_ext, n_dloop, n_rpa

    def get_open_sites(self) -> np.array:
        return self._open_sites

    def kmer_sampling(
            self,
            genome: gn.Genome,
            t: int,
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

        open_sites: np.array = self.get_open_sites()
        if open_sites.size == 0:
            return

        # choose which kmer to use
        kmers_weights = self.kmers_x_hic_proba[open_sites]
        kmers_cumu_weights = np.cumsum(kmers_weights)
        x1 = random.random() * kmers_cumu_weights[-1]
        idx = np.searchsorted(kmers_cumu_weights, x1, side='right')
        idx = min(int(idx), len(open_sites) - 1)
        match = open_sites[idx]
        kmer = self.kmers_list[match]

        # choose the donor site (which bin/loci)
        bins_names: list[str] = genome.bins_names
        bins_cumu_weights = self.kmers_x_hic_cumu_matrix
        x2 = random.random() * bins_cumu_weights[match, :][-1]
        bin_idx = np.searchsorted(bins_cumu_weights[match, :], x2, side='right')
        bin_idx = min(int(bin_idx), len(bins_names) - 1)
        bin_ = bins_names[bin_idx]
        donor_chr = int(bin_.split(":")[0])
        donor_bin = int(bin_.split(":")[1])
        donor_strand, donor_start = self.get_kmer_locus(kmer, chr_id=donor_chr, bin_id=donor_bin)

        fragment = fg.Fragment(uid=match, sequence=kmer)
        fragment.creation_time = t
        fragment.start = match
        fragment.end = match + self.ksize - 1
        fragment.size = self.ksize
        fragment.positions = [m for m in range(match, match + self.ksize)]
        fragment.donor_chr = donor_chr
        fragment.donor_strand = donor_strand
        fragment.donor_bin = donor_bin
        fragment.donor_start = donor_start
        fragment.donor_end = donor_start + self.ksize - 1
        fragment.donor_positions = [donor_start + i for i in range(self.ksize)]

        for donor in donors:
            if donor.is_matched(fragment):
                fragment.donor_name = donor.name

        # TRACK PART
        track.actions["kon1"][t] += 1
        track.trajectories["n_fragments"][t] += 1
        track.trajectories["n_bp_associated"][t] += fragment.size

        if fragment.donor_name != "H":
            track.trajectories[f"{fragment.donor_name}_n_bp_associated"][t] += fragment.size
            track.trajectories["n_bp_homologous"][t] += fragment.size
        else:
            track.trajectories["n_bp_heterologous"][t] += fragment.size

        self.fragments[fragment.uid] = fragment
        self.extending.append(fragment.uid)
        # update the open sites
        self.update_open_sites_lite(fragment.positions)

    def move(self, t: int, hic_matrix: np.ndarray, destination_bin_id: int, destination_type: str, track: tr.SingleTrack):
        if destination_bin_id == self.current_bin_id:
            return

        self.current_bin_id = destination_bin_id
        hic_viewpoint = hic_matrix[self.current_bin_id, :]
        self.kmers_x_hic_matrix = self.kmers_occ_freq_matrix * hic_viewpoint
        self.kmers_x_hic_cumu_matrix = np.cumsum(self.kmers_x_hic_matrix, axis=1)

        kmers_proba = self.kmers_x_hic_cumu_matrix[:, -1].copy()
        kmers_proba /= kmers_proba.sum()

        self.kmers_x_hic_proba = kmers_proba
        self.location_type = destination_type

        track.actions["mobility"][t] = self.current_bin_id

    def recombine(
            self,
            donors: list[dn.Donor],
            t: int,
            kre: float,
            track: tr.SingleTrack
    ) -> bool:
        """
        Determine the probability of starting an extension based on the given
        probability kre and the properties of fl.Filament object.
        """

        if not self.dloops:
            return False

        if random.random() >= kre:
            return False

        n_dloops: int = len(self.dloops)
        if n_dloops == 1:
            index = 0
        else:
            index = int(random.random() * n_dloops)

        key = list(self.dloops.keys())[index]
        dloop = self.dloops[key]

        recombination_type = "terminal" if dloop.end == self.size - 1 else "internal"
        for donor in donors:
            if donor.is_matched(dloop):
                track.recombination_donor = donor.name
                break
        else:
            track.recombination_donor = "heterologous"

        track.t_recombination = t
        track.recombination_location = recombination_type
        return True

    def resection(
            self,
            n_timepoints: int,
            tot_time_h: int,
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
        resection_timepoints = int(self.size / exo1_speed_timepoints)

        mu = resection_timepoints
        sigma = 1 / 4 * one_hour_timepoints
        resection_end = abs(int(np.random.normal(mu, sigma)))
        if resection_end > n_timepoints:
            resection_end = n_timepoints
        return resection_end

    def scatter_plot_kmers_distribution(self, output_dir: str, mean: bool = True, median: bool = True) -> None:
        """
        Create a scatter plot of the distribution of kmers and save it to a file.

        Parameters
        ----------
        output_dir : str
            The directory to save the plot.
        mean : bool, optional
            If True, mean line is drawn on the plot.
        median : bool, optional
            If True, median line is drawn on the plot.
        """

        occ = self.kmers_tot_occ
        uid = np.arange(len(occ))
        micro_size = self.ksize
        mean_val = np.mean(occ)
        median_val = np.median(occ)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=uid,
            y=occ,
            mode='lines+markers',
            marker=dict(size=3),
            line=dict(color='dodgerblue', width=1),
            name="Data"
        ))

        annotations = []
        if mean:
            fig.add_shape(type="line",
                          x0=0, y0=mean_val, x1=len(occ), y1=mean_val,
                          line=dict(color='red', width=1.5, dash='dash'),
                          name="mean")
            annotations.append(
                dict(
                    x=len(occ) + 50,
                    y=mean_val,
                    xref="x",
                    yref="y",
                    text="mean",
                    showarrow=False,
                    font=dict(color="red", size=22)
                )
            )
        if median:
            fig.add_shape(type="line",
                          x0=0, y0=median_val, x1=len(occ), y1=median_val,
                          line=dict(color='green', width=1.5, dash='dash'),
                          name="median")
            annotations.append(
                dict(
                    x=len(occ) + 50,
                    y=median_val,
                    xref="x",
                    yref="y",
                    text="median",
                    showarrow=False,
                    font=dict(color="green", size=22)
                )
            )

        fig.update_layout(
            title=dict(
                text=f"kmers of size {micro_size} occurrence's distribution in the whole genome",
                font=dict(size=30)  # Augmentation de la taille du titre
            ),
            xaxis_title=dict(
                text="kmer's position",
                font=dict(size=26)  # Augmentation de la taille des labels d'axes
            ),
            yaxis_title=dict(
                text="Number of occurrences in the genome",
                font=dict(size=26)  # Augmentation de la taille des labels d'axes
            ),
            xaxis=dict(
                showgrid=False,
                linecolor='black',
                zeroline=False,
                tickfont=dict(size=24)  # Taille des ticks
            ),
            yaxis=dict(
                showgrid=False,
                linecolor='black',
                zeroline=False,
                tickfont=dict(size=24)  # Taille des ticks
            ),
            plot_bgcolor='rgba(0,0,0,0)',
            width=DEFAULT_WIDTH,
            height=DEFAULT_HEIGHT,
            legend=dict(
                x=1.02,
                y=1,
                bgcolor='rgba(255, 255, 255, 0.7)',
                bordercolor='black',
                borderwidth=1,
                orientation="v",
                traceorder="normal",
                font=dict(size=24)
            ),
            annotations=annotations
        )
        fig.write_image(f"{output_dir}/{self.name}_kmers_distribution.png")

    def set_kmers(self, kmerus: NpzFile):
        def generate_kmers_product():
            klist = product('atcg', repeat=self.ksize)
            return sorted([''.join(k) for k in klist])

        for ii_k, kmer in enumerate(self.kmers_list):
            self.kmers_tot_occ[ii_k] = kmerus[kmer].shape[0]
            self.kmers_index[kmer] = kmerus[kmer]

        all_keys = generate_kmers_product()
        submatrix_index = np.array([all_keys.index(kmer) for kmer in self.kmers_list])
        self.kmers_occ_freq_matrix = kmerus["matrix"][submatrix_index]

    def set_proteins(self, nb_rad54: float, nb_rdh54: float, rad54_footprint: int, mm_rad54: int):
        if isinstance(nb_rad54, float):
            nb_rad54 = math.floor(nb_rad54 * self.size)
        if isinstance(nb_rdh54, float):
            nb_rdh54 = math.floor(nb_rdh54 * self.size)
        self.nb_rad54 = nb_rad54
        self.nb_rdh54 = nb_rdh54
        self.rad54_footprint = rad54_footprint
        self.mm_rad54 = mm_rad54
        self._check_rad54_footprint()
        self._place_prot54()

    def set_sequence(self, sequence: str):
        self.sequence = sequence.lower()
        self.size = len(sequence)
        self.sites = np.arange(self.size)
        self.n_kmer_sites = self.size - self.ksize + 1
        self.kmer_sites: np.array = np.arange(self.n_kmer_sites)
        self._open_sites_mask: np.array = np.zeros(self.n_kmer_sites, dtype=np.bool)
        self._open_sites: np.array = np.arange(self.n_kmer_sites, dtype=np.int16)
        self._reset_kmers_attributes()

    def update_open_sites_full(self):
        """
        Find open sites on the filament.
        An open site is a site that is neither occupied
        by a protein nor a fragment nor a D-loop.
        """

        locked_arrays = [self.prot54_locked_sites, *self.rpa_sites]

        starts_array = []
        ends_array = []
        if self.fragments or self.dloops:
            starts_array = [f.start for f in self.fragments.values()] + [d.start for d in self.dloops.values()]
            ends_array = [f.end for f in self.fragments.values()] + [d.end for d in self.dloops.values()]

        starts_array = np.array(starts_array, dtype=np.int16)
        ends_array = np.array(ends_array, dtype=np.int16)

        # n : spacing required between two fragments to avoid overlapping on 5' end
        n = self.ksize - 1
        s = self.kmer_spacing
        # occupancy : bool
        #   False / 0 -> free
        #   True / 1 -> occupied
        occupancy: np.array = np.zeros(self.n_kmer_sites, dtype=np.bool)
        for locked_sites in locked_arrays:
            occupancy[locked_sites] = True

        if len(starts_array) > 0:
            adjusted_starts = np.maximum(starts_array - n, 0)
            adjusted_ends = np.minimum(ends_array + s + 1, self.n_kmer_sites)
            for start, end in zip(adjusted_starts, adjusted_ends):
                occupancy[start:end] = True

        self._open_sites_mask = ~occupancy
        self._open_sites = self.kmer_sites[self._open_sites_mask]


    def update_open_sites_lite(self, new_pos):
        n = self.ksize - 1
        s = self.kmer_spacing
        p1, p2 = new_pos[0], new_pos[-1]
        adjusted_start = max(p1 - n, 0)
        adjusted_end = min(p2 + s + 1, self.n_kmer_sites)

        self._open_sites_mask[adjusted_start:adjusted_end] = False
        self._open_sites = self.kmer_sites[self._open_sites_mask]


    def update_records(
            self,
            t: int,
            genome: gn.Genome,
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
        for fragment in self.fragments.values():
            occupancy_key: tuple[bool, bool] = (fragment.donor_name != "H", False)
            self.occupancy.mat[t, fragment.positions] = occupancy_mapping[occupancy_key]
            fragment_bin_idx: int = bins_to_idx[f"{fragment.donor_chr}:{fragment.donor_bin}"]
            track.bins_contacts["all"][t][fragment_bin_idx] += fragment.size

        #   For each dloop (zipped fragment)
        for dloop in self.dloops.values():
            occupancy_key: tuple[bool, bool] = (dloop.donor_name != "H", True)
            self.occupancy.mat[t, dloop.positions] = occupancy_mapping[occupancy_key]
            dloop_bin_idx = bins_to_idx[f"{dloop.donor_chr}:{dloop.donor_bin}"]
            track.bins_contacts["dloops"][t][dloop_bin_idx] += dloop.size
            track.bins_contacts["all"][t][dloop_bin_idx] += dloop.size