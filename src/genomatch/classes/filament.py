""" Filament class"""

import random
import time
from itertools import product

import numpy as np
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray

import genomatch.classes.dloop as dl
import genomatch.classes.donor as dn
import genomatch.classes.fragment as fg
import genomatch.classes.genome as gn
import genomatch.classes.tracker as tr
from genomatch.plot import plot_kmers_distribution

DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
RAD51_SIZE_NT = 3


class Filament:
    """Filament class"""

    __slots__ = (
        "name",
        "sequence",
        "size",
        "sites",
        "ksize",
        "kmer_spacing",
        "n_kmer_sites",
        "kmer_sites",
        "_open_sites_mask",
        "_open_sites",
        "hicmap",
        "current_bin_id",
        "dsb_bin_id",
        "location_type",
        "kmers_index",
        "kmers_list",
        "kmers_tot_occ",
        "kmers_occ_freq_matrix",
        "kmers_x_hic_matrix_cum",
        "kmers_x_hic_proba",
        "fragments",
        "dloops",
        "extending",
        "occupancy",
        "n_rad54",
        "n_rdh54",
        "rad54_footprint",
        "prot54_locked_sites",
        "prot54_matrix",
        "rad54_matrix",
        "rdh54_matrix",
        "prot54_3_prime_array",
        "prot54_5_prime_array",
        "rad54_3_prime_array",
        "rad54_5_prime_array",
        "rdh54_3_prime_array",
        "rdh54_5_prime_array"
    )


    @classmethod
    def default(cls):
        """Default constructor"""
        return cls(name="", sequence="", ksize=0)

    def __init__(self, name: str, sequence: str, ksize: int) -> None:

        self.name: str = name
        self.sequence: str = sequence.lower()
        self.size: int = len(sequence)
        self.sites = np.arange(self.size, dtype=np.uint16)
        self.ksize: int = ksize
        self.kmer_spacing: int = RAD51_SIZE_NT - self.ksize % RAD51_SIZE_NT
        self.n_kmer_sites = self.size - ksize + 1
        self.kmer_sites: NDArray[np.uint16] = np.arange(
            self.n_kmer_sites, dtype=np.uint16
        )

        self._open_sites_mask: NDArray[np.bool_] = np.zeros(
            self.n_kmer_sites, dtype=np.bool_
        )
        self._open_sites: NDArray[np.uint16] = np.arange(
            self.n_kmer_sites, dtype=np.uint16
        )

        self.hicmap: NDArray[np.float64] = np.zeros((500, 500), dtype=np.float64)
        self.current_bin_id: int = 0
        self.dsb_bin_id: int = 0
        self.location_type: str = "cis"

        self.kmers_index: dict[str, np.array] = {}
        self.kmers_list: list[str] = [
            str.lower(self.sequence[i : i + self.ksize])
            for i in range(self.n_kmer_sites)
        ]
        self.kmers_tot_occ: NDArray[np.uint32] = np.zeros(
            self.n_kmer_sites, dtype=np.uint32
        )
        self.kmers_occ_freq_matrix: np.ndarray = np.array([], dtype=np.float64)
        self.kmers_x_hic_matrix_cum = np.array([], dtype=np.float64)
        self.kmers_x_hic_proba: NDArray[np.float64] = np.zeros(self.size, dtype=np.bool_)

        self.fragments: dict[int : fg.Fragment] = {}
        self.dloops: dict[int : dl.Dloop] = {}
        self.extending: list[int] = []

        self.occupancy: tr.Occupancy = tr.Occupancy.default()

        self.n_rad54: int = 0
        self.n_rdh54: int = 0
        self.rad54_footprint: int = 0
        self.prot54_locked_sites: NDArray[np.int16] = np.array([], dtype=np.uint16)
        self.prot54_matrix: np.ndarray = np.array([], dtype=np.uint16)
        self.rad54_matrix: np.ndarray = np.array([], dtype=np.uint16)
        self.rdh54_matrix: np.ndarray = np.array([], dtype=np.uint16)
        self.prot54_3_prime_array: NDArray[np.int16] = np.array([], dtype=np.uint16)
        self.prot54_5_prime_array: NDArray[np.int16] = np.array([], dtype=np.uint16)
        self.rad54_3_prime_array: NDArray[np.int16] = np.array([], dtype=np.uint16)
        self.rad54_5_prime_array: NDArray[np.int16] = np.array([], dtype=np.uint16)
        self.rdh54_3_prime_array: NDArray[np.int16] = np.array([], dtype=np.uint16)
        self.rdh54_5_prime_array: NDArray[np.int16] = np.array([], dtype=np.uint16)

    def dloop_disruption(self, t: int, koff2: float, tracker: tr.Tracker) -> None:
        """Disrupt a D-loop on the filament"""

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

        # TRACK PART
        tracker.counter["n_koff2"] += 1
        tracker.trajectories["n_bp_associated"][t] -= dloop.size
        if dloop.donor_name != "H":
            tracker.trajectories[f"{dloop.donor_name}_n_bp_associated"][t] -= dloop.size
            tracker.trajectories[f"{dloop.donor_name}_DLC"][t] -= dloop.size

        tracker.dloops[dloop.uid]["t_disruption"] = t
        t0 = tracker.dloops[dloop.uid]["t_creation"]
        tracker.dloops[dloop.uid]["period"] = t - t0 + 1

        self.dloops.pop(dloop.start)
        self.update_open_sites_full()


    def dloop_formation(
            self,
            genome: gn.Genome,
            fragment: fg.Fragment,
            mismatch_gap: int,
            t: int,
            tracker: tr.Tracker,

    ) -> None:

        # We create a new dloop from the fragment
        # rad54 translocation toward a roadblock
        # (another rad54 or rdh5, or the end of the filament)
        dloop_start, roadblock, roadblock_type = self.find_5_prime_roadblock(fragment)

        chr_ = fragment.donor_chr
        strand = fragment.donor_strand
        donor_end = fragment.donor_end

        # translocating and mismatch checking :
        full_seq = self.sequence[dloop_start:fragment.end + 1]
        full_size = len(full_seq)
        shift = fragment.end - (len(full_seq) - 1)
        donor_start = fragment.donor_end - full_size + 1
        donor_seq: str = genome.chr_sequences[chr_][strand][donor_start:donor_end+1]

        # check for mismatches
        # vectorized the mismatch checking on the left part
        mismatches = [i + shift for i in range(full_size) if full_seq[i] != donor_seq[i]]
        diff_mismatches = np.abs(np.diff(mismatches))
        if len(mismatches) > 0 and np.any(diff_mismatches <= mismatch_gap):
            stop_idx = np.where(diff_mismatches <= mismatch_gap)[0][-1]
            stop_pos = mismatches[stop_idx] + 1
            dloop_start = stop_pos + 1
            dloop_size = fragment.end - dloop_start + 1
            donor_start = donor_end - dloop_size + 1

        # Creating the D-loop
        new_dloop = dl.Dloop(
            start=dloop_start,
            end=fragment.end,
            roadblock=roadblock_type,
            creation_time=t,
            donor_chr=fragment.donor_chr,
            donor_strand=fragment.donor_strand,
            donor_start=donor_start,
            donor_end=fragment.donor_end,
            donor_bin=fragment.donor_bin,
            donor_name=fragment.donor_name,
        )

        ##  Update filament occupancy
        #  add the new dloop to the filament
        self.dloops[new_dloop.start] = new_dloop

        #  TRACK PART
        tracker.trajectories["n_bp_associated"][t] += new_dloop.size
        if new_dloop.donor_name != "H":
            tracker.trajectories[f"{new_dloop.donor_name}_n_bp_associated"][t] += new_dloop.size
            tracker.trajectories[f"{new_dloop.donor_name}_DLC"][t] += new_dloop.size

        tracked_dloop = {
            "t_creation": int(new_dloop.creation_time),
            "t_disruption": -1,
            "t_recombination": -1,
            "period": -1,
            "size": int(new_dloop.size),
            "chr": int(new_dloop.donor_chr),
            "strand": int(new_dloop.donor_strand),
            "bin": int(new_dloop.donor_bin),
            "type": new_dloop.donor_name,
        }
        tracker.dloops[new_dloop.uid] = tracked_dloop

        # remove all the fragments that have been
        # ditched by the dloop formation and Rad54 translocation
        # and removed the fragment transformed into the new dloop
        keys, vals = list(self.fragments.keys()), list(self.fragments.values())
        for f_uid, frag in zip(keys, vals):
            if roadblock <= f_uid < new_dloop.end:
                self.fragments.pop(f_uid)
                tracker.trajectories["n_fragments"][t] -= 1
                tracker.trajectories["n_bp_associated"][t] -= frag.size
                if frag.donor_name != "H":
                    tracker.trajectories[f"{frag.donor_name}_n_bp_associated"][t] -= frag.size
                    tracker.trajectories["n_bp_homologous"][t] -= frag.size
                else:
                    tracker.trajectories["n_bp_heterologous"][t] -= frag.size

                if f_uid in self.extending:
                    self.extending.remove(f_uid)

        # update the open sites
        self.update_open_sites_lite(new_dloop.positions)

    def extension_rad51(
        self,
        fragment: fg.Fragment,
        genome: gn.Genome,
        tracker: tr.Tracker,
        t: int,
        mismatch_gap: int,
    ):
        """Extend a fragment using Rad51 proteins"""

        stop = ""
        triplet_counter = 0
        if fragment.size == self.ksize:
            triplet_counter = fragment.size % 3

        recombinase = "rad51"
        fragment_starts: list[int] = list(self.fragments.keys())
        dloop_starts: list[int] = list(self.dloops.keys())
        obstacles: list[int] = fragment_starts + dloop_starts


        donor_chr_seq: str = genome.chr_sequences[fragment.donor_chr][
            fragment.donor_strand
        ]
        rdh54_5_prime = self.rdh54_5_prime_array
        rad54_5_prime = self.rad54_5_prime_array

        fragment_pos = fragment.end
        donor_pos = fragment.donor_end

        while triplet_counter < 3:
            fragment_pos += 1
            donor_pos += 1
            triplet_counter += 1

            if fragment_pos in obstacles:
                stop = int(fragment_pos)
                break

            if fragment_pos in rdh54_5_prime:
                stop = "rdh54"
                break

            if fragment_pos in rad54_5_prime:
                recombinase = "rad54"
                break

            if donor_pos >= len(donor_chr_seq):
                stop = "donor_end"
                break

            if fragment_pos >= self.size:
                stop = "filament_end"
                break

            f = self.sequence[fragment_pos]
            d = donor_chr_seq[donor_pos]
            if f != d:
                if not fragment.mismatches:
                    fragment.mismatches.append(fragment_pos)
                else:
                    distance_mm = fragment_pos - fragment.mismatches[-1]
                    if distance_mm > mismatch_gap:
                        fragment.mismatches.append(fragment_pos)
                    else:
                        stop = "mismatch"
                        break

            fragment.sequence += f
            fragment.size += 1
            fragment.end = fragment_pos
            fragment.donor_end = donor_pos
            fragment.positions.append(fragment_pos)
            fragment.donor_positions.append(donor_pos)

            tracker.trajectories["n_bp_associated"][t] += 1
            if fragment.donor_name != "H":
                tracker.trajectories[f"{fragment.donor_name}_n_bp_associated"][t] += 1
                tracker.trajectories["n_bp_homologous"][t] += 1
            else:
                tracker.trajectories["n_bp_heterologous"][t] += 1

        return stop, recombinase

    def extension_rad54(
        self,
        fragment: fg.Fragment,
        genome: gn.Genome,
        tracker: tr.Tracker,
        t: int,
        mismatch_gap: int,
    ):
        """Extend a fragment using Rad54 proteins"""

        donor_chr_seq: str = genome.chr_sequences[fragment.donor_chr][
            fragment.donor_strand
        ]
        rad54_start = fragment.end + 1
        rad54_stop = rad54_start + self.rad54_footprint - 1

        mm_counter = 0
        fragment_pos = fragment.end
        donor_pos = fragment.donor_end

        while True:
            fragment_pos += 1
            donor_pos += 1

            if fragment_pos > rad54_stop:
                stop = "rad54"
                break

            if donor_pos >= len(donor_chr_seq):
                stop = "donor_end"
                break

            f = self.sequence[fragment_pos]
            d = donor_chr_seq[donor_pos]
            if f != d:
                if not fragment.mismatches:
                    fragment.mismatches.append(fragment_pos)
                else:
                    distance_mm = fragment_pos - fragment.mismatches[-1]
                    if distance_mm > mismatch_gap:
                        fragment.mismatches.append(fragment_pos)
                    else:
                        stop = "mismatch"
                        break

            fragment.sequence += f
            fragment.size += 1
            fragment.end = fragment_pos
            fragment.donor_end = donor_pos
            fragment.positions.append(fragment_pos)
            fragment.donor_positions.append(donor_pos)

            tracker.trajectories["n_bp_associated"][t] += 1
            if fragment.donor_name != "H":
                tracker.trajectories[f"{fragment.donor_name}_n_bp_associated"][t] += 1
                tracker.trajectories["n_bp_homologous"][t] += 1
            else:
                tracker.trajectories["n_bp_heterologous"][t] += 1

        return stop

    def extension(
        self,
        genome: gn.Genome,
        tracker: tr.Tracker,
        t: int,
        mismatch_gap: int
    ) -> None:
        """Extend a MH or fragment on the filament"""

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

        # if the extension is blocked by a roadblock
        # see which one it is, and act accordingly
        if fragment.edge != "":
            # if the extension reached the 3' end its closest Rad54
            # protein, we can start the D-loop formation
            if fragment.edge == "rad54":
                self.dloop_formation(
                    genome=genome,
                    fragment=fragment,
                    mismatch_gap=mismatch_gap,
                    t=t,
                    tracker=tracker
                )
                return

            # if the extension is blocked by another fragment
            elif isinstance(fragment.edge, int):
                if fragment.edge in fragment_starts:
                    return
                else:
                    fragment.edge = ""

            # else, the extension is blocked by something else
            # either the end of the filament or the end of the donor
            # or a rdh54, or too many mismatches
            else:
                self.extending.remove(fragment.uid)
                return

        # At the stage, we will try to extend the fragment
        # using Rad51 or Rad54 proteins
        tracker.counter["n_kext"] += 1

        # 3 prime side extension (right)
        stop, recombinase = self.extension_rad51(
            fragment, genome, tracker, t, mismatch_gap
        )

        # if a Rad54 is triggered, we switch the extension to Rad54
        # Rad54 doesn't work using triplet / step. It's a one shot extension
        # and will be stop if too many mismatches are found
        if recombinase == "rad54":
            stop = self.extension_rad54(fragment, genome, tracker, t, mismatch_gap)

        fragment.edge = stop

        if fragment.size > fragment_initial_size:
            self.update_open_sites_lite(fragment.positions)

    def find_5_prime_roadblock(self, fragment: fg.Fragment) -> tuple[int, int, str]:
        """
        Identify the 5' obstacle for Rad54 translocation on the filament.

        Considers:
        - RDH54 protein
        - Pre-existing D-loops
        - Start of the donor sequence (donor position 0)
        - Start of the filament (position 0)

        Returns:
            dloop_start (int): position on the filament where D-loop can initiate
            roadblock_pos (int): exact position of the obstacle
            roadblock_type (str): type of the roadblock ("rdh54", "dloop", "donor_0", "filament_0", "none")
        """
        s = fragment.start
        donor_start = fragment.donor_start

        obstacles = []

        # --- Obstacle 1: RDH54 protein ---
        if self.rdh54_3_prime_array.size > 0:
            rdh_hits = self.rdh54_3_prime_array[self.rdh54_3_prime_array <= s]
            if rdh_hits.size > 0:
                pos = rdh_hits.max()
                obstacles.append(("rdh54", pos, pos + 1))  # start D-loop right after

        # --- Obstacle 2: Pre-existing D-loops ---
        dloop_hits = [dlp.end for dlp in self.dloops.values() if dlp.end <= s]
        if dloop_hits:
            pos = max(dloop_hits)
            obstacles.append(("dloop", pos, pos + 1))  # start D-loop after the dloop

        # --- Obstacle 3: Donor sequence limit ---
        max_distance = s
        if donor_start - max_distance < 0:
            pos = s - donor_start
            obstacles.append(("donor_0", pos, pos))  # cannot go beyond donor start


        # --- No obstacle found : filament start (pos 0) is the roadblock---
        if not obstacles:
            return 0, 0, "0"

        # --- Select the closest 5' obstacle (highest position) ---
        selected = max(obstacles, key=lambda x: x[1])
        roadblock_type, roadblock_pos, dloop_start = selected

        return dloop_start, roadblock_pos, roadblock_type


    def fragment_disruption(
        self, t: int, r_koff1: float, koff1: float, tracker: tr.Tracker
    ) -> None:
        """Disrupt a fragment on the filament"""

        if not self.fragments:
            return

        n_fragments: int = len(self.fragments)
        if n_fragments == 1:
            index = 0
        else:
            index = int(random.random() * n_fragments)

        fragment = list(self.fragments.values())[index]
        adjusted_koff1: float = koff1 * self.ksize / fragment.size

        if r_koff1 >= adjusted_koff1:
            return

        # TRACK PART
        tracker.counter["n_koff1"] += 1
        tracker.trajectories["n_fragments"][t] -= 1
        tracker.trajectories["n_bp_associated"][t] -= fragment.size
        if fragment.donor_name != "H":
            tracker.trajectories[f"{fragment.donor_name}_n_bp_associated"][t] -= fragment.size
            tracker.trajectories["n_bp_homologous"][t] -= fragment.size
        else:
            tracker.trajectories["n_bp_heterologous"][t] -= fragment.size

        # remove the fragment from the filament
        if fragment.uid in self.extending:
            self.extending.remove(fragment.uid)
        self.fragments.pop(fragment.uid)

        # update the open sites
        self.update_open_sites_full()

    def move(self, new_bin_id: int) -> None:
        """Move the viewpoint to a new bin"""

        if new_bin_id == self.current_bin_id:
            return

        self.current_bin_id = new_bin_id
        viewpoint = self.hicmap[new_bin_id, :]
        kmers_x_hic_matrix = self.kmers_occ_freq_matrix * viewpoint
        self.kmers_x_hic_matrix_cum = np.cumsum(kmers_x_hic_matrix, axis=1)

        kmers_proba = self.kmers_x_hic_matrix_cum[:, -1].copy()
        kmers_proba /= kmers_proba.sum()
        self.kmers_x_hic_proba = kmers_proba


    def get_kmer_locus(self, kmer: str, chr_id: int, bin_id: int) -> tuple[int, int]:
        """When multiple loci are available, choose one randomly during kmer smapling"""

        if kmer not in self.kmers_index:
            raise ValueError(f"Kmer {kmer} not found in the index.")

        all_candidates = self.kmers_index[kmer][
            (self.kmers_index[kmer][:, 0] == chr_id)
            & (self.kmers_index[kmer][:, 3] == bin_id)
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

    def get_total_trials(
        self, a: int, b: int, c: int, d: int
    ) -> tuple[int, int, int, int, int]:
        """
        Calculate the total number of trials per time point.
        h_free : maximum number of binding trials on the whole filament
        h_bound : number of bound micro-homologies (extended or not)
        h_ext : number of candidate fragments to extend
        h_dloop : number of D-loops on the whole filament.

        The stoichiometric coefficients a, b, c, d, e, f are used according
        to the number of possible outcomes for each state :

        a. free site (h_free) -> 1 pathway : can bind a micro-homology (kon)
        b. all bound fragments / MHs (h_bound) -> 1 pathway : can be dissociated (koff1)
        c. extending fragment (h_ext) -> 1 pathway : extend as long as possible (kext)
        d. dloop (h_dloop) -> 2 pathways : can be dissociated (koff2) or trigger the recombination (kre)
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

        n_trials = a * n_free + b * n_bound + c * n_ext + d * n_dloop
        return n_trials, n_free, n_bound, n_ext, n_dloop

    def get_open_sites(self) -> np.array:
        """Get the open sites on the filament"""
        return self._open_sites

    def kmer_sampling(
        self, genome: gn.Genome, t: int, donors: list[dn.Donor], tracker: tr.Tracker
    ) -> None:
        """Sample a kmer on the filament"""

        open_sites: np.array = self.get_open_sites()
        if open_sites.size == 0:
            return

        # choose which kmer to use
        kmers_weights = self.kmers_x_hic_proba[open_sites]
        kmers_cumu_weights = np.cumsum(kmers_weights)
        x1 = random.random() * kmers_cumu_weights[-1]
        idx = np.searchsorted(kmers_cumu_weights, x1, side="right")
        idx = min(int(idx), len(open_sites) - 1)
        match = open_sites[idx]
        kmer = self.kmers_list[match]

        # choose the donor site (which bin/loci)
        bins_names: list[str] = genome.bins_names
        bins_cumu_weights = self.kmers_x_hic_matrix_cum
        x2 = random.random() * bins_cumu_weights[match, :][-1]
        bin_idx = np.searchsorted(bins_cumu_weights[match, :], x2, side="right")
        bin_idx = min(int(bin_idx), len(bins_names) - 1)
        bin_ = bins_names[bin_idx]
        donor_chr = int(bin_.split(":")[0])
        donor_bin = int(bin_.split(":")[1])
        donor_strand, donor_start = self.get_kmer_locus(
            kmer, chr_id=donor_chr, bin_id=donor_bin
        )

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
        tracker.counter["n_kon"] += 1
        tracker.trajectories["n_fragments"][t] += 1
        tracker.trajectories["n_bp_associated"][t] += fragment.size

        if fragment.donor_name != "H":
            tracker.trajectories[f"{fragment.donor_name}_n_bp_associated"][
                t
            ] += fragment.size
            tracker.trajectories["n_bp_homologous"][t] += fragment.size
        else:
            tracker.trajectories["n_bp_heterologous"][t] += fragment.size

        self.fragments[fragment.uid] = fragment
        self.extending.append(fragment.uid)
        # update the open sites
        self.update_open_sites_lite(fragment.positions)

    def place_prot54(self, n_rad54: int, n_rdh54: int, rad54_footprint: int):
        """
        Randomly place RAD54 and RDH54 proteins on the filament.

        This function randomly places RAD54 and RDH54 proteins across the filament,
        ensuring that they do not overlap and that a RAD54 protein is always at the 3' end.
        The proteins are represented by their positions on the filament.

        The function also sets the protein-occupied positions in `_proteins_locked_sites` attribute
        by considering the size of the proteins, in order to prevent overlapping of other proteins and D-loops.

        If the method fails to place all proteins on the filament within a given time limit,
        it places as many as it can and updates the attributes accordingly."""

        self.n_rad54 = n_rad54
        self.n_rdh54 = n_rdh54
        self.rad54_footprint = rad54_footprint
        if self.rad54_footprint <= 0:
            self.rad54_footprint = 1

        to_place = self.n_rad54 + self.n_rdh54
        if to_place == 0:
            return

        occupied_positions: set[int] = set()
        positions: NDArray[np.int16] = np.zeros((to_place, self.rad54_footprint), dtype=np.int16)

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
            percent_rad54 = self.n_rad54 / to_place

            # Determine how many of each protein type to place
            nb_placed = current_prot_id
            nb_rad54_placed = int(nb_placed * percent_rad54)
            positions = positions[:nb_placed, :]

        else:
            nb_rad54_placed = self.n_rad54

        rad54_positions = positions[:nb_rad54_placed, :]
        rdh54_positions = positions[nb_rad54_placed:, :]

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

    def recombine(
        self, t: int, kre: float, tracker: tr.Tracker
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
        uid = dloop.uid
        tracker.recombination_donor = dloop.donor_name
        tracker.t_recombination = t
        t0 = tracker.dloops[uid]["t_creation"]
        tracker.dloops[uid]["t_recombination"] = t
        tracker.dloops[uid]["period"] = t - t0 + 1

        for dlp in tracker.dloops:
            if dlp != uid:
                t0 = tracker.dloops[dlp]["t_creation"]
                tracker.dloops[dlp]["period"] = t - t0 + 1

        return True

    def reset(self, t: int, tracker: tr.Tracker, level: int = 0) -> None:
        """
        Reset the filament :
        level 0 : do nothing , no reset
        level 1 : undo every fragment / mirco-homology
        level 2 : undo every fragment / mirco-homology and D-loop
        """

        if level == 0:
            return

        elif level == 1:
            # Reset fragments and extending sites
            for k, v in self.fragments.items():
                tracker.trajectories["n_fragments"][t] -= 1
                tracker.trajectories["n_bp_associated"][t] -= v.size
                if v.donor_name != "H":
                    tracker.trajectories[f"{v.donor_name}_n_bp_associated"][t] -= v.size
                    tracker.trajectories["n_bp_homologous"][t] -= v.size
                else:
                    tracker.trajectories["n_bp_heterologous"][t] -= v.size

            self.fragments = {}
            self.extending = []
            # finally update the open sites
            self.update_open_sites_full()

        elif level == 2:
            # Reset fragments, extending sites and D-loops
            # first reset fragments and extending sites
            for k, v in self.fragments.items():
                tracker.trajectories["n_fragments"][t] -= 1
                tracker.trajectories["n_bp_associated"][t] -= v.size
                if v.donor_name != "H":
                    tracker.trajectories[f"{v.donor_name}_n_bp_associated"][t] -= v.size
                    tracker.trajectories["n_bp_homologous"][t] -= v.size
                else:
                    tracker.trajectories["n_bp_heterologous"][t] -= v.size

            self.fragments = {}
            self.extending = []

            # then reset dloops
            if self.dloops:
                for _, v in self.dloops.items():
                    uid = v.uid
                    tracker.counter["n_koff2"] += 1
                    tracker.trajectories["n_bp_associated"][t] -= v.size
                    if v.donor_name != "H":
                        tracker.trajectories[f"{v.donor_name}_n_bp_associated"][t] -= v.size
                        tracker.trajectories[f"{v.donor_name}_DLC"][t] -= v.size

                    tracker.dloops[uid]["t_disruption"] = t
                    t0 = tracker.dloops[uid]["t_creation"]
                    tracker.dloops[uid]["period"] = t - t0 + 1

                self.dloops = {}

            # finally update the open sites
            self.update_open_sites_full()

    def scatter_plot_kmers_distribution(self, path: str) -> None:
        """Plot the distribution of kmers on the filament"""
        plot_kmers_distribution(
            occurrences=self.kmers_tot_occ, outpath=path, ksize=self.ksize
        )

    def set_dsb(self, dsb_bin_idx: int, hicmat: np.array) -> None:
        """Set the postion of the DSB on the filament"""
        self.dsb_bin_id = dsb_bin_idx
        self.current_bin_id = dsb_bin_idx
        self.hicmap = hicmat
        viewpoint = self.hicmap[dsb_bin_idx, :]
        kmers_x_hic_matrix_cum_dsb = np.cumsum(
            self.kmers_occ_freq_matrix * viewpoint, axis=1
        )

        self.kmers_x_hic_matrix_cum = kmers_x_hic_matrix_cum_dsb
        kmers_proba = self.kmers_x_hic_matrix_cum[:, -1].copy()
        kmers_proba /= kmers_proba.sum()
        self.kmers_x_hic_proba = kmers_proba

    def set_kmers(self, kmerus: NpzFile):
        """Set the kmers attributes of the filament"""
        kmer_arrays = [kmerus[kmer] for kmer in self.kmers_list]
        self.kmers_tot_occ = np.array([arr.shape[0] for arr in kmer_arrays], dtype=int)
        self.kmers_index = {
            kmer: arr for kmer, arr in zip(self.kmers_list, kmer_arrays)
        }
        all_keys = ["".join(k) for k in product("atcg", repeat=self.ksize)]
        all_keys.sort()
        kmer2index = {kmer: i for i, kmer in enumerate(all_keys)}
        submatrix_index = np.array([kmer2index[kmer] for kmer in self.kmers_list])
        self.kmers_occ_freq_matrix = kmerus["matrix"][submatrix_index]

    def set_occupancy(self, n_timepoints: int, every: int):
        """Set the occupancy attribute of the filament"""
        self.occupancy = tr.Occupancy(
            n_tp=n_timepoints, capture=every, flt_size=self.size, flt_name=self.name
        )

    def update_open_sites_full(self):
        """
        Find open sites on the filament.
        An open site is a site that is neither occupied
        by a protein nor a fragment nor a D-loop.
        """

        starts_array = []
        ends_array = []
        if self.fragments or self.dloops:
            # starts_array = [f.start for f in self.fragments.values()] + [
            #     d.start for d in self.dloops.values()
            # ]

            starts_array = list(self.fragments.keys()) + list(self.dloops.keys())

            ends_array = [f.end for f in self.fragments.values()] + [
                d.end for d in self.dloops.values()
            ]

        starts_array = np.array(starts_array, dtype=np.int16)
        ends_array = np.array(ends_array, dtype=np.int16)

        # n : spacing required between two fragments to avoid overlapping on 5' end
        n = self.ksize - 1
        s = self.kmer_spacing
        # occupancy : bool
        #   False / 0 -> free
        #   True / 1 -> occupied
        occupancy: np.array = np.zeros(self.n_kmer_sites, dtype=np.bool_)
        occupancy[self.prot54_locked_sites] = True

        if starts_array.size:
            adjusted_starts = np.maximum(starts_array - n, 0)
            adjusted_ends = np.minimum(ends_array + s + 1, self.n_kmer_sites)

            pos = np.arange(self.n_kmer_sites)[:, None]
            mask = (pos >= adjusted_starts) & (pos < adjusted_ends)
            occupancy[np.any(mask, axis=1)] = True

        self._open_sites_mask = ~occupancy
        self._open_sites = self.kmer_sites[self._open_sites_mask]

    def update_open_sites_lite(self, new_pos):
        """
        Update the open sites on the filament after a new fragment or D-loop is added.
        This method is faster than `update_open_sites_full` as it only updates the open sites
        around the new fragment or D-loop positions.
        """
        n = self.ksize - 1
        s = self.kmer_spacing
        p1, p2 = new_pos[0], new_pos[-1]
        adjusted_start = max(p1 - n, 0)
        adjusted_end = min(p2 + s + 1, self.n_kmer_sites)

        self._open_sites_mask[adjusted_start:adjusted_end] = False
        self._open_sites = np.flatnonzero(self._open_sites_mask)

    def update_records(
        self,
        t: int,
        genome: gn.Genome,
        tracker: tr.Tracker,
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
        occupancy_mapping: dict[tuple, int] = {
            (False, False): 1,
            (True, False): 2,
            (False, True): 3,
            (True, True): 4,
        }

        #   For each fragment, compute binding state and update occupancy state
        for fragment in self.fragments.values():
            occupancy_key: tuple[bool, bool] = (fragment.donor_name != "H", False)
            self.occupancy.mat[t, fragment.positions] = occupancy_mapping[occupancy_key]
            fragment_bin_idx: int = bins_to_idx[
                f"{fragment.donor_chr}:{fragment.donor_bin}"
            ]
            tracker.bins_contacts["all"][t][fragment_bin_idx] += fragment.size

        #   For each dloop (zipped fragment)
        for dloop in self.dloops.values():
            occupancy_key: tuple[bool, bool] = (dloop.donor_name != "H", True)
            self.occupancy.mat[t, dloop.positions] = occupancy_mapping[occupancy_key]
            dloop_bin_idx = bins_to_idx[f"{dloop.donor_chr}:{dloop.donor_bin}"]
            tracker.bins_contacts["dloops"][t][dloop_bin_idx] += dloop.size
            tracker.bins_contacts["all"][t][dloop_bin_idx] += dloop.size
