""" Filament class"""

import random
import time
import math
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
        "_occupied_mask",
        "_open_sites_mask",
        "_open_sites",
        "hicmap",
        "viewpoint",
        "current_bin_id",
        "dsb_bin_id",
        "location_type",
        "kmers_index",
        "kmers_list",
        "kmers_tot_occ",
        "kmers_occ_freq_matrix",
        "kmers_x_hic_matrix",
        "kmers_x_hic_matrix_cum",
        "kmers_x_hic_proba",
        "fragments",
        "n_fragments",
        "dloops",
        "n_dloops",
        "_start_to_end",
        "extending",
        "dloop_ready",
        "n_extending",
        "n_dloop_ready",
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
        "rdh54_5_prime_array",
        "rad54_3_prime_set",
        "rdh54_5_prime_set",
        "_fragments_keys",
        "_dloops_keys",
        "_extending_set",
        "_dloop_ready_set",
    )


    @classmethod
    def default(cls):
        """Default constructor"""
        return cls(name="", sequence="", ksize=0)

    def __init__(self, name: str, sequence: str, ksize: int) -> None:

        self.name: str                                  = name
        self.sequence: str                              = sequence.lower()
        self.size: int                                  = len(sequence)
        self.sites: NDArray[np.uint32]                  = np.arange(self.size, dtype=np.uint32)
        self.ksize: int                                 = ksize
        self.kmer_spacing: int                          = RAD51_SIZE_NT - self.ksize % RAD51_SIZE_NT
        self.n_kmer_sites                               = self.size - ksize + 1
        self.kmer_sites: NDArray[np.uint32]             = np.arange(self.n_kmer_sites, dtype=np.uint32)

        # Open / occupied sites
        self._open_sites_mask: NDArray[np.bool_]        = np.zeros(self.n_kmer_sites, dtype=np.bool_)
        self._open_sites: NDArray[np.uint32]            = np.arange(self.n_kmer_sites, dtype=np.uint32)
        self._occupied_mask: NDArray[np.bool_]          = np.zeros(self.n_kmer_sites, dtype=np.bool_)

        # Hi-C map and viewpoint
        self.hicmap: NDArray[np.float64]                = np.zeros((0, 0), dtype=np.float64)
        self.viewpoint: NDArray[np.float64]             = np.zeros(0, dtype=np.float64)
        self.current_bin_id: int                        = 0
        self.dsb_bin_id: int                            = 0
        self.location_type: str                         = "cis"

        # k-mer index and weights
        self.kmers_index: dict[str, np.array]           = {}
        self.kmers_list: list[str] = [
            str.lower(self.sequence[i : i + self.ksize])
            for i in range(self.n_kmer_sites)
        ]

        # Working buffers for Hi-C × k-mer weights
        self.kmers_x_hic_matrix: NDArray[np.float64]     = np.array([], dtype=np.float64)
        self.kmers_x_hic_matrix_cum: NDArray[np.float64] = np.array([], dtype=np.float64)
        self.kmers_x_hic_proba: NDArray[np.float64]      = np.zeros(self.n_kmer_sites, dtype=np.float64)

        # Fragments / D-loops
        self._fragments_keys: list[int]                 = []
        self.fragments: dict[int : fg.Fragment]         = {}
        self.n_fragments: int                           = 0
        self._dloops_keys: list[int]                    = []
        self.dloops: dict[int : dl.Dloop]               = {}
        self.n_dloops : int                             = 0
        self._start_to_end: dict[int, int]              = {}
        self.extending: list[int]                       = []
        self._extending_set: set[int]                   = set()
        self._dloop_ready_set: set[int]                 = set()
        self.dloop_ready: list[int]                     = []
        self.n_extending: int                           = 0
        self.n_dloop_ready: int                         = 0

        # Occupancy tracker
        self.occupancy: tr.Occupancy                    = tr.Occupancy.default()

        # RAD54 / RDH54 placement
        self.n_rad54: int                               = 0
        self.n_rdh54: int                               = 0
        self.rad54_footprint: int                       = 0
        self.prot54_locked_sites: NDArray[np.uint32]    = np.array([], dtype=np.uint32)
        self.prot54_matrix: NDArray[np.uint32]          = np.array([], dtype=np.uint32)
        self.rad54_matrix: NDArray[np.uint32]           = np.array([], dtype=np.uint32)
        self.rdh54_matrix: NDArray[np.uint32]           = np.array([], dtype=np.uint32)
        self.prot54_3_prime_array: NDArray[np.uint32]   = np.array([], dtype=np.uint32)
        self.prot54_5_prime_array: NDArray[np.uint32]   = np.array([], dtype=np.uint32)
        self.rad54_3_prime_array: NDArray[np.uint32]    = np.array([], dtype=np.uint32)
        self.rad54_5_prime_array: NDArray[np.uint32]    = np.array([], dtype=np.uint32)
        self.rdh54_3_prime_array: NDArray[np.uint32]    = np.array([], dtype=np.uint32)
        self.rdh54_5_prime_array: NDArray[np.uint32]    = np.array([], dtype=np.uint32)
        # Fast membership sets for extension
        self.rad54_3_prime_set: set[int]                = set()
        self.rdh54_5_prime_set: set[int]                = set()


    # ------------------------------------------------------------------
    # Internal helpers for consistent key-list management
    # ------------------------------------------------------------------

    def _add_fragment(self, fragment: fg.Fragment) -> None:
        """Register a new fragment in all relevant structures."""
        uid = fragment.uid
        self.fragments[uid] = fragment
        self._fragments_keys.append(uid)
        self.n_fragments += 1
        self._start_to_end[fragment.start] = fragment.end

    def _remove_fragment(self, uid: int) -> fg.Fragment:
        """Unregister a fragment; returns the removed object."""
        frag = self.fragments.pop(uid)
        self._fragments_keys.remove(uid)  # list is typically small
        self.n_fragments -= 1
        self._start_to_end.pop(frag.start)
        return frag

    def _add_to_extending(self, uid: int) -> None:
        if uid not in self._extending_set:
            self.extending.append(uid)
            self._extending_set.add(uid)
            self.n_extending += 1

    def _remove_from_extending(self, uid: int) -> None:
        if uid in self._extending_set:
            self.extending.remove(uid)  # O(n) list but list stays small
            self._extending_set.discard(uid)
            self.n_extending -= 1

    def _add_to_dloop_ready(self, uid: int) -> None:
        if uid not in self._dloop_ready_set:
            self.dloop_ready.append(uid)
            self._dloop_ready_set.add(uid)
            self.n_dloop_ready += 1

    def _remove_from_dloop_ready(self, uid: int) -> None:
        if uid in self._dloop_ready_set:
            self.dloop_ready.remove(uid)
            self._dloop_ready_set.discard(uid)
            self.n_dloop_ready -= 1

    def _add_dloop(self, dloop: dl.Dloop) -> None:
        self.dloops[dloop.start] = dloop
        self._dloops_keys.append(dloop.start)
        self.n_dloops += 1
        self._start_to_end[dloop.start] = dloop.end

    def _remove_dloop_by_start(self, start: int) -> dl.Dloop:
        dlp = self.dloops.pop(start)
        self._dloops_keys.remove(start)
        self.n_dloops -= 1
        self._start_to_end.pop(start)
        return dlp

    # ------------------------------------------------------------------


    def dloop_disruption(self, t: int, tracker: tr.Tracker) -> None:
        """Disrupt a D-loop on the filament"""

        n_dloops = self.n_dloops
        if n_dloops == 0:
            return

        index = 0 if n_dloops == 1 else int(random.random() * n_dloops)
        start_key = self._dloops_keys[index]
        dloop: dl.Dloop = self.dloops[start_key]

        # TRACK PART
        tracker.counter["n_koff2"] += 1
        tracker.trajectories["n_bp_associated"][t] -= dloop.size
        if dloop.donor_name != "H":
            tracker.trajectories[f"{dloop.donor_name}_n_bp_associated"][t] -= dloop.size
            tracker.trajectories[f"{dloop.donor_name}_DLC"][t] -= dloop.size

        tracker.dloops[dloop.uid]["t_disruption"] = t
        t0 = tracker.dloops[dloop.uid]["t_creation"]
        tracker.dloops[dloop.uid]["period"] = t - t0 + 1

        self._remove_dloop_by_start(dloop.start)
        self.update_open_sites_full()


    def dloop_formation(
            self,
            genome: gn.Genome,
            mismatch_gap: int,
            t: int,
            tracker: tr.Tracker,

    ) -> None:

        n_dloop_ready: int = self.n_dloop_ready
        if n_dloop_ready == 0:
            return
        index = 0 if n_dloop_ready == 1 else int(random.random() * n_dloop_ready)

        fragment_id = self.dloop_ready[index]
        fragment = self.fragments[fragment_id]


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
        if full_size > 0:
            flt_arr = np.frombuffer(full_seq.encode(), dtype=np.uint8)
            don_arr = np.frombuffer(donor_seq.encode(), dtype=np.uint8)
            mm_mask = flt_arr != don_arr
            mm_indices = np.where(mm_mask)[0]
            mismatches = (mm_indices + shift).tolist()
        else:
            mismatches = []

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

        #  TRACK PART
        tracker.trajectories["n_bp_associated"][t] += new_dloop.size
        if new_dloop.donor_name != "H":
            tracker.trajectories[f"{new_dloop.donor_name}_n_bp_associated"][t] += new_dloop.size
            tracker.trajectories[f"{new_dloop.donor_name}_DLC"][t]             += new_dloop.size

        tracked_dloop = {
            "t_microhomology": int(fragment.creation_time),
            "t_creation": int(new_dloop.creation_time),
            "t_disruption": -1,
            "t_recombination": -1,
            "time_to_dloop": int(new_dloop.creation_time - fragment.creation_time) + 1,
            "period": -1,
            "size": int(new_dloop.size),
            "chr": int(new_dloop.donor_chr),
            "strand": int(new_dloop.donor_strand),
            "bin": int(new_dloop.donor_bin),
            "type": new_dloop.donor_name,
        }
        tracker.dloops[new_dloop.uid] = tracked_dloop

        # Collect keys to remove first, then mutate — avoids dict size-change
        # during iteration; also uses set membership test O(1)

        # Remove all the fragments that have been ditched by the dloop formation and Rad54 translocation
        # and removed the fragment transformed into the new dloop
        roadblock_end = new_dloop.end
        to_remove = [
            f_uid for f_uid, frag in self.fragments.items()
            if roadblock <= f_uid < roadblock_end
        ]

        for f_uid in to_remove:
            frag = self.fragments[f_uid]

            tracker.trajectories["n_fragments"][t] -= 1
            tracker.trajectories["n_bp_associated"][t] -= frag.size
            if frag.donor_name != "H":
                tracker.trajectories[f"{frag.donor_name}_n_bp_associated"][t] -= frag.size
                tracker.trajectories["n_bp_homologous"][t] -= frag.size
            else:
                tracker.trajectories["n_bp_heterologous"][t] -= frag.size

            self._remove_from_extending(f_uid)
            self._remove_from_dloop_ready(f_uid)
            self._remove_fragment(f_uid)

        # Add the new dloop
        self._add_dloop(new_dloop)
        tracker.counter["n_kdloop"] += 1

        # update the open sites
        self.update_open_sites_lite([new_dloop.start, new_dloop.end])

        # update the open sites
        self.update_open_sites_lite(new_dloop.positions)

    def extension_rad51(
        self,
        fragment: fg.Fragment,
        genome: gn.Genome,
        tracker: tr.Tracker,
        t: int,
        mismatch_gap: int,
        obstacles: set[int],
    ):
        """Extend a fragment using Rad51 proteins"""

        stop                    = ""
        triplet_counter         = fragment.size % 3 if fragment.size == self.ksize else 0

        donor_seq               = genome.chr_sequences[fragment.donor_chr][fragment.donor_strand]
        donor_chr_seq_size      = len(donor_seq)

        rdh54_5_prime: set[int] = self.rdh54_5_prime_set
        rad54_3_prime: set[int] = self.rad54_3_prime_set

        fragment_pos : int      = fragment.end
        donor_pos : int         = fragment.donor_end

        flt_seq: str            = self.sequence
        flt_size: int           = self.size
        trajectories: dict      = tracker.trajectories
        donor_name: str         = fragment.donor_name

        # accumulate bp increments outside the inner loop
        bp_delta        = 0
        homolog_delta   = 0
        hetero_delta    = 0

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

            if donor_pos >= donor_chr_seq_size:
                stop = "donor_end"
                break

            if fragment_pos >= flt_size:
                stop = "filament_end"
                break

            f = flt_seq[fragment_pos]
            d = donor_seq[donor_pos]
            if f != d:
                if not fragment.mismatches:
                    fragment.mismatches.append(fragment_pos)
                else:
                    score_mm = fragment_pos - fragment.mismatches[-1]
                    if score_mm > mismatch_gap:
                        fragment.mismatches.append(fragment_pos)
                    else:
                        stop = "mismatch"
                        break

            fragment.size += 1
            fragment.end = fragment_pos
            fragment.donor_end = donor_pos

            # defer list appends — rebuild at end of loop
            bp_delta += 1
            if donor_name != "H":
                homolog_delta += 1
            else:
                hetero_delta += 1

            if fragment_pos in rad54_3_prime:
                stop = "rad54"
                break

        # single bulk update of trajectories instead of per-nucleotide writes
        if bp_delta > 0:
            trajectories["n_bp_associated"][t] += bp_delta
            if donor_name != "H":
                trajectories[f"{donor_name}_n_bp_associated"][t] += homolog_delta
                trajectories["n_bp_homologous"][t] += homolog_delta
            else:
                trajectories["n_bp_heterologous"][t] += hetero_delta

            # Rebuild positions lists in one shot
            new_start_pos               = fragment.end - fragment.size + 1
            fragment.positions          = list(range(new_start_pos, fragment.end + 1))
            new_donor_start             = fragment.donor_end - fragment.size + 1
            fragment.donor_positions    = list(range(new_donor_start, fragment.donor_end + 1))

        return stop

    def extension(
        self,
        genome: gn.Genome,
        tracker: tr.Tracker,
        t: int,
        mismatch_gap: int
    ) -> None:
        """Extend a MH or fragment on the filament"""

        n_extending: int = self.n_extending
        if n_extending == 0:
            return

        index = 0 if n_extending == 1 else int(random.random() * n_extending)

        obstacles = set(self._start_to_end.keys())

        fragment_id = self.extending[index]
        fragment = self.fragments[fragment_id]
        fragment_initial_size = fragment.size

        # if the extension is blocked by a roadblock
        # see which one it is, and act accordingly
        if fragment.edge != "":
            # if the extension is blocked by another fragment
            if isinstance(fragment.edge, int):
                if fragment.edge in obstacles:
                    return
                else:
                    fragment.edge = ""

            # else, the extension is blocked by something else
            # either the end of the filament or the end of the donor
            # or a rdh54, or too many mismatches
            else:
                self._remove_from_extending(fragment.uid)
                return

        # At the stage, we will try to extend the fragment
        # using Rad51 or Rad54 proteins
        tracker.counter["n_kext"] += 1

        # 3 prime side extension (right)
        fragment.edge = self.extension_rad51(
            fragment, genome, tracker, t, mismatch_gap, obstacles
        )

        if fragment.size > fragment_initial_size:
            self._start_to_end[fragment.start] = fragment.end
            self.update_open_sites_lite([fragment.start, fragment.end])

        if fragment.edge == "rad54":
            self._remove_from_extending(fragment.uid)
            self._add_to_dloop_ready(fragment.uid)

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
        max_score = s
        if donor_start - max_score < 0:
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
            self,
            t: int,
            tracker: tr.Tracker
    ) -> None:
        """Disrupt a fragment on the filament"""

        n_fragments = self.n_fragments
        if n_fragments == 0:
            return

        # O(1) random access via flat key list
        index = int(random.random() * n_fragments)
        uid = self._fragments_keys[index]
        fragment = self.fragments[uid]

        # Adapt koff1 depending on the fragment size
        # every 3bp, the koff1 should decrease by a factor adj_rate
        # Based on in vitro Qi et al. 2015; this rate is more or less around -30%
        adj_rate : float = 0.7
        ajd_power: int = math.ceil((fragment.size - self.ksize) / 3)
        adj_prob: float = adj_rate ** ajd_power  # in (0, 1]

        rr = random.random()
        if rr >= adj_prob:
            return # no disruption this attempt

        # TRACK PART
        tracker.counter["n_koff1"] += 1
        tracker.trajectories["n_fragments"][t] -= 1
        tracker.trajectories["n_bp_associated"][t] -= fragment.size
        if fragment.donor_name != "H":
            tracker.trajectories[f"{fragment.donor_name}_n_bp_associated"][t] -= fragment.size
            tracker.trajectories["n_bp_homologous"][t] -= fragment.size
        else:
            tracker.trajectories["n_bp_heterologous"][t] -= fragment.size

        self._remove_from_extending(fragment.uid)
        self._remove_from_dloop_ready(fragment.uid)
        self._remove_fragment(fragment.uid)

        self.update_open_sites_full()


    def get_kmer_locus(self, kmer: str, chr_id: int, bin_id: int) -> tuple[int, int]:
        """When multiple loci are available, choose one randomly during kmer sampling"""

        if kmer not in self.kmers_index:
            raise ValueError(f"Kmer {kmer} not found in the index.")

        arr = self.kmers_index[kmer]
        mask = (arr[:, 0] == chr_id) & (arr[:, 3] == bin_id)
        candidates = arr[mask]

        n: int = candidates.shape[0]
        index = 0 if n == 1 else int(random.random() * n)

        row     = candidates[index]
        strand  = int(row[1])
        pos     = int(row[2])

        return strand, pos

    def get_open_sites(self) -> np.array:
        """Get the open sites on the filament"""
        return self._open_sites

    def get_population_sizes(self) -> tuple[int, int, int, int, int]:
        """
        Calculate the total number of trials per time point.
        n_free : maximum number of binding trials on the whole filament
        n_bound : number of bound micro-homologies (extended or not)
        n_ext : number of candidate fragments to extend
        n_dloop_ready : number of fragments that are ready to form a D-loop (i.e. that have reached a Rad54 roadblock)
        n_dloop : number of D-loops on the whole filament.
        """

        open_sites = self.get_open_sites()
        # n_free is the number of kmers we can bind on the free portion of the NPF.
        # But we need to divide it by the ksize to get the number of free possible kmers.
        # Actually, if we had been the most precise, we should have take into account
        # every overlapping possibilities, especially when the length of open_sites is becoming lower.
        # But it would have take lot of compute time for a very small gain in precision (see previous commit).
        # So n_free will remain an 'average' value of the number of kmers we can ideally bind.
        n_free          = open_sites.size // (self.ksize + self.kmer_spacing)
        n_bound         = self.n_fragments
        n_ext           = self.n_extending
        n_dloop_ready   = self.n_dloop_ready
        n_dloop         = self.n_dloops

        return n_free, n_bound, n_ext, n_dloop_ready, n_dloop

    def kmer_sampling(
        self, genome: gn.Genome, t: int, donors: list[dn.Donor], tracker: tr.Tracker
    ) -> None:
        """Sample a kmer on the filament"""

        open_sites: np.ndarray = self.get_open_sites()
        if open_sites.size == 0:
            return

        # --- 1) Choose which k-mer to use, restricted to open sites ---
        kmers_weights = self.kmers_x_hic_proba[open_sites]
        if kmers_weights.size == 0 or kmers_weights.sum() <= 0.0:
            return

        kmers_cumu_weights = np.cumsum(kmers_weights)
        x1 = random.random() * kmers_cumu_weights[-1]
        idx = np.searchsorted(kmers_cumu_weights, x1, side="right")
        idx = min(int(idx), open_sites.size - 1)
        match = int(open_sites[idx])
        kmer = self.kmers_list[match]

        # --- 2) Choose the donor bin (which bin / locus) for this k-mer ---
        bins_names: list[str] = genome.bins_names

        row_cumu = self.kmers_x_hic_matrix_cum[match]
        row_total = float(row_cumu[-1])
        if row_total <= 0.0:
            return

        x2 = random.random() * row_total
        bin_idx = np.searchsorted(row_cumu, x2, side="right")
        bin_idx = min(int(bin_idx), len(bins_names) - 1)

        # Optional safety (should rarely trigger if row_total > 0)
        if self.kmers_occ_freq_matrix[match, bin_idx] == 0:
            return

        bin_ = bins_names[bin_idx]

        # cache split result to avoid double string split
        colon_pos = bin_.index(":")
        donor_chr = int(bin_[:colon_pos])
        donor_bin = int(bin_[colon_pos + 1:])

        donor_strand, donor_start = self.get_kmer_locus(
            kmer,
            chr_id=donor_chr,
            bin_id=donor_bin,
        )

        # create the fragment
        fragment                    = fg.Fragment(uid=match)
        fragment.creation_time      = t
        fragment.start              = match
        fragment.end                = match + self.ksize - 1
        fragment.size               = self.ksize
        fragment.positions          = [m for m in range(match, match + self.ksize)]
        fragment.donor_chr          = donor_chr
        fragment.donor_strand       = donor_strand
        fragment.donor_bin          = donor_bin
        fragment.donor_start        = donor_start
        fragment.donor_end          = donor_start + self.ksize - 1
        fragment.donor_positions    = [donor_start + i for i in range(self.ksize)]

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

        self._add_fragment(fragment)
        self._add_to_extending(fragment.uid)

        # update the open sites
        self.update_open_sites_lite(fragment.positions)

    def move(self, new_bin_id: int) -> None:
        """
        Move the filament viewpoint to a new Hi-C bin.

        This updates:
          - current_bin_id
          - viewpoint
          - k-mer probabilities and cumulative weights (via _update_kmer_probabilities_full)
        """

        if new_bin_id == self.current_bin_id:
            return

        self.current_bin_id = new_bin_id
        self.viewpoint = self.hicmap[new_bin_id, :]

        # Recompute k-mer weights and cumulative matrix for the new viewpoint
        self._update_kmer_probabilities_full()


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
        positions_int16: NDArray[np.int16] = np.zeros((to_place, self.rad54_footprint), dtype=np.int16)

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
                positions_int16[current_prot_id] = new_positions
                occupied_positions.update(new_positions)
                current_prot_id += 1

        if current_prot_id < to_place:
            print("Could not place all RAD54 and RDH54 proteins on the filament.")
            percent_rad54 = self.n_rad54 / to_place

            # Determine how many of each protein type to place
            nb_placed = current_prot_id
            nb_rad54_placed = int(nb_placed * percent_rad54)
            positions_int16 = positions_int16[:nb_placed, :]

        else:
            nb_rad54_placed = self.n_rad54

        positions_uint32 = positions_int16.astype(np.uint32)
        rad54_positions = positions_uint32[:nb_rad54_placed, :]
        rdh54_positions = positions_uint32[nb_rad54_placed:, :]

        # Sort by first column
        rad54_positions = rad54_positions[np.argsort(rad54_positions[:, 0])]
        rdh54_positions = rdh54_positions[np.argsort(rdh54_positions[:, 0])]

        self.prot54_matrix = positions_uint32
        self.rad54_matrix = rad54_positions
        self.rdh54_matrix = rdh54_positions

        self.prot54_3_prime_array = positions_uint32[:, -1]
        self.rad54_3_prime_array = rad54_positions[:, -1]
        self.rdh54_3_prime_array = rdh54_positions[:, -1]

        self.prot54_5_prime_array = positions_uint32[:, 0]
        self.rad54_5_prime_array = rad54_positions[:, 0]
        self.rdh54_5_prime_array = rdh54_positions[:, 0]

        self.rad54_3_prime_set = set(int(x) for x in self.rad54_3_prime_array)
        self.rdh54_5_prime_set = set(int(x) for x in self.rdh54_5_prime_array)

        locked_sites: set[int] = set(positions_int16.ravel())
        n = self.ksize - 1
        for p in positions_int16[:, 0]:
            for j in range(p - n, p):
                locked_sites.add(j)

        for p in positions_int16[:, -1]:
            for j in range(p, p + 1):
                locked_sites.add(j)

        locked_sites = locked_sites.intersection(set(self.kmer_sites))
        self.prot54_locked_sites = np.sort(np.array(list(locked_sites), dtype=np.uint32))

    def recombine(
            self,
            t: int,
            tracker: tr.Tracker
    ) -> bool:
        """
        Determine the probability of starting an extension based on the given
        probability kre and the properties of fl.Filament object.
        """
        n_dloops = self.n_dloops
        if n_dloops == 0:
            return False

        index = 0 if n_dloops == 1 else int(random.random() * n_dloops)


        start_key = self._dloops_keys[index]
        dloop = self.dloops[start_key]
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

    def reset(
            self,
            t: int,
            tracker: tr.Tracker,
            level: int = 0
    ) -> None:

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

            self.fragments          = {}
            self._fragments_keys    = []
            self.n_fragments        = 0
            self.extending          = []
            self._extending_set     = set()
            self.n_extending        = 0
            self.dloop_ready        = []
            self._dloop_ready_set   = set()
            self.n_dloop_ready      = 0

            self._start_to_end = {} if not self.dloops else {d.start: d.end for d in self.dloops.values()}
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

            self.fragments          = {}
            self._fragments_keys    = []
            self.n_fragments        = 0
            self.extending          = []
            self._extending_set     = set()
            self.n_extending        = 0
            self.dloop_ready        = []
            self._dloop_ready_set   = set()
            self.n_dloop_ready      = 0

            # then reset dloops
            if self.dloops:
                for dlp in self.dloops.values():
                    uid = dlp.uid
                    tracker.counter["n_koff2"] += 1
                    tracker.trajectories["n_bp_associated"][t] -= dlp.size
                    if dlp.donor_name != "H":
                        tracker.trajectories[f"{dlp.donor_name}_n_bp_associated"][t] -= dlp.size
                        tracker.trajectories[f"{dlp.donor_name}_DLC"][t] -= dlp.size

                    tracker.dloops[uid]["t_disruption"] = t
                    t0 = tracker.dloops[uid]["t_creation"]
                    tracker.dloops[uid]["period"] = t - t0 + 1

                self.dloops = {}
                self._dloops_keys = []
                self.n_dloops = 0

            # finally update the open sites
            self._start_to_end = {}
            self.update_open_sites_full()

    def scatter_plot_kmers_distribution(self, path: str) -> None:
        """Plot the distribution of kmers on the filament"""
        plot_kmers_distribution(
            occurrences=self.kmers_tot_occ, outpath=path, ksize=self.ksize
        )

    def set_dsb(self, dsb_bin_idx: int, hicmat: np.ndarray) -> None:
        """
        Set the position of the DSB on the filament and initialize the Hi-C matrix.

        This also allocates (if needed) the working buffers used to compute:
          - kmers_x_hic_matrix      : k-mer × bin weights for the current viewpoint
          - kmers_x_hic_matrix_cum  : cumulative weights along bins for each k-mer
          - kmers_x_hic_proba       : marginal probability of each k-mer
        """

        self.dsb_bin_id = dsb_bin_idx
        self.current_bin_id = dsb_bin_idx

        # Store the full Hi-C matrix and the initial viewpoint (row)
        self.hicmap = hicmat
        self.viewpoint = self.hicmap[dsb_bin_idx, :]

        # Allocate / resize working buffers based on kmers_occ_freq_matrix shape
        n_kmer, n_bins = self.kmers_occ_freq_matrix.shape

        # Buffer for elementwise product: kmers_occ_freq_matrix * viewpoint
        if not hasattr(self, "kmers_x_hic_matrix") or self.kmers_x_hic_matrix.shape != (n_kmer, n_bins):
            self.kmers_x_hic_matrix = np.empty((n_kmer, n_bins), dtype=np.float64)

        # Buffer for cumulative matrix along bins
        if not hasattr(self, "kmers_x_hic_matrix_cum") or self.kmers_x_hic_matrix_cum.shape != (n_kmer, n_bins):
            self.kmers_x_hic_matrix_cum = np.empty((n_kmer, n_bins), dtype=np.float64)

        # 1D probabilities over k-mers
        if not hasattr(self, "kmers_x_hic_proba") or self.kmers_x_hic_proba.size != n_kmer:
            self.kmers_x_hic_proba = np.empty(n_kmer, dtype=np.float64)

        # Compute initial k-mer probabilities for this viewpoint
        self._update_kmer_probabilities_full()

    def _update_kmer_probabilities_full(self) -> None:
        """
        Update k-mer probabilities for the current viewpoint using the full 2D cumsum strategy.

        1. kmers_x_hic_matrix      = kmers_occ_freq_matrix * viewpoint
        2. kmers_x_hic_matrix_cum  = cumsum(kmers_x_hic_matrix, axis=1)
        3. kmers_x_hic_proba       = normalized last column of kmers_x_hic_matrix_cum
        """

        # Elementwise product: weights of each k-mer in each bin for the current viewpoint
        np.multiply(
            self.kmers_occ_freq_matrix,
            self.viewpoint,
            out=self.kmers_x_hic_matrix,
        )

        # Cumulative sum along bins (axis=1), stored in-place
        np.cumsum(
            self.kmers_x_hic_matrix,
            axis=1,
            out=self.kmers_x_hic_matrix_cum,
        )

        # Last column = total weight per k-mer
        totals = self.kmers_x_hic_matrix_cum[:, -1]
        total_sum = float(totals.sum())

        if total_sum > 0.0:
            self.kmers_x_hic_proba[:] = totals / total_sum
        else:
            # Fallback: uniform distribution over all k-mers
            n_kmer = totals.size
            if n_kmer > 0:
                self.kmers_x_hic_proba[:] = 1.0 / n_kmer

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

        if self.fragments or self.dloops:
            starts_array = np.array(list(self._start_to_end.keys()), dtype=np.int16)
            ends_array = np.array(list(self._start_to_end.values()), dtype=np.int16)
        else:
            starts_array = np.array([], dtype=np.int16)
            ends_array = np.array([],   dtype=np.int16)

        # n : spacing required between two fragments to avoid overlapping on 5' end
        n = self.ksize - 1
        s = self.kmer_spacing

        # occupancy : bool
        #   False / 0 -> free
        #   True / 1 -> occupied

        occupancy = self._occupied_mask
        occupancy[:] = False  # réinitialisation in-place

        # lock prot54 sites
        if self.prot54_locked_sites.size > 0:
            occupancy[self.prot54_locked_sites] = True

        if starts_array.size:
            adjusted_starts = np.maximum(starts_array - n, 0)
            adjusted_ends = np.minimum(ends_array + s + 1, self.n_kmer_sites)
            for start, end in zip(adjusted_starts, adjusted_ends):
                occupancy[start:end] = True

        # open = NOT occupied (in-place pour le mask)
        np.logical_not(occupancy, out=self._open_sites_mask)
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
        self._open_sites = self.kmer_sites[self._open_sites_mask]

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
