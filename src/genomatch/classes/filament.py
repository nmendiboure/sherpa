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

from genomatch.classes.indexset import IndexedSet
from genomatch.plot import plot_kmers_distribution

DEFAULT_WIDTH   = 1920
DEFAULT_HEIGHT  = 1080
RAD51_SIZE_NT   = 3


class Filament:
    """Filament class"""

    __slots__ = (

        # --- Public attributes ---
        "current_bin_id",
        "dsb_bin_id",
        "dloops",
        "fragments",
        "hicmap",
        "kmer_sites",
        "kmer_spacing",
        "kmers_index",
        "kmers_list",
        "kmers_occ_freq_matrix",
        "kmers_x_hic_matrix",
        "kmers_x_hic_matrix_cum",
        "kmers_x_hic_proba",
        "ksize",
        "location_type",
        "n_dloops",
        "n_dloop_ready",
        "n_extending",
        "n_fragments",
        "n_kmer_sites",
        "n_rad54",
        "n_rdh54",
        "name",
        "occupancy",
        "prot54_3_prime_array",
        "prot54_5_prime_array",
        "prot54_locked_sites",
        "prot54_matrix",
        "rad54_3_prime_array",
        "rad54_5_prime_array",
        "rad54_footprint",
        "rad54_matrix",
        "rdh54_3_prime_array",
        "rdh54_5_prime_array",
        "rdh54_matrix",
        "sequence",
        "sites",
        "size",
        "viewpoint",

        # --- Private attributes ---
        "_adj_prob_table",
        "_blocked_counts",
        "_dloop_ids",
        "_dloop_ready",
        "_extending",
        "_fragment_ids",
        "_kcw_buf",
        "_kw_buf",
        "_open_sites",
        "_open_sites_mask",
        "_prot54_3_prime_set",
        '_prot54_5_prime_set',
        "_rad54_3_prime_set",
        "_rad54_5_prime_set",
        "_rdh54_3_prime_set",
        "_rdh54_5_prime_set",
        "_start_to_end",
    )

    # Occupancy mapping for visualization: (open, occupied) -> color index
    _OCCUPANCY_MAPPING: dict[tuple, int] = {
            (False, False): 1,
            (True, False): 2,
            (False, True): 3,
            (True, True): 4,
    }

    @classmethod
    def default(cls):
        """Default constructor"""
        return cls(name="", sequence="", ksize=0, kmer_spacing=0, koff1_adj=0.0)

    def __init__(
            self,
            name: str,
            sequence: str,
            ksize: int,
            kmer_spacing: int,
            koff1_adj: float
    ) -> None:

        self.name: str                                  = name
        self.sequence: str                              = sequence.lower()
        self.size: int                                  = len(sequence)
        self.sites: NDArray[np.uint32]                  = np.arange(self.size, dtype=np.uint32)
        self.ksize: int                                 = ksize
        self.kmer_spacing: int                          = kmer_spacing
        self.n_kmer_sites                               = self.size - ksize + 1
        self.kmer_sites: NDArray[np.uint32]             = np.arange(self.n_kmer_sites, dtype=np.uint32)

        # Precomputed adj_prob lookup: index = ceil((size - ksize) / 3)
        # koff1_adj **i for i in range(max possible power).
        # Max power = ceil((filament_size) / 3) — generous upper bound.
        _max_power = (self.size // 3) + 2
        self._adj_prob_table: list[float] = [koff1_adj ** i for i in range(_max_power)]


        # Open / occupied sites
        self._blocked_counts: NDArray[np.uint16]        = np.zeros(self.n_kmer_sites, dtype=np.uint16)
        self._open_sites_mask: NDArray[np.bool_]        = np.zeros(self.n_kmer_sites, dtype=np.bool_)
        self._open_sites: NDArray[np.uint32]            = np.arange(self.n_kmer_sites, dtype=np.uint32)

        # Hi-C map and viewpoint
        self.hicmap: NDArray[np.float64]                = np.zeros((0, 0), dtype=np.float64)
        self.viewpoint: NDArray[np.float64]             = np.zeros(0, dtype=np.float64)
        self.current_bin_id: int                        = 0
        self.dsb_bin_id: int                            = 0
        self.location_type: str                         = "cis"

        # k-mer index and weights
        self.kmers_index: dict[str, NDArray]           = {}
        self.kmers_list: list[str] = [
            str.lower(self.sequence[i : i + self.ksize])
            for i in range(self.n_kmer_sites)
        ]
        self.kmers_occ_freq_matrix: NDArray[np.float64] = np.zeros((0, 0), dtype=np.float64)

        # Working buffers for Hi-C × k-mer weights
        self.kmers_x_hic_matrix: NDArray[np.float64]     = np.array([], dtype=np.float64)
        self.kmers_x_hic_matrix_cum: NDArray[np.float64] = np.array([], dtype=np.float64)
        self.kmers_x_hic_proba: NDArray[np.float64]      = np.zeros(self.n_kmer_sites, dtype=np.float64)

        # Creating buffer to prevent express of pre allocation during each call of kmer sampling
        self._kw_buf: NDArray[np.float64] = np.empty(self.n_kmer_sites, dtype=np.float64)
        self._kcw_buf: NDArray[np.float64] = np.empty(self.n_kmer_sites, dtype=np.float64)

        # Fragments / D-loops
        self._fragment_ids: IndexedSet                  = IndexedSet()
        self.fragments: dict[int, fg.Fragment]          = {}
        self.n_fragments: int                           = 0
        self._dloop_ids: IndexedSet                     = IndexedSet()
        self.dloops: dict[int, dl.Dloop]                = {}
        self.n_dloops: int                              = 0
        self._start_to_end: dict[int, int]              = {}
        self._extending: IndexedSet                     = IndexedSet()
        self._dloop_ready: IndexedSet                   = IndexedSet()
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
        self._prot54_3_prime_set: set[int]               = set()
        self._prot54_5_prime_set: set[int]               = set()
        self._rad54_3_prime_set: set[int]                = set()
        self._rad54_5_prime_set: set[int]                = set()
        self._rdh54_3_prime_set: set[int]                = set()
        self._rdh54_5_prime_set: set[int]                = set()


    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _add_dloop(self, dloop: dl.Dloop) -> None:
        self.dloops[dloop.start] = dloop
        self._dloop_ids.add(dloop.start)
        self.n_dloops += 1
        self._start_to_end[dloop.start] = dloop.end

    def _add_fragment(self, fragment: fg.Fragment) -> None:
        """Register a new fragment in all relevant structures."""
        uid = fragment.uid
        self.fragments[uid] = fragment
        self._fragment_ids.add(uid)
        self.n_fragments += 1
        self._start_to_end[fragment.start] = fragment.end

    def _add_to_extending(self, uid: int) -> None:
        if uid not in self._extending:
            self._extending.add(uid)
            self.n_extending += 1

    def _block_interval(self, left: int, right: int) -> None:
        """Increment the blocking counter on [left, right)."""
        if left >= right:
            return
        self._blocked_counts[left:right] += 1

    def _add_to_dloop_ready(self, uid: int) -> None:
        if uid not in self._dloop_ready:
            self._dloop_ready.add(uid)
            self.n_dloop_ready += 1

    def _get_blocked_interval(self, start: int, end: int) -> tuple[int, int]:
        """
        Return the half-open blocked interval [left, right) induced by a fragment
        or a D-loop.

        Blocking semantics are intentionally identical to update_open_sites_full():
          - 5' side  : ksize - 1 + kmer_spacing
          - body     : [start, end]
          - 3' side  : kmer_spacing
        """
        pad5 = (self.ksize - 1) + self.kmer_spacing
        pad3 = self.kmer_spacing

        left = start - pad5
        if left < 0:
            left = 0

        right = end + pad3 + 1
        if right > self.n_kmer_sites:
            right = self.n_kmer_sites

        return left, right

    def _refresh_open_sites_from_counts(self) -> None:
        """Refresh boolean masks and the flat list of open k-mer sites."""
        np.equal(self._blocked_counts, 0, out=self._open_sites_mask)
        self._open_sites = self.kmer_sites[self._open_sites_mask]

    def _remove_fragment(self, uid: int) -> fg.Fragment:
        """Unregister a fragment; returns the removed object."""
        frag = self.fragments.pop(uid)
        self._fragment_ids.discard(uid)
        self.n_fragments -= 1
        self._start_to_end.pop(frag.start)
        return frag

    def _remove_from_dloop_ready(self, uid: int) -> None:
        if uid in self._dloop_ready:
            self._dloop_ready.discard(uid)
            self.n_dloop_ready -= 1

    def _remove_from_extending(self, uid: int) -> None:
        if uid in self._extending:
            self._extending.discard(uid)
            self.n_extending -= 1

    def _remove_dloop_by_start(self, start: int) -> dl.Dloop:
        dlp = self.dloops.pop(start)
        self._dloop_ids.discard(start)
        self.n_dloops -= 1
        self._start_to_end.pop(start)
        return dlp

    def _unblock_interval(self, left: int, right: int) -> None:
        """Decrement the blocking counter on [left, right)."""
        if left >= right:
            return

        view = self._blocked_counts[left:right]
        if np.any(view == 0):
            raise RuntimeError(
                f"Attempted to unblock an already-free interval [{left}, {right}). "
                "Occupancy bookkeeping is inconsistent."
            )
        view -= 1


    # ------------------------------------------------------------------
    # Core dynamics
    # ------------------------------------------------------------------

    def dloop_disruption(self, t: int, tracker: tr.Tracker) -> None:
        """Disrupt a D-loop on the filament"""

        n_dloops = self.n_dloops
        if n_dloops == 0:
            return

        index = 0 if n_dloops == 1 else int(random.random() * n_dloops)
        start_key = self._dloop_ids[index]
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
        self.update_open_sites_free(dloop.start, dloop.end)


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

        fragment_id = self._dloop_ready[index]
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

        for f_uid in [
            uid for uid, frag in self.fragments.items()
            if roadblock <= frag.start < new_dloop.end
        ]:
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

        # final updates to register the new dloop and update the occupancy
        self._add_dloop(new_dloop)
        tracker.counter["n_kdloop"] += 1
        self.update_open_sites_full()

    def extension_rad51(
        self,
        fragment: fg.Fragment,
        genome: gn.Genome,
        tracker: tr.Tracker,
        t: int,
        mismatch_gap: int,
        obstacles,
    ):
        """Extend a fragment using Rad51 proteins"""

        stop                    = ""
        triplet_counter         = fragment.size % 3 if fragment.size == self.ksize else 0

        donor_seq               = genome.chr_sequences[fragment.donor_chr][fragment.donor_strand]
        donor_chr_seq_size      = len(donor_seq)

        rdh54_5_prime: set[int] = self._rdh54_5_prime_set
        rad54_3_prime: set[int] = self._rad54_3_prime_set

        fragment_pos : int      = fragment.end
        donor_pos : int         = fragment.donor_end
        is_hom: bool            = fragment.is_homologous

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
            if is_hom:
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

        obstacles               = self._start_to_end.keys()

        fragment_id             = self._extending[index]
        fragment                = self.fragments[fragment_id]
        fragment_initial_size   = fragment.size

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
            old_end = fragment.start + fragment_initial_size - 1
            new_end = fragment.end
            self._start_to_end[fragment.start] = new_end
            self.update_open_sites_on_extension(fragment.start, old_end, new_end)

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
        uid = self._fragment_ids[index]
        fragment = self.fragments[uid]

        # After — O(1) table lookup, no pow(), no math module call
        ajd_power: int = (fragment.size - self.ksize + 2) // 3  # ceil without math
        adj_prob: float = self._adj_prob_table[ajd_power]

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

        self.update_open_sites_free(fragment.start, fragment.end)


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

    def get_population_sizes(self) -> tuple[int, int, int, int, int]:
        """
        Calculate the total number of trials per time point.
        n_free : maximum number of binding trials on the whole filament
        n_bound : number of bound micro-homologies (extended or not)
        n_ext : number of candidate fragments to extend
        n_dloop_ready : number of fragments that are ready to form a D-loop (i.e. that have reached a Rad54 roadblock)
        n_dloop : number of D-loops on the whole filament.
        """

        open_sites = self._open_sites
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

        open_sites: np.ndarray = self._open_sites
        if open_sites.size == 0:
            return

        # --- 1) Choose which k-mer to use, restricted to open sites ---
        # --- 1) Choose which k-mer to use, restricted to open sites ---
        n_open = open_sites.size
        kw = self._kw_buf[:n_open]
        kc = self._kcw_buf[:n_open]

        np.take(self.kmers_x_hic_proba, open_sites, out=kw)
        if kw.sum() <= 0.0:
            return

        np.cumsum(kw, out=kc)
        x1 = random.random() * kc[-1]
        idx = min(int(np.searchsorted(kc, x1, side="right")), n_open - 1)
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
        fragment.donor_chr          = donor_chr
        fragment.donor_strand       = donor_strand
        fragment.donor_bin          = donor_bin
        fragment.donor_start        = donor_start
        fragment.donor_end          = donor_start + self.ksize - 1
        fragment.donor_bin_key      = bin_

        for donor in donors:
            if donor.is_matched(fragment):
                fragment.donor_name     = donor.name
                fragment.is_homologous  = True
                break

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
        self.update_open_sites_fill(fragment.start, fragment.end)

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
        self.update_kmer_probabilities_full()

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
        positions_int32 = np.zeros((to_place, self.rad54_footprint), dtype=np.int32)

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
                positions_int32[current_prot_id] = new_positions
                occupied_positions.update(new_positions)
                current_prot_id += 1

        if current_prot_id < to_place:
            print("Could not place all RAD54 and RDH54 proteins on the filament.")
            percent_rad54 = self.n_rad54 / to_place

            # Determine how many of each protein type to place
            nb_placed = current_prot_id
            nb_rad54_placed = int(nb_placed * percent_rad54)
            positions_int32 = positions_int32[:nb_placed, :]

        else:
            nb_rad54_placed = self.n_rad54

        positions_uint32 = positions_int32.astype(np.uint32)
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

        self._prot54_5_prime_set = set(int(x) for x in self.prot54_5_prime_array)
        self._prot54_3_prime_set = set(int(x) for x in self.prot54_3_prime_array)
        self._rad54_5_prime_set  = set(int(x) for x in self.rad54_5_prime_array)
        self._rad54_3_prime_set  = set(int(x) for x in self.rad54_3_prime_array)
        self._rdh54_5_prime_set  = set(int(x) for x in self.rdh54_5_prime_array)
        self._rdh54_3_prime_set  = set(int(x) for x in self.rdh54_3_prime_array)

        locked_sites: set[int] = set(positions_int32.ravel())
        n = self.ksize - 1
        for p in positions_int32[:, 0]:
            for j in range(p - n, p):
                locked_sites.add(j)

        for p in positions_int32[:, -1]:
            for j in range(p, p + 1):
                locked_sites.add(j)

        locked_arr = np.fromiter(locked_sites, dtype=np.int32)
        locked_arr = locked_arr[(locked_arr >= 0) & (locked_arr < self.n_kmer_sites)]
        self.prot54_locked_sites = np.sort(locked_arr.astype(np.uint32))

        self.update_open_sites_full()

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


        start_key = self._dloop_ids[index]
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
            self._fragment_ids.clear()
            self.n_fragments        = 0
            self._extending.clear()
            self.n_extending        = 0
            self._dloop_ready.clear()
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
            self._fragment_ids.clear()
            self.n_fragments        = 0
            self._extending.clear()
            self.n_extending        = 0
            self._dloop_ready.clear()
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
                self._dloop_ids.clear()
                self.n_dloops = 0

            # finally update the open sites
            self._start_to_end = {}
            self.update_open_sites_full()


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
        self.update_kmer_probabilities_full()

    def set_kmers(self, kmerus: NpzFile, plot_path: str = "") -> None:
        """Set the kmers attributes of the filament"""
        kmer_arrays         = [kmerus[kmer] for kmer in self.kmers_list]

        if plot_path:
            """Plot the distribution of kmers on the filament"""
            kmers_tot_occ  = np.array([arr.shape[0] for arr in kmer_arrays], dtype=int)
            plot_kmers_distribution(
                occurrences=kmers_tot_occ, outpath=plot_path, ksize=self.ksize
            )

        self.kmers_index    = {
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


    # ------------------------------------------
    # Updater methods
    # ------------------------------------------

    def update_kmer_probabilities_full(self) -> None:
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

    def update_open_sites_fill(self, start: int, end: int) -> None:
        """
        Register a newly occupied segment (fragment or D-loop).
        """
        left, right = self._get_blocked_interval(start, end)
        self._block_interval(left, right)
        self._refresh_open_sites_from_counts()

    def update_open_sites_free(self, start: int, end: int) -> None:
        """
        Unregister a previously occupied segment (fragment or D-loop).
        """
        left, right = self._get_blocked_interval(start, end)
        self._unblock_interval(left, right)
        self._refresh_open_sites_from_counts()

    def update_open_sites_full(self) -> None:
        """
        Rebuild the blocking state from scratch.

        This method is exact and should be used for:
          - initialization
          - reset
          - debugging / validation

        Incremental operations should use update_open_sites_fill() and
        update_open_sites_free().
        """
        counts = self._blocked_counts
        counts[:] = 0

        # Static Prot54/Rdh54 locks
        if self.prot54_locked_sites.size > 0:
            counts[self.prot54_locked_sites] += 1

        # Dynamic fragment / D-loop intervals
        for start, end in self._start_to_end.items():
            left, right = self._get_blocked_interval(start, end)
            counts[left:right] += 1

        self._refresh_open_sites_from_counts()

    def update_open_sites_on_extension(self, start: int, old_end: int, new_end: int) -> None:
        """
        Incrementally update open sites after a pure 3' extension of an existing
        fragment. Only the newly blocked suffix is added.

        Assumptions:
          - start is unchanged
          - new_end >= old_end
        """
        if new_end <= old_end:
            return

        _, old_right = self._get_blocked_interval(start, old_end)
        _, new_right = self._get_blocked_interval(start, new_end)

        if new_right > old_right:
            self._block_interval(old_right, new_right)
            self._refresh_open_sites_from_counts()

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

        #   For each fragment, compute binding state and update occupancy state
        for fragment in self.fragments.values():
            occupancy_key: tuple[bool, bool] = (fragment.is_homologous, False)
            self.occupancy.mat[t, fragment.start:fragment.end+1] = self._OCCUPANCY_MAPPING[occupancy_key]
            fragment_bin_idx: int = bins_to_idx[
                f"{fragment.donor_chr}:{fragment.donor_bin}"
            ]
            tracker.bins_contacts["all"][t][fragment_bin_idx] += fragment.size

        #   For each dloop (zipped fragment)
        for dloop in self.dloops.values():
            occupancy_key: tuple[bool, bool] = (dloop.is_homologous, True)
            self.occupancy.mat[t, dloop.start:dloop.end+1] = self._OCCUPANCY_MAPPING[occupancy_key]
            dloop_bin_idx = bins_to_idx[f"{dloop.donor_chr}:{dloop.donor_bin}"]
            tracker.bins_contacts["dloops"][t][dloop_bin_idx] += dloop.size
            tracker.bins_contacts["all"][t][dloop_bin_idx] += dloop.size
