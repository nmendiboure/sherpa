""" Filament class"""

import random
import time
from itertools import product
from typing import Final

import numpy as np
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray

import genomatch.classes.dloop as dl
import genomatch.classes.donor as dn
import genomatch.classes.fragment as fg
import genomatch.classes.genome as gn
import genomatch.classes.occupancy as oc
import genomatch.classes.tracker as tr
from genomatch.classes.indexset import IndexedSet

DEFAULT_WIDTH   = 1920
DEFAULT_HEIGHT  = 1080
RAD51_SIZE_NT   = 3


UInt32Array = NDArray[np.uint32]
UInt16Array = NDArray[np.uint16]
BoolArray   = NDArray[np.bool_]
FloatArray  = NDArray[np.float64]


class Filament:
    """Filament class"""


    __slots__ = (
        # =====================================================================
        # Public shared / template data
        # =====================================================================
        "name",
        "sequence",
        "size",
        "ksize",
        "kmer_spacing",
        "n_kmer_sites",
        "sites",
        "kmer_sites",
        "kmers_list",
        "kmers_index",
        "kmers_locus_index",
        "kmer_bin_count_matrix",
        "hicmap",
        "dsb_bin_id",

        # =====================================================================
        # Public per-replicate mutable state
        # =====================================================================
        "current_bin_id",
        "viewpoint",
        "location_type",

        "hicmap_cumsum",
        "viewpoint_cumsum",

        "fragments",
        "dloops",
        "n_fragments",
        "n_dloops",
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

        # =====================================================================
        # Private shared / config
        # =====================================================================
        "_n_timepoints",
        "_capture_every",
        "_koff1_adj_table",
        "_koff2_adj_table",

        # =====================================================================
        # Private per-replicate mutable helpers
        # =====================================================================
        "_blocked_counts",
        "_open_sites_mask",
        "_open_sites",

        "_kw_buf",
        "_kcw_buf",

        "_fragment_ids",
        "_dloop_ids",
        "_start_to_end",
        "_extending",
        "_dloop_ready",

        "_prot54_3_prime_set",
        "_prot54_5_prime_set",
        "_rad54_3_prime_set",
        "_rad54_5_prime_set",
        "_rdh54_3_prime_set",
        "_rdh54_5_prime_set",
    )

    # Occupancy mapping for visualization: (open, occupied) -> color index
    _OCCUPANCY_MAPPING: Final[dict[tuple[bool, bool], int]] = {
        (False, False): 1,
        (True,  False): 2,
        (False, True):  3,
        (True,  True):  4,
    }

    # -------------------------------------------------------------------------
    # Main constructor
    # -------------------------------------------------------------------------

    def __init__(
        self,
        name: str,
        sequence: str,
        ksize: int,
        kmer_spacing: int,
        koff1_adj: float,
        koff2_lmin: int,
        n_timepoints: int,
        capture_every: int,
    ) -> None:
        """
        Build a new filament template + runtime instance.

        This constructor is appropriate for the initial object.
        Replicates should later be created with `spawn_replicate()`.
        """

        # =====================================================================
        # Public shared / template data
        # =====================================================================
        self.name: str = name
        self.sequence: str = sequence.lower()
        self.size: int = len(self.sequence)

        self.ksize: int = int(ksize)
        self.kmer_spacing: int = int(kmer_spacing)

        self.n_kmer_sites: int = self.size - self.ksize + 1

        self.sites: UInt32Array = np.arange(self.size, dtype=np.uint32)
        self.kmer_sites: UInt32Array = np.arange(self.n_kmer_sites, dtype=np.uint32)

        self.kmers_list: tuple[str, ...] = tuple(
            self.sequence[i:i + self.ksize]
            for i in range(self.n_kmer_sites)
        )

        self.kmers_index: dict[str, NDArray] = {}
        self.kmers_locus_index: dict[str, dict[tuple[int, int], NDArray]] = {}
        self.kmer_bin_count_matrix: FloatArray = np.zeros((0, 0), dtype=np.float64)
        self.hicmap: FloatArray = np.zeros((0, 0), dtype=np.float64)
        self.dsb_bin_id: int = 0

        # =====================================================================
        # Private shared / config
        # =====================================================================
        self._n_timepoints: int = int(n_timepoints)
        self._capture_every: int = int(capture_every)


        # ---------------------------------------------------------------------
        # koff1 adjustment table
        # ---------------------------------------------------------------------
        # koff1 models disruption of Rad51-bound presynaptic fragments.
        # Because Rad51 uses a 3-nt footprint, stabilization is computed by
        # triplet-sized steps.
        #
        # Example with koff1_adj = 0.7:
        #   triplet count 0 -> 1.0
        #   triplet count 1 -> 0.7
        #   triplet count 2 -> 0.49
        #   ...
        #
        # The generous upper bound is based on the full filament size.
        max_power = (self.size // 3) + 2
        koff1_adj = float(koff1_adj)
        self._koff1_adj_table: tuple[float, ...] = tuple(
            koff1_adj ** i for i in range(max_power)
        )

        # ---------------------------------------------------------------------
        # koff2 adjustment table
        # ---------------------------------------------------------------------
        # koff2 models disruption of fully formed D-loops.
        #
        # In contrast to koff1, we do not use a triplet-based logic here:
        # once strand exchange is initiated by Rad54 and Rad51 is displaced,
        # D-loop stability is assumed to depend on total invaded length,
        # not on the number of Rad51 triplets.
        #
        # We therefore precompute a simple inverse-length scaling:
        #
        #   factor(L) = koff2_lmin / L
        #
        # with clamping at 1.0 for small sizes, so that the adjustment never
        # makes koff2 larger than its base value.
        #
        # In practice:
        #   L <= koff2_lmin -> factor = 1.0
        #   L >  koff2_lmin -> factor = koff2_lmin / L
        #
        # This means:
        # - small D-loops keep the baseline koff2
        # - longer D-loops are progressively harder to disrupt
        #
        # The table index directly corresponds to D-loop size in nt.
        koff2_lmin = int(koff2_lmin)
        if koff2_lmin <= 0:
            raise ValueError("koff2_lmin must be a strictly positive integer.")

        self._koff2_adj_table: tuple[float, ...] = tuple(
            1.0 if L <= koff2_lmin else (koff2_lmin / L)
            for L in range(self.size + 1)
        )

        # =====================================================================
        # Public + private mutable runtime state
        # =====================================================================
        self._reset_runtime_state()

    # -------------------------------------------------------------------------
    # Runtime state initialization / reset
    # -------------------------------------------------------------------------

    def _reset_runtime_state(self) -> None:
        """
        Reset all per-replicate mutable state.

        This is the state that must be fresh for every simulation replicate.
        Shared template data is intentionally untouched.
        """


        # ---------------------------------------------------------------------
        # Open / blocked k-mer sites
        # ---------------------------------------------------------------------
        self._blocked_counts: UInt16Array   = np.zeros(self.n_kmer_sites, dtype=np.uint16)
        self._open_sites_mask: BoolArray    = np.zeros(self.n_kmer_sites, dtype=np.bool_)
        self._open_sites: UInt32Array       = self.kmer_sites.copy()

        # ---------------------------------------------------------------------
        # Position / viewpoint
        # ---------------------------------------------------------------------
        self.current_bin_id: int = self.dsb_bin_id
        self.viewpoint: FloatArray = np.zeros(0, dtype=np.float64)
        self.location_type: str = "cis"

        if self.hicmap.shape[0] > 0:
            self.current_bin_id = self.dsb_bin_id
            self.viewpoint = self.hicmap[self.dsb_bin_id, :].copy()


        self.current_bin_id: int = self.dsb_bin_id
        self.location_type: str = "cis"

        if self.hicmap.shape[0] > 0:
            self.viewpoint = self.hicmap[self.dsb_bin_id, :]
            self.viewpoint_cumsum = self.hicmap_cumsum[self.dsb_bin_id, :].copy()
        else:
            self.viewpoint = np.zeros(0, dtype=np.float64)
            self.viewpoint_cumsum = np.zeros(0, dtype=np.float64)

        # _kw_buf / _kcw_buf are sized in setup_shared_data and shared across replicates;
        # they are write buffers so they must NOT be shared — re-allocate per replicate.
        n_kmer = self.n_kmer_sites
        self._kw_buf: FloatArray = np.empty(n_kmer, dtype=np.float64)
        self._kcw_buf: FloatArray = np.empty(n_kmer, dtype=np.float64)

        # ---------------------------------------------------------------------
        # Fragments / D-loops
        # ---------------------------------------------------------------------
        self._fragment_ids: IndexedSet          = IndexedSet()
        self.fragments: dict[int, fg.Fragment]  = {}
        self.n_fragments: int                   = 0

        self._dloop_ids: IndexedSet             = IndexedSet()
        self.dloops: dict[int, dl.Dloop]        = {}
        self.n_dloops: int                      = 0

        self._start_to_end: dict[int, int]      = {}
        self._extending: IndexedSet             = IndexedSet()
        self._dloop_ready: IndexedSet           = IndexedSet()
        self.n_extending: int                   = 0
        self.n_dloop_ready: int                 = 0

        # ---------------------------------------------------------------------
        # Occupancy tracker
        # ---------------------------------------------------------------------
        self.occupancy: oc.Occupancy = oc.Occupancy(
            n_tp=self._n_timepoints,
            capture=self._capture_every,
            flt_size=self.size,
            flt_name=self.name,
        )

        # ---------------------------------------------------------------------
        # RAD54 / RDH54 placement
        # ---------------------------------------------------------------------
        self.n_rad54: int                       = 0
        self.n_rdh54: int                       = 0
        self.rad54_footprint: int               = 0

        self.prot54_locked_sites: UInt32Array   = np.array([], dtype=np.uint32)
        self.prot54_matrix: UInt32Array         = np.array([], dtype=np.uint32)
        self.rad54_matrix: UInt32Array          = np.array([], dtype=np.uint32)
        self.rdh54_matrix: UInt32Array          = np.array([], dtype=np.uint32)

        self.prot54_3_prime_array: UInt32Array  = np.array([], dtype=np.uint32)
        self.prot54_5_prime_array: UInt32Array  = np.array([], dtype=np.uint32)
        self.rad54_3_prime_array: UInt32Array   = np.array([], dtype=np.uint32)
        self.rad54_5_prime_array: UInt32Array   = np.array([], dtype=np.uint32)
        self.rdh54_3_prime_array: UInt32Array   = np.array([], dtype=np.uint32)
        self.rdh54_5_prime_array: UInt32Array   = np.array([], dtype=np.uint32)

        self._prot54_3_prime_set: set[int]      = set()
        self._prot54_5_prime_set: set[int]      = set()
        self._rad54_3_prime_set: set[int]       = set()
        self._rad54_5_prime_set: set[int]       = set()
        self._rdh54_3_prime_set: set[int]       = set()
        self._rdh54_5_prime_set: set[int]       = set()

    # -------------------------------------------------------------------------
    # Template finalization helpers
    # -------------------------------------------------------------------------

    def freeze_shared_arrays(self) -> None:
        """
        Mark shared arrays as read-only once the template is fully initialized.

        This does not make Python typing immutable, but it prevents accidental
        in-place mutation of the large shared NumPy arrays.
        """
        self.sites.setflags(write=False)
        self.kmer_sites.setflags(write=False)

        if self.hicmap.size > 0:
            self.hicmap.setflags(write=False)

        if self.hicmap_cumsum.size > 0:
            self.hicmap_cumsum.setflags(write=False)

        if self.kmer_bin_count_matrix.size > 0:
            self.kmer_bin_count_matrix.setflags(write=False)

        for container in (self.kmers_index, self.kmers_locus_index):
            for value in container.values():
                if isinstance(value, np.ndarray):
                    value.setflags(write=False)
                else:
                    for arr in value.values():
                        if isinstance(arr, np.ndarray):
                            arr.setflags(write=False)
    # -------------------------------------------------------------------------
    # Shared-data setters
    # -------------------------------------------------------------------------
    def setup_shared_data(
            self,
            *,
            kmerus: NpzFile,
            hicmap: FloatArray,
            dsb_bin_id: int,
    ) -> None:
        """
        Initialize all shared/template data required before spawning replicates.
        Must be called exactly once on the template filament, before freeze_shared_arrays().

        Precomputes:
          - kmer_bin_count_matrix : (n_kmer_sites, n_bins) raw occurrence counts, float64
          - hicmap                : (n_bins, n_bins) raw Hi-C contact values, float64
          - hicmap_cumsum         : (n_bins, n_bins) row-wise cumulative sums of hicmap,
                                    used for O(1) viewpoint update on bin transitions
        """

        # --- K-mer index and raw count matrix ---
        kmer_arrays = [kmerus[kmer] for kmer in self.kmers_list]
        self._build_kmer_indices(kmer_arrays)

        all_keys = ["".join(k) for k in product("atcg", repeat=self.ksize)]
        all_keys.sort()
        kmer2index = {kmer: i for i, kmer in enumerate(all_keys)}
        submatrix_index = np.array(
            [kmer2index[kmer] for kmer in self.kmers_list], dtype=np.int32
        )

        # Raw counts — no normalization: biological weighting is done at sampling time
        # via the joint P(b) x P(k|b) factorization (scenario C).
        self.kmer_bin_count_matrix = np.asarray(
            kmerus["matrix"][submatrix_index],
            dtype=np.float64,
        )

        # --- Hi-C map and precomputed row cumsums ---
        self.hicmap = np.asarray(hicmap, dtype=np.float64)
        self.dsb_bin_id = int(dsb_bin_id)

        # Precompute cumulative sums for every viewpoint row once.
        # At runtime, move() simply slices hicmap_cumsum[new_bin_id]
        # instead of recomputing cumsum from scratch.
        self.hicmap_cumsum = np.cumsum(self.hicmap, axis=1)  # (n_bins, n_bins), float64

        # --- Initialize viewpoint for DSB bin ---
        self.current_bin_id = self.dsb_bin_id
        self.viewpoint = self.hicmap[self.dsb_bin_id, :]
        self.viewpoint_cumsum = self.hicmap_cumsum[self.dsb_bin_id, :].copy()

        # --- Per-replicate working buffers (sized once here, reused across replicates) ---
        n_kmer = self.kmer_bin_count_matrix.shape[0]
        self._kw_buf = np.empty(n_kmer, dtype=np.float64)
        self._kcw_buf = np.empty(n_kmer, dtype=np.float64)

    # -------------------------------------------------------------------------
    # Replicate constructor
    # -------------------------------------------------------------------------

    def spawn_replicate(self) -> "Filament":
        """
        Create a fresh per-simulation replicate.

        Shared template data is reused by reference.
        Mutable runtime state is fully reinitialized.

        This is intentionally not a generic deep copy.
        """
        new = object.__new__(Filament)

        # =====================================================================
        # Public shared / template data (shared by reference)
        # =====================================================================
        new.name = self.name
        new.sequence = self.sequence
        new.size = self.size

        new.ksize = self.ksize
        new.kmer_spacing = self.kmer_spacing
        new.n_kmer_sites = self.n_kmer_sites

        new.sites = self.sites
        new.kmer_sites = self.kmer_sites
        new.kmers_list = self.kmers_list
        new.kmers_index = self.kmers_index
        new.kmers_locus_index = self.kmers_locus_index
        new.kmer_bin_count_matrix = self.kmer_bin_count_matrix
        new.hicmap = self.hicmap
        new.hicmap_cumsum = self.hicmap_cumsum
        new.dsb_bin_id = self.dsb_bin_id

        # =====================================================================
        # Private shared / config (shared by value/reference)
        # =====================================================================
        new._n_timepoints = self._n_timepoints
        new._capture_every = self._capture_every
        new._koff1_adj_table = self._koff1_adj_table
        new._koff2_adj_table = self._koff2_adj_table


        # =====================================================================
        # Fresh mutable runtime state
        # =====================================================================
        new._reset_runtime_state()

        return new

    def _build_kmer_indices(
            self,
            kmer_arrays: list[NDArray],
    ) -> None:
        """
        Build the two shared k-mer lookup structures in a single pass.

        Update 2 attributes of Filament:

        - kmers_index:
            kmer -> raw occurrence array
        - kmers_locus_index:
            kmer -> (chr_id, bin_id) -> array of shape (n, 2)
            where each row is [strand, position]

        Notes
        -----
        The secondary locus index is designed for fast runtime lookup in
        `get_kmer_locus()`, avoiding repeated boolean masking during the simulation.
        """
        kmers_index: dict[str, NDArray] = {}
        kmers_locus_index: dict[str, dict[tuple[int, int], NDArray]] = {}

        for kmer, arr in zip(self.kmers_list, kmer_arrays):
            arr = np.asarray(arr)
            kmers_index[kmer] = arr

            if arr.size == 0:
                kmers_locus_index[kmer] = {}
                continue

            # Expected columns:
            #   0 -> chr_id
            #   1 -> strand
            #   2 -> position
            #   3 -> bin_id
            chr_col = arr[:, 0].astype(np.int32, copy=False)
            str_col = arr[:, 1].astype(np.int32, copy=False)
            pos_col = arr[:, 2].astype(np.int32, copy=False)
            bin_col = arr[:, 3].astype(np.int32, copy=False)

            # Sort once by (chr_id, bin_id) so identical keys become contiguous.
            order = np.lexsort((bin_col, chr_col))

            chr_sorted = chr_col[order]
            bin_sorted = bin_col[order]
            str_sorted = str_col[order]
            pos_sorted = pos_col[order]

            # Find group boundaries.
            change = (
                    (chr_sorted[1:] != chr_sorted[:-1]) |
                    (bin_sorted[1:] != bin_sorted[:-1])
            )
            starts = np.empty(change.sum() + 1, dtype=np.int32)
            starts[0] = 0
            starts[1:] = np.flatnonzero(change) + 1
            ends = np.empty_like(starts)
            ends[:-1] = starts[1:]
            ends[-1] = arr.shape[0]

            grouped: dict[tuple[int, int], NDArray] = {}

            for start, end in zip(starts, ends):
                key = (int(chr_sorted[start]), int(bin_sorted[start]))
                grouped[key] = np.column_stack((
                    str_sorted[start:end],
                    pos_sorted[start:end],
                ))

            kmers_locus_index[kmer] = grouped

        self.kmers_index = kmers_index
        self.kmers_locus_index = kmers_locus_index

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


    def _get_kmer_locus(self, kmer: str, chr_id: int, bin_id: int) -> tuple[int, int]:
        """
        Return one random locus for a given k-mer in a given chromosome/bin group.

        This method uses the precomputed `kmers_locus_index` to avoid rebuilding
        boolean masks during the simulation.
        """

        grouped = self.kmers_locus_index.get(kmer)
        if grouped is None:
            raise ValueError(f"Kmer {kmer} not found in the index.")

        candidates = grouped.get((chr_id, bin_id))
        if candidates is None or candidates.shape[0] == 0:
            raise ValueError(
                f"No locus found for kmer={kmer!r}, chr_id={chr_id}, bin_id={bin_id}."
            )

        n = candidates.shape[0]
        idx = 0 if n == 1 else int(random.random() * n)

        row = candidates[idx]
        strand = int(row[0])
        pos = int(row[1])

        return strand, pos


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

        # Adjust koff2 by size-based stability factor; larger D-loops are harder to disrupt
        adj_prob: float = self._koff2_adj_table[dloop.size]
        rr = random.random()
        if rr >= adj_prob:
            return # disruption attempt failed due to size-based stability adjustment

        # TRACK PART
        tracker.counter["n_koff2"] += 1
        tracker.trajectories["n_bp_total"][t] -= dloop.size
        if dloop.donor_name != "H":
            tracker.trajectories[f"{dloop.donor_name}_n_bp_total"][t] -= dloop.size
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
        tracker.trajectories["n_bp_total"][t] += new_dloop.size
        if new_dloop.donor_name != "H":
            tracker.trajectories[f"{new_dloop.donor_name}_n_bp_total"][t] += new_dloop.size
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
            tracker.trajectories["n_bp_total"][t] -= frag.size
            if frag.donor_name != "H":
                tracker.trajectories[f"{frag.donor_name}_n_bp_total"][t] -= frag.size
                tracker.trajectories["n_bp_homologous"][t] -= frag.size
            else:
                tracker.trajectories["n_bp_genome_wide"][t] -= frag.size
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
            trajectories["n_bp_total"][t] += bp_delta
            if donor_name != "H":
                trajectories[f"{donor_name}_n_bp_total"][t] += homolog_delta
                trajectories["n_bp_homologous"][t] += homolog_delta
            else:
                trajectories["n_bp_genome_wide"][t] += hetero_delta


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

        # Looking at the size of the fragment, we can adjust the
        # koff1 probability using the precomputed table
        ajd_power: int = (fragment.size - self.ksize + 2) // 3  # ceil without math
        adj_prob: float = self._koff1_adj_table[ajd_power]

        rr = random.random()
        if rr >= adj_prob:
            return # no disruption this attempt

        # TRACK PART
        tracker.counter["n_koff1"] += 1
        tracker.trajectories["n_fragments"][t] -= 1
        tracker.trajectories["n_bp_total"][t] -= fragment.size
        if fragment.donor_name != "H":
            tracker.trajectories[f"{fragment.donor_name}_n_bp_total"][t] -= fragment.size
            tracker.trajectories["n_bp_homologous"][t] -= fragment.size
        else:
            tracker.trajectories["n_bp_genome_wide"][t] -= fragment.size

        self._remove_from_extending(fragment.uid)
        self._remove_from_dloop_ready(fragment.uid)
        self._remove_fragment(fragment.uid)

        self.update_open_sites_free(fragment.start, fragment.end)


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
            self,
            t: int,
            donors: list[dn.Donor],
            n_bins: int,
            bins_parsed: list[tuple[int, int]],
            tracker: tr.Tracker,
    ) -> None:
        """
        Sample one micro-homology seeding event using scenario C:

            P(bin, kmer) = P(bin) x P(kmer | bin)

        where:
          - P(bin)       ∝ hic(viewpoint, bin)          — spatial accessibility
          - P(kmer | bin) ∝ count(kmer, bin)             — local sequence availability

        Biological rationale
        --------------------
        The RAD51 nucleoprotein filament diffuses in nuclear space; the probability
        of contacting a given genomic bin is proportional to the Hi-C contact
        frequency from the DSB viewpoint (step 1).  Given that contact, the
        probability that a particular filament k-mer engages in strand invasion
        is proportional to how many matching sequences exist in that bin (step 2).
        If no open filament site has any occurrence in the contacted bin, the
        contact is non-productive and the event is rejected — this is physically
        correct: no homology search can succeed without a sequence match.

        Steps
        -----
        1. Sample a genomic bin b  ~  P(b) ∝ hic_viewpoint[b]
        2. Sample an open filament site k  ~  P(k|b) ∝ count(k, b)
        3. Resolve one exact genomic locus within (kmer, chr, bin)
        """

        open_sites = self._open_sites
        if open_sites.size == 0:
            return

        # ------------------------------------------------------------------
        # Step 1 — sample a genomic bin from the current Hi-C viewpoint
        # ------------------------------------------------------------------
        # viewpoint_cumsum is precomputed in move(); no allocation here.
        vp_cumu = self.viewpoint_cumsum
        vp_total = float(vp_cumu[-1])
        if vp_total <= 0.0:
            return

        x_bin = random.random() * vp_total
        bin_idx = min(
            int(np.searchsorted(vp_cumu, x_bin, side="right")),
            n_bins - 1,
        )

        # ------------------------------------------------------------------
        # Step 2 — sample an open filament site conditioned on the bin
        # ------------------------------------------------------------------
        # Restrict to open sites only: avoids wasting probability mass on
        # already-occupied positions.  Uses pre-allocated buffers.
        n_open = open_sites.size
        kw = self._kw_buf[:n_open]
        kcw = self._kcw_buf[:n_open]

        # Raw occurrence counts of each open k-mer in the selected bin.
        # No normalization needed: np.searchsorted handles unnormalized weights.
        np.take(self.kmer_bin_count_matrix[:, bin_idx], open_sites, out=kw)

        local_total = float(kw.sum())
        if local_total <= 0.0:
            # No open filament k-mer has any occurrence in this bin:
            # the contact is non-productive — reject this sampling attempt.
            return

        np.cumsum(kw, out=kcw)
        x_site = random.random() * kcw[-1]
        site_idx = min(
            int(np.searchsorted(kcw, x_site, side="right")),
            n_open - 1,
        )
        match = int(open_sites[site_idx])
        kmer = self.kmers_list[match]

        # ------------------------------------------------------------------
        # Step 3 — resolve one exact genomic locus for (kmer, chr, bin)
        # ------------------------------------------------------------------
        donor_chr, donor_bin = bins_parsed[bin_idx]
        donor_strand, donor_start = self._get_kmer_locus(
            kmer,
            chr_id=donor_chr,
            bin_id=donor_bin,
        )

        # ------------------------------------------------------------------
        # Build fragment
        # ------------------------------------------------------------------
        fragment = fg.Fragment(uid=match)
        fragment.creation_time = t
        fragment.start = match
        fragment.end = match + self.ksize - 1
        fragment.size = self.ksize
        fragment.donor_chr = donor_chr
        fragment.donor_strand = donor_strand
        fragment.donor_bin = donor_bin
        fragment.donor_start = donor_start
        fragment.donor_end = donor_start + self.ksize - 1
        fragment.donor_bin_key = f"{donor_chr}:{donor_bin}"

        for donor in donors:
            if donor.is_matched(fragment):
                fragment.donor_name = donor.name
                fragment.is_homologous = True
                break

        # ------------------------------------------------------------------
        # Tracking
        # ------------------------------------------------------------------
        tracker.counter["n_kon"] += 1
        tracker.trajectories["n_fragments"][t] += 1
        tracker.trajectories["n_bp_total"][t] += fragment.size

        if fragment.donor_name != "H":
            tracker.trajectories[f"{fragment.donor_name}_n_bp_total"][t] += fragment.size
            tracker.trajectories["n_bp_homologous"][t] += fragment.size
        else:
            tracker.trajectories["n_bp_genome_wide"][t] += fragment.size

        self._add_fragment(fragment)
        self._add_to_extending(fragment.uid)
        self.update_open_sites_fill(fragment.start, fragment.end)

    def move(self, new_bin_id: int, force: bool = False) -> None:
        """
        Relocate the filament viewpoint to a new Hi-C bin.

        Updates current_bin_id, viewpoint, and viewpoint_cumsum.
        viewpoint_cumsum is a pre-sliced row of hicmap_cumsum, so this
        operation is O(n_bins) copy — no matrix multiply, no cumsum recompute.

        The old kmer_weights / kmer_hic_cumsum are no longer needed:
        scenario C samples the bin first (from viewpoint_cumsum) then the
        k-mer conditionally (from the count matrix column), so there is no
        joint precomputation required at move time.
        """
        if new_bin_id == self.current_bin_id and not force:
            return

        self.current_bin_id = new_bin_id
        self.viewpoint = self.hicmap[new_bin_id, :]
        self.viewpoint_cumsum = self.hicmap_cumsum[new_bin_id, :].copy()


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
                tracker.trajectories["n_bp_total"][t] -= v.size
                if v.donor_name != "H":
                    tracker.trajectories[f"{v.donor_name}_n_bp_total"][t] -= v.size
                    tracker.trajectories["n_bp_homologous"][t] -= v.size
                else:
                    tracker.trajectories["n_bp_genome_wide"][t] -= v.size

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
                tracker.trajectories["n_bp_total"][t] -= v.size
                if v.donor_name != "H":
                    tracker.trajectories[f"{v.donor_name}_n_bp_total"][t] -= v.size
                    tracker.trajectories["n_bp_homologous"][t] -= v.size
                else:
                    tracker.trajectories["n_bp_genome_wide"][t] -= v.size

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
                    tracker.trajectories["n_bp_total"][t] -= dlp.size
                    if dlp.donor_name != "H":
                        tracker.trajectories[f"{dlp.donor_name}_n_bp_total"][t] -= dlp.size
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


    # ------------------------------------------
    # Updater methods
    # ------------------------------------------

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
        """Decrement the blocking counter on [left, right)."""
        if left >= right:
            return

        self._blocked_counts[left:right] -= 1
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