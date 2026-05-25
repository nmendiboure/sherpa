""" Filament class"""

import random
from collections import OrderedDict
from itertools import product
from typing import Final

import numpy as np
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray

import sherpa.classes.dloop as dl
import sherpa.classes.donor as dn
import sherpa.classes.fragment as fg
import sherpa.classes.genome as gn
import sherpa.classes.occupancy as oc
import sherpa.classes.tracker as tr
from sherpa.classes.indexset import IndexedSet

DEFAULT_WIDTH   = 1920
DEFAULT_HEIGHT  = 1080
# Rad51 monomer footprint on ssDNA; 3 nt is the canonical value from
# crystal/single-molecule work (Galletto et al., Nature 2006; Hilario et al.,
# PNAS 2009).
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

        "kmer_hic_cumsum",
        "kmer_weights",

        "fragments",
        "dloops",
        "n_fragments",
        "n_dloops",
        "n_extending",
        "n_dloop_ready",

        "occupancy",

        # 5' resection. resection_front is the lowest exposed nt index
        # (SHERPA convention: 0 = 5', size-1 = 3'/DSB); starts at
        # size - resec_initial and DECREASES toward 0. _resec_acc is the
        # fractional carry-over (same scheme as the r_ext accumulator).
        "resection_front",
        "_resec_acc",

        "n_rad54",
        "n_rdh54",
        "rad54_footprint",
        "prot54_locked_sites",
        # rad54_matrix / rdh54_matrix are kept because simulation.py serialises
        # them in the occupancy npz; everything else derivable from them was
        # removed (3 used reads were `rdh54_3_prime_array`, `_rad54_3_prime_set`,
        # `_rdh54_5_prime_set` — the only ones still produced below).
        "rad54_matrix",
        "rdh54_matrix",
        "rdh54_3_prime_array",

        # =====================================================================
        # Private shared / config
        # =====================================================================
        "_n_timepoints",
        "_capture_every",
        "_koff1_adj_table",
        "_koff2_adj_table",
        # Capacity of the per-replicate LRU cache holding the
        # (kmer_hic_cumsum, kmer_weights) pair for each visited bin. Useful
        # when the filament revisits cis bins (common during warm-up and
        # when the cis pool is small); set to 0 to disable.
        "_move_cache_capacity",

        # =====================================================================
        # Private per-replicate mutable helpers
        # =====================================================================
        "_blocked_counts",
        "_open_sites_mask",
        "_open_sites",
        "_n_open",
        "_open_sites_dirty",

        "_kw_buf",
        "_kcw_buf",

        "_move_cache",

        "_fragment_ids",
        "_dloop_ids",
        "_start_to_end",
        "_extending",
        "_dloop_ready",

        "_rad54_3_prime_set",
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
        move_cache_capacity: int = 4,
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
        self._move_cache_capacity: int = max(0, int(move_cache_capacity))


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
        #
        # NOTE: the per-triplet exponential decay is *phenomenological* —
        # there is no direct biophysical measurement of Rad51 filament
        # disruption rate as a function of length. The form is chosen for
        # smooth cooperativity and identifiability; koff1_adj is treated as
        # a free parameter calibrated against experimental ECDFs.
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
        #
        # NOTE: the 1/L scaling is *phenomenological*. The qualitative
        # length-dependence of D-loop stability is supported in vivo
        # (Piazza et al., Cell 2017; Wright et al., 2020) but the exact
        # functional form is not measured. koff2_lmin is calibrated.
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
        # Position / viewpoint
        # ---------------------------------------------------------------------
        self.current_bin_id: int = self.dsb_bin_id
        self.viewpoint: FloatArray = np.zeros(0, dtype=np.float64)

        if self.hicmap.shape[0] > 0:
            self.current_bin_id = self.dsb_bin_id
            self.viewpoint = self.hicmap[self.dsb_bin_id, :].copy()

        # ---------------------------------------------------------------------
        # Open / blocked k-mer sites
        # ---------------------------------------------------------------------
        self._blocked_counts: UInt16Array   = np.zeros(self.n_kmer_sites, dtype=np.uint16)
        self._open_sites_mask: BoolArray    = np.zeros(self.n_kmer_sites, dtype=np.bool_)
        self._open_sites: UInt32Array       = self.kmer_sites.copy()
        # n_open is the size of _open_sites; tracked incrementally so we can answer
        # get_population_sizes() without rebuilding the index array.
        # _open_sites_dirty marks that _open_sites itself is stale and must be
        # rebuilt from the mask before the next *read* (kmer_sampling).
        self._n_open: int                   = int(self.n_kmer_sites)
        self._open_sites_dirty: bool        = True

        # ---------------------------------------------------------------------
        # move() LRU cache: bin_id -> (kmer_hic_cumsum_copy, kmer_weights_copy).
        # Each entry costs ~ n_kmer * n_bins * 8 bytes (cumsum) + n_kmer * 8.
        # Amortises the O(n_kmer × n_bins) cumsum on bin revisits.
        # ---------------------------------------------------------------------
        self._move_cache: OrderedDict[int, tuple[FloatArray, FloatArray]] = OrderedDict()

        # ---------------------------------------------------------------------
        # K-mer dynamic weights and working buffers
        # ---------------------------------------------------------------------
        if self.kmer_bin_count_matrix.size > 0:
            n_kmers, n_bins = self.kmer_bin_count_matrix.shape
            self.kmer_hic_cumsum: FloatArray = np.empty((n_kmers, n_bins), dtype=np.float64)
        else:
            self.kmer_hic_cumsum             = np.zeros((0, 0), dtype=np.float64)

        self.kmer_weights: FloatArray          = np.zeros(self.n_kmer_sites, dtype=np.float64)
        self._kw_buf: FloatArray                    = np.empty(self.n_kmer_sites, dtype=np.float64)
        self._kcw_buf: FloatArray                   = np.empty(self.n_kmer_sites, dtype=np.float64)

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

        # 5' resection state. Default = 0 (fully exposed, legacy). Simulation
        # overrides this to (size - resec_initial) before the first
        # update_open_sites_full() when r_resec > 0.
        self.resection_front: int = 0
        self._resec_acc: float    = 0.0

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
        self.rad54_matrix: UInt32Array          = np.array([], dtype=np.uint32)
        self.rdh54_matrix: UInt32Array          = np.array([], dtype=np.uint32)
        self.rdh54_3_prime_array: UInt32Array   = np.array([], dtype=np.uint32)

        # Only the two sets actually queried in the hot path are retained:
        # _rad54_3_prime_set in _extension_rad51 (3' rad54 = end-of-extension
        # landmark) and _rdh54_5_prime_set in _extension_rad51 / 5'-side stop.
        self._rad54_3_prime_set: set[int]       = set()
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
            hic_epsilon: float = 0.0,
    ) -> None:
        """
        Initialize all shared/template data required before spawning replicates.

        This method should be called exactly once on the template filament.
        """

        # --- k-mer index + occurrence matrix ---
        kmer_arrays = [kmerus[kmer] for kmer in self.kmers_list]

        self._build_kmer_indices(kmer_arrays)

        all_keys = ["".join(k) for k in product("atcg", repeat=self.ksize)]
        all_keys.sort()
        kmer2index = {kmer: i for i, kmer in enumerate(all_keys)}
        submatrix_index = np.array([kmer2index[kmer] for kmer in self.kmers_list], dtype=np.int32)

        self.kmer_bin_count_matrix = np.asarray(
            kmerus["matrix"][submatrix_index],
            dtype=np.float64,
        )

        # --- Hi-C / DSB ---
        H = np.asarray(hicmap, dtype=np.float64)

        if hic_epsilon > 0.0:
            s = H.sum(axis=1)
            S = s.sum()
            if S > 0.0:
                # Build a rank-1 background matrix from marginal coverage:
                # B[i,j] = s_i * s_j / S is the expected contact count under bin independence.
                # This gives structurally active bins a higher background than sequencing deserts,
                # so stochastic zeros near rich regions get a small non-zero floor
                # while true structural zeros (s_i ≈ 0) remain negligible.
                B = np.outer(s, s) / S
                zero_mask = (H == 0)
                H[zero_mask] = hic_epsilon * B[zero_mask]

        self.hicmap = H
        self.dsb_bin_id = int(dsb_bin_id)
        self.current_bin_id = self.dsb_bin_id
        self.viewpoint = self.hicmap[self.dsb_bin_id, :].copy()

        # --- Working buffers derived from shared data ---
        n_kmer, n_bins = self.kmer_bin_count_matrix.shape
        self.kmer_hic_cumsum = np.empty((n_kmer, n_bins), dtype=np.float64)
        self.kmer_weights = np.zeros(n_kmer, dtype=np.float64)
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
        new.dsb_bin_id = self.dsb_bin_id

        # =====================================================================
        # Private shared / config (shared by value/reference)
        # =====================================================================
        new._n_timepoints = self._n_timepoints
        new._capture_every = self._capture_every
        new._koff1_adj_table = self._koff1_adj_table
        new._koff2_adj_table = self._koff2_adj_table
        new._move_cache_capacity = self._move_cache_capacity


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

    def _unblock_interval(self, left: int, right: int) -> None:
        """Decrement the blocking counter on [left, right). Symmetric to
        _block_interval; the caller must guarantee the interval was previously
        blocked exactly once at every position (else the uint16 counter
        underflows)."""
        if left >= right:
            return
        self._blocked_counts[left:right] -= 1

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

    def _kmer_boundary_from_resec(self, front_idx: int) -> int:
        """
        K-mer site boundary induced by the 5' resection front.

        A k-mer at site i covers nt [i, i+ksize-1] and is fully on exposed
        ssDNA iff i >= front_idx. So sites [0, front_idx) are blocked and
        [front_idx, n_kmer_sites) are exposed. Clamped to [0, n_kmer_sites].
        """
        if front_idx <= 0:
            return 0
        if front_idx >= self.n_kmer_sites:
            return self.n_kmer_sites
        return front_idx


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
        """Refresh the boolean mask of open k-mer sites.

        The boolean mask is kept up to date on every fill / free / extension /
        full-rebuild. The flat index array `_open_sites` and its size `_n_open`
        are only used by kmer_sampling and get_population_sizes, so we defer
        their reconstruction to a single materialization per simulation step.
        """
        np.equal(self._blocked_counts, 0, out=self._open_sites_mask)
        self._open_sites_dirty = True

    def _materialize_open_sites(self) -> np.ndarray:
        """Return the flat index array of open k-mer sites, rebuilding if stale.

        Also refreshes `_n_open` while we're scanning the mask, so callers
        like get_population_sizes can read it without a second pass.
        """
        if self._open_sites_dirty:
            # kmer_sites is np.arange(n_kmer_sites, uint32); fancy-indexing it
            # with the boolean mask preserves the uint32 dtype and avoids the
            # int64 cast that np.flatnonzero would force.
            self._open_sites = self.kmer_sites[self._open_sites_mask]
            self._n_open = self._open_sites.size
            self._open_sites_dirty = False
        return self._open_sites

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
        tracker.remove_dloop(t, dloop.donor_id, dloop.size)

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
            # Two mismatches are too close (gap <= mismatch_gap): the D-loop
            # cannot include either of them.
            #
            # Example with mm_gap=4, mismatches=[10, 13, 80]:
            #   diff = [3, 67] → pair [10,13] is blocking (3 <= 4)
            #   [-1] picks the rightmost blocking pair (last one Rad54 sweeps
            #   through when travelling from fragment.end toward 5')
            #   dloop_start must be AFTER position 13 (the 3' mismatch of the
            #   pair), not after position 10 (the 5' one) — otherwise 13 would
            #   still be inside the D-loop.
            #
            #   mismatches[stop_idx]     = 10  ← 5' mismatch of the pair
            #   mismatches[stop_idx + 1] = 13  ← 3' mismatch of the pair
            #   dloop_start              = 14  ← one past the 3' mismatch ✓
            stop_idx = np.where(diff_mismatches <= mismatch_gap)[0][-1]
            dloop_start = mismatches[stop_idx + 1] + 1
            dloop_size = fragment.end - dloop_start + 1
            if dloop_size <= 0:
                return  # blocking pair is right at the 3' end — no viable D-loop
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
            donor_bin_idx=fragment.donor_bin_idx,
            donor_id=fragment.donor_id,
        )

        #  TRACK PART
        tracker.add_dloop(t, new_dloop.donor_id, new_dloop.size)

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
            "type": tracker.donor_name_of(new_dloop.donor_id),
        }
        tracker.dloops[new_dloop.uid] = tracked_dloop

        # Sweep the fragments swallowed by the new D-loop: free their blocked
        # ranges incrementally, then block the D-loop's own range. We bypass
        # update_open_sites_free / update_open_sites_fill so the open-sites
        # mask is refreshed only ONCE at the end, instead of one full rebuild
        # via update_open_sites_full (O(n_kmer_sites) zero-fill + replay of
        # every remaining obstacle).
        for f_uid in [
            uid for uid, frag in self.fragments.items()
            if roadblock <= frag.start < new_dloop.end
        ]:
            frag = self.fragments[f_uid]
            tracker.remove_fragment(t, frag.donor_id, frag.size)
            self._remove_from_extending(f_uid)
            self._remove_from_dloop_ready(f_uid)
            left, right = self._get_blocked_interval(frag.start, frag.end)
            self._unblock_interval(left, right)
            self._remove_fragment(f_uid)

        # Register the new D-loop and block its range.
        self._add_dloop(new_dloop)
        left, right = self._get_blocked_interval(new_dloop.start, new_dloop.end)
        self._block_interval(left, right)

        tracker.counter["n_kdloop"] += 1
        self._refresh_open_sites_from_counts()

    def _extension_rad51(
        self,
        fragment: fg.Fragment,
        genome: gn.Genome,
        tracker: tr.Tracker,
        t: int,
        mismatch_gap: int,
        obstacles,
        max_nt: int,
    ) -> None:
        """Per-fragment worker for extend_all_processively.

        Add up to ``max_nt`` nt to one fragment, stopping at the first
        obstacle (Rad54, Rdh54, mismatch beyond ``mismatch_gap``, donor
        end, filament end). Writes the stop reason on
        ``fragment.edge_reason`` and, for OBSTACLE, the blocking position
        on ``fragment.edge_position``.

        Mismatch policy: an isolated mismatch is tolerated, a second
        mismatch within ``mismatch_gap`` nt of the previous one breaks
        the extension. This captures the ~3-bp resolution of Rad51
        heteroduplex rejection measured in yeast (Qi et al., Cell 2015,
        "DNA sequence alignment by microhomology sampling").
        """

        # Reset stop state — overwritten below if extension hits a wall.
        fragment.edge_reason   = fg.EdgeReason.NONE
        fragment.edge_position = -1

        if max_nt <= 0:
            return

        donor_seq               = genome.chr_sequences[fragment.donor_chr][fragment.donor_strand]
        donor_chr_seq_size      = len(donor_seq)

        rdh54_5_prime: set[int] = self._rdh54_5_prime_set
        rad54_3_prime: set[int] = self._rad54_3_prime_set

        fragment_pos : int      = fragment.end
        donor_pos : int         = fragment.donor_end

        flt_seq: str            = self.sequence
        flt_size: int           = self.size

        # accumulate bp increments outside the inner loop; donor branching is
        # done once at the end via Tracker.add_bp().
        bp_delta = 0
        n_added  = 0

        while n_added < max_nt:
            fragment_pos += 1
            donor_pos += 1

            if fragment_pos in obstacles:
                fragment.edge_reason   = fg.EdgeReason.OBSTACLE
                fragment.edge_position = fragment_pos
                break

            if fragment_pos in rdh54_5_prime:
                fragment.edge_reason = fg.EdgeReason.RDH54
                break

            if donor_pos >= donor_chr_seq_size:
                fragment.edge_reason = fg.EdgeReason.DONOR_END
                break

            if fragment_pos >= flt_size:
                fragment.edge_reason = fg.EdgeReason.FILAMENT_END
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
                        fragment.edge_reason = fg.EdgeReason.MISMATCH
                        break

            fragment.size += 1
            fragment.end = fragment_pos
            fragment.donor_end = donor_pos
            bp_delta += 1
            n_added  += 1

            if fragment_pos in rad54_3_prime:
                fragment.edge_reason = fg.EdgeReason.RAD54
                break

        # Single bulk update via the Tracker helper (no-op if bp_delta == 0).
        tracker.add_bp(t, fragment.donor_id, bp_delta)

    def extend_all_processively(
        self,
        genome: gn.Genome,
        tracker: tr.Tracker,
        t: int,
        mismatch_gap: int,
        r_ext: float,
        dt_minutes: float,
    ) -> None:
        """
        Step-level orchestrator: advance every extensible fragment by
        r_ext * dt nucleotides, using :meth:`_extension_rad51` as worker.

        Rad51 elongation is modelled as a deterministic continuous process
        of velocity r_ext (nt/min). Each fragment carries a fractional
        accumulator ``ext_acc`` so the scheme is unbiased regardless of dt:
        whenever r_ext * dt / 60 is non-integer, the per-step nt budget
        alternates between floor and ceil so the long-run mean exactly
        matches r_ext (e.g. r_ext=45 nt/min, dt=2s -> 1.5 nt/step -> 1,2,1,2).

        Each call that actually adds bp increments ``tracker.counter["n_kext"]``.
        """
        n_extending: int = self.n_extending
        if n_extending == 0:
            return

        nt_per_step: float = r_ext * dt_minutes
        if nt_per_step <= 0.0:
            return

        obstacles = self._start_to_end.keys()

        # Snapshot the uids: _extension_rad51 may leave a fragment in a
        # structural-stop state which we remove right after, so mutating
        # the IndexedSet during iteration is safe via the snapshot.
        for fragment_id in list(self._extending):
            fragment = self.fragments[fragment_id]

            # Carry-over stop reason from a previous step.
            reason = fragment.edge_reason
            if reason != fg.EdgeReason.NONE:
                if reason == fg.EdgeReason.OBSTACLE:
                    if fragment.edge_position in obstacles:
                        # Obstacle still there: freeze the accumulator so
                        # we don't "buffer" nt while the fragment cannot move.
                        continue
                    fragment.edge_reason   = fg.EdgeReason.NONE
                    fragment.edge_position = -1
                else:
                    # RAD54/RDH54/DONOR_END/...: structural; leave the pool.
                    self._remove_from_extending(fragment.uid)
                    continue

            # Processive accumulator: floor(acc + r_ext*dt) gives the integer
            # nt budget for this step; the fractional remainder is carried
            # over. Fast-path: when acc + nt_per_step < 1 we skip the worker
            # call entirely (no obstacles dereferenced, no bookkeeping).
            fragment.ext_acc += nt_per_step
            max_nt = int(fragment.ext_acc)
            if max_nt <= 0:
                continue
            fragment.ext_acc -= max_nt

            fragment_initial_size = fragment.size
            self._extension_rad51(
                fragment, genome, tracker, t, mismatch_gap, obstacles,
                max_nt=max_nt,
            )

            if fragment.size > fragment_initial_size:
                tracker.counter["n_kext"] += 1
                old_end = fragment.start + fragment_initial_size - 1
                new_end = fragment.end
                self._start_to_end[fragment.start] = new_end
                self.update_open_sites_on_extension(fragment.start, old_end, new_end)

            if fragment.edge_reason == fg.EdgeReason.RAD54:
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

        best_type = "0"
        best_pos = 0
        best_start = 0

        # --- Obstacle 1: RDH54 protein ---
        arr = self.rdh54_3_prime_array
        if arr.size > 0:
            idx = int(np.searchsorted(arr, s, side="right")) - 1
            if idx >= 0:
                pos = int(arr[idx])
                best_type = "rdh54"
                best_pos = pos
                best_start = pos + 1

        # --- Obstacle 2: previous D-loop ---
        dloop_pos = max(
            (dlp.end for dlp in self.dloops.values() if dlp.end <= s),
            default=None,
        )
        if dloop_pos is not None and dloop_pos > best_pos:
            best_type = "dloop"
            best_pos = int(dloop_pos)
            best_start = int(dloop_pos) + 1

        # --- Obstacle 3: donor start ---
        if donor_start - s < 0:
            pos = s - donor_start
            if pos > best_pos:
                best_type = "donor_0"
                best_pos = int(pos)
                best_start = int(pos)

        return best_start, best_pos, best_type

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
        tracker.remove_fragment(t, fragment.donor_id, fragment.size)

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

        # n_free is the number of kmers we can bind on the free portion of the NPF.
        # But we need to divide it by the ksize to get the number of free possible kmers.
        # Actually, if we had been the most precise, we should have take into account
        # every overlapping possibilities, especially when the length of open_sites is becoming lower.
        # But it would have take lot of compute time for a very small gain in precision (see previous commit).
        # So n_free will remain an 'average' value of the number of kmers we can ideally bind.
        # Materializing here makes the materialization "free" for the kmer_sampling
        # calls that may follow in the same step (they read the cached array).
        open_sites = self._materialize_open_sites()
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
        tracker: tr.Tracker
    ) -> None:

        """Sample a kmer on the filament"""
        if self._n_open == 0:
            return
        open_sites: np.ndarray = self._materialize_open_sites()

        # --- 1) Choose which k-mer to use, restricted to open sites ---
        n_open = self._n_open
        kw = self._kw_buf[:n_open]
        kcw = self._kcw_buf[:n_open]

        np.take(self.kmer_weights, open_sites, out=kw)
        np.cumsum(kw, out=kcw)
        total = float(kcw[-1])
        if total <= 0.0:
            return

        x1 = random.random() * total
        idx = min(int(np.searchsorted(kcw, x1, side="right")), n_open - 1)
        match = int(open_sites[idx])
        kmer = self.kmers_list[match]

        # --- 2) Choose the donor bin (which bin / locus) for this k-mer ---

        row_cumu = self.kmer_hic_cumsum[match]
        row_total = float(row_cumu[-1])
        if row_total <= 0.0:
            return

        x2 = random.random() * row_total
        bin_idx = np.searchsorted(row_cumu, x2, side="right")
        bin_idx = min(int(bin_idx), n_bins - 1)

        # Optional safety (should rarely trigger if row_total > 0)
        if self.kmer_bin_count_matrix[match, bin_idx] == 0:
            return

        donor_chr, donor_bin = bins_parsed[bin_idx]
        donor_strand, donor_start = self._get_kmer_locus(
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
        fragment.donor_bin_idx      = bin_idx
        fragment.donor_start        = donor_start
        fragment.donor_end          = donor_start + self.ksize - 1
        fragment.donor_bin_key      = f"{donor_chr}:{donor_bin}"

        for donor in donors:
            if donor.is_matched(fragment):
                fragment.donor_id       = donor.id
                fragment.is_homologous  = True
                break

        # TRACK PART
        tracker.counter["n_kon"] += 1
        tracker.add_fragment(t, fragment.donor_id, fragment.size)

        self._add_fragment(fragment)
        self._add_to_extending(fragment.uid)

        # update the open sites
        self.update_open_sites_fill(fragment.start, fragment.end)

    def move(self, new_bin_id: int, force: bool = False) -> None:
        """
        Move the filament viewpoint to a new Hi-C bin.

        Updates current_bin_id, viewpoint, and the k-mer probability arrays
        (kmer_hic_cumsum + kmer_weights). On revisit, the precomputed pair
        is restored from a small LRU cache to skip the O(n_kmer * n_bins)
        cumsum; the cache is bypassed when capacity is 0.
        """

        if new_bin_id == self.current_bin_id and not force:
            return

        self.current_bin_id = new_bin_id
        self.viewpoint = self.hicmap[new_bin_id, :]

        cached = self._move_cache.get(new_bin_id)
        if cached is not None:
            # Hit: restore in-place into the existing buffers and mark LRU-fresh.
            self.kmer_hic_cumsum[...] = cached[0]
            self.kmer_weights[...]    = cached[1]
            self._move_cache.move_to_end(new_bin_id)
            return

        # Miss: recompute and optionally store. Copies are required because
        # update_kmer_probabilities_full overwrites the shared buffers in place.
        self.update_kmer_probabilities_full()

        if self._move_cache_capacity > 0:
            self._move_cache[new_bin_id] = (
                self.kmer_hic_cumsum.copy(),
                self.kmer_weights.copy(),
            )
            if len(self._move_cache) > self._move_cache_capacity:
                self._move_cache.popitem(last=False)

    def place_rad54_rdh54(
        self,
        p_rad54: float,
        p_rdh54: float,
        rad54_footprint: int,
    ) -> None:
        """
        Place RAD54 / RDH54 from RAD51 stoichiometry.

        Counts: n_rad54 = round((size // RAD51_SIZE_NT) * p_rad54), same for
        RDH54. Typical biology: p_rad54 ~ 1/20, p_rdh54 ~ 1/50.

        Placement uses the gap method (uniform, non-overlapping, O(n log n),
        no rejections). RAD54 vs RDH54 identity is then drawn uniformly at
        random among the placed slots -- no 3'-end bias.

        Biological context: Rad54 is the dsDNA translocase that drives
        strand exchange downstream of Rad51 filament assembly (Wright &
        Heyer, Mol Cell 2014; Crickard et al., 2018, Greene lab). Rdh54
        (Tid1) is the paralog with distinct activity (Petukhova et al.,
        2000). Pre-placement here is a mean-field abstraction: in vivo
        recruitment is dynamic and coupled to synapsis.
        """
        fp = max(1, int(rad54_footprint))
        self.rad54_footprint = fp

        n_rad51 = self.size // RAD51_SIZE_NT
        self.n_rad54 = int(round(n_rad51 * float(p_rad54)))
        self.n_rdh54 = int(round(n_rad51 * float(p_rdh54)))

        to_place = self.n_rad54 + self.n_rdh54
        if to_place == 0:
            self._clear_prot54_state()
            return

        if to_place * fp > self.size:
            raise ValueError(
                f"Cannot place {to_place} proteins of footprint {fp} on "
                f"filament of size {self.size}: would require "
                f"{to_place * fp} nt (> {self.size})."
            )

        # Gap method: sort raw draws, then shift draw i by i*fp to enforce
        # non-overlap.
        free_space = self.size - to_place * fp
        raw_starts = np.random.randint(0, free_space + 1, size=to_place)
        raw_starts.sort()
        starts = raw_starts.astype(np.int32) + np.arange(to_place, dtype=np.int32) * fp

        template = np.arange(fp, dtype=np.int32)
        positions_int32 = starts[:, None] + template[None, :]

        # Identity: random partition of placed slots between RAD54 and RDH54.
        perm = np.random.permutation(to_place)
        rad54_idx = np.sort(perm[: self.n_rad54])
        rdh54_idx = np.sort(perm[self.n_rad54 :])

        rad54_positions = positions_int32[rad54_idx].astype(np.uint32, copy=False)
        rdh54_positions = positions_int32[rdh54_idx].astype(np.uint32, copy=False)

        # Persisted in the occupancy npz dumped by simulation.py.
        self.rad54_matrix = rad54_positions
        self.rdh54_matrix = rdh54_positions

        # 3' RDH54 positions: scanned by np.searchsorted in find_5_prime_roadblock.
        self.rdh54_3_prime_array = (
            rdh54_positions[:, -1] if rdh54_positions.size
            else np.array([], dtype=np.uint32)
        )

        # Membership sets queried in _extension_rad51.
        self._rad54_3_prime_set = (
            set(int(x) for x in rad54_positions[:, -1])
            if rad54_positions.size else set()
        )
        self._rdh54_5_prime_set = (
            set(int(x) for x in rdh54_positions[:, 0])
            if rdh54_positions.size else set()
        )

        # Locked k-mer sites: footprint itself + the (ksize-1) sites just 5'
        # of each footprint start (overlapping k-mers).
        locked_sites = set(positions_int32.ravel().tolist())
        n = self.ksize - 1
        for p in positions_int32[:, 0]:
            for j in range(int(p) - n, int(p)):
                locked_sites.add(j)

        locked_arr = np.fromiter(locked_sites, dtype=np.int32)
        locked_arr = locked_arr[(locked_arr >= 0) & (locked_arr < self.n_kmer_sites)]
        self.prot54_locked_sites = np.sort(locked_arr.astype(np.uint32))

        self.update_open_sites_full()

    def _clear_prot54_state(self) -> None:
        """Reset RAD54 / RDH54 placement state (used when to_place == 0)."""
        empty_u32 = np.array([], dtype=np.uint32)
        self.rad54_matrix = empty_u32
        self.rdh54_matrix = empty_u32
        self.rdh54_3_prime_array = empty_u32
        self.prot54_locked_sites = empty_u32
        self._rad54_3_prime_set = set()
        self._rdh54_5_prime_set = set()

    def recombine(
            self,
            t: int,
            tracker: tr.Tracker
    ) -> bool:
        """
        Determine the probability of starting an extension based on the given
        probability krec and the properties of fl.Filament object.
        """
        n_dloops = self.n_dloops
        if n_dloops == 0:
            return False

        index = 0 if n_dloops == 1 else int(random.random() * n_dloops)


        start_key = self._dloop_ids[index]
        dloop = self.dloops[start_key]
        uid = dloop.uid
        tracker.recombination_donor = tracker.donor_name_of(dloop.donor_id)
        tracker.t_recombination = t
        t0 = tracker.dloops[uid]["t_creation"]
        tracker.dloops[uid]["t_recombination"] = t
        tracker.dloops[uid]["period"] = t - t0 + 1

        # Closing periods for all still-active D-loops at recombination time is
        # handled in Tracker.summarize() (period == -1 fixup) using
        # t_recombination as the cap; no need to walk every record here.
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
            for v in self.fragments.values():
                tracker.remove_fragment(t, v.donor_id, v.size)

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
            for v in self.fragments.values():
                tracker.remove_fragment(t, v.donor_id, v.size)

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
                    tracker.remove_dloop(t, dlp.donor_id, dlp.size)

                    tracker.dloops[uid]["t_disruption"] = t
                    t0 = tracker.dloops[uid]["t_creation"]
                    tracker.dloops[uid]["period"] = t - t0 + 1

                self.dloops = {}
                self._dloop_ids.clear()
                self.n_dloops = 0

            # finally update the open sites
            self._start_to_end = {}
            self.update_open_sites_full()

        else:
            raise ValueError("Invalid reset level. Must be 0, 1, or 2.")


    # ------------------------------------------
    # Updater methods
    # ------------------------------------------

    def update_kmer_probabilities_full(self) -> None:
        """
        Update k-mer probabilities for the current viewpoint using the full 2D cumsum strategy.

        1. kmer_hic_cumsum  = cumsum(kmers_x_hic_matrix, axis=1)
        2. kmer_weights       = normalized last column of kmer_hic_cumsum
        """

        # Step 1: elementwise product → stored as float32 in the cum buffer
        np.multiply(
            self.kmer_bin_count_matrix,
            self.viewpoint,
            out=self.kmer_hic_cumsum,
        )

        # Step 2: in-place cumsum along bins (axis=1)
        np.cumsum(
            self.kmer_hic_cumsum,
            axis=1,
            out=self.kmer_hic_cumsum,
        )

        # Last column = total weight per k-mer
        totals = self.kmer_hic_cumsum[:, -1]
        total_sum = float(totals.sum())

        if total_sum > 0.0:
            self.kmer_weights[:] = totals / total_sum
        else:
            n_kmer = totals.size
            if n_kmer > 0:
                self.kmer_weights[:] = 1.0 / n_kmer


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

        # Resection lock: sites [0, front) are not yet resected.
        boundary = self._kmer_boundary_from_resec(self.resection_front)
        if boundary > 0:
            counts[:boundary] += 1

        self._refresh_open_sites_from_counts()

    def advance_resection(self, nt_to_add: float) -> int:
        """
        Smooth Exo1 5' resection: move the front toward index 0 by ``nt_to_add``.

        Fractional accumulator (same scheme as r_ext) so the mean velocity is
        exact at any dt. When the front crosses k-mer-site boundaries,
        _blocked_counts is decremented (symmetric with update_open_sites_full).
        Returns the number of nt newly exposed; the sub-1nt case returns 0
        without touching any array.
        """
        if self.resection_front <= 0 or nt_to_add <= 0.0:
            return 0

        self._resec_acc += float(nt_to_add)
        n = int(self._resec_acc)
        if n == 0:
            return 0
        self._resec_acc -= n

        old_front = self.resection_front
        new_front = max(0, old_front - n)

        # Newly exposed k-mer sites: [new_boundary, old_boundary).
        old_boundary = self._kmer_boundary_from_resec(old_front)
        new_boundary = self._kmer_boundary_from_resec(new_front)
        if old_boundary > new_boundary:
            self._blocked_counts[new_boundary:old_boundary] -= 1
            self._refresh_open_sites_from_counts()

        self.resection_front = new_front
        return old_front - new_front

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

        occ_row = self.occupancy.mat[t]
        all_contacts = tracker.bins_contacts_all[t]
        dloop_contacts = tracker.bins_contacts_dloops[t]

        for fragment in self.fragments.values():
            occ_row[fragment.start:fragment.end + 1] = 2 if fragment.is_homologous else 1
            all_contacts[fragment.donor_bin_idx] += fragment.size

        for dloop in self.dloops.values():
            occ_row[dloop.start:dloop.end + 1] = 4 if dloop.is_homologous else 3
            bin_idx = dloop.donor_bin_idx
            dloop_contacts[bin_idx] += dloop.size
            all_contacts[bin_idx] += dloop.size