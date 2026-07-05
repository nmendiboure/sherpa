""" Filament class"""

import random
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

# koff2 clean-joint disruption baseline (per koff2 firing, sequence-neutral).
# Length no longer gates koff2 -- the joint-stability length scale now gates
# EXTENSION (kdext, see _kdext_adj_prob), not reversal. koff2 is a flat
# spontaneous reversal here (=1.0 -> always disrupts when it fires); the MMR
# heteroduplex-rejection term in _koff2_adj_prob only bites once this drops
# below 1.0 (leaving headroom for the divergence boost). Divergence discrimination
# of LONG homeologous joints is meant to live on koff3 (extended reversal), so this
# stays 1.0 until that is wired -- reject_stringency_S is dormant until then.
_KOFF2_CLEAN_DISRUPT: Final[float] = 1.0
# Rad51 monomer footprint on ssDNA (canonical, used to size koff1_adj triplets).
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
        "_seq_bytes",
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
        # fractional carry-over (same scheme as the r_elong accumulator).
        "resection_front",
        "_resec_acc",

        # Minimum filament size eligible for D-loop formation (nucleation gate
        # for kdloop). Distinct from joint_l_min (the stability crossover).
        "dloop_min_size",
        # Characteristic 5' extent (nt) of the heteroduplex tract: scale
        # of the exponential drawn at D-loop formation. Encodes the
        # stationary Rdh54 spacing on the filament (timescale-separated
        # from Rad54 translocation, which is effectively instantaneous).
        "dloop_mean_spacing",
        # Joint-stability length scale (nt): the crossover length of a nascent
        # heteroduplex joint. It gates EXTENSION (kdext, _kdext_adj_prob): a joint
        # shorter than joint_l_min is not productively captured/extended (MEPS-like
        # minimal invasion length; Danilowicz ~80). A short joint therefore cannot
        # commit -- it stays nascent and is cleared by koff2 (turnover). Renamed
        # from koff2_l_min: length no longer gates reversal, it gates extension.
        "joint_l_min",
        # Hill cooperativity of the joint-stability sigmoid. None/<=0 -> legacy
        # hyperbola; >0 -> S(L)=1/(1+(L/joint_l_min)**n), extension prob = 1-S(L):
        # ~0 below the midpoint, -> 1 above it, sharper with larger n. Fixed
        # (structural), not calibrated -- it sets how clean the short/long cutoff is.
        "joint_hill_n",
        # Heteroduplex-rejection stringency on koff2 (nascent reversal): S**(-density)
        # drives disruption of a DIVERGENT joint toward 1 (Sgs1-Msh2/Msh6; Datta).
        # Dormant while _KOFF2_CLEAN_DISRUPT == 1.0 (koff2 flat); see the module const.
        "reject_stringency_S",

        # =====================================================================
        # Private shared / config
        # =====================================================================
        "_n_timepoints",
        "_capture_every",
        "_koff1_adj_table",
        "_joint_stability_table",
        # Capacity of the per-replicate LRU cache holding the
        # (kmer_hic_cumsum, kmer_weights) pair for each visited bin. Useful
        # when the filament revisits cis bins (common during warm-up and
        # when the cis pool is small); set to 0 to disable.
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
        # Set of bin ids eligible for the move-cache write-once entry. Only
        # cis bins are cached, so the dict stays bounded (~cis_window/binsize
        # entries) regardless of how many trans bins are visited.
        "_cis_bins_set",

        "_fragment_ids",
        # D-loops are split into two disjoint pools: nascent (koff2 vs kdext)
        # and extended (koff3 vs krecomb). `dloops` holds both, keyed by uid.
        "_dloop_nascent",
        "_dloop_extended",
        "_start_to_end",
        "_extending",
        "_dloop_ready",
        # Monotonic counter for D-loop UIDs (collision-safe across the
        # full simulation, unlike end+creation_time which can repeat).
        "_dloop_uid_counter",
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
        self._seq_bytes: bytes = self.sequence.encode()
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


        # Per-dataset attrs: filled by bind_dataset_params (must be called
        # before spawn_replicate). Sentinel values trigger the guard there.
        self._koff1_adj_table: tuple[float, ...] = ()
        self._joint_stability_table: tuple[float, ...] = ()
        self.dloop_min_size: int = -1
        self.dloop_mean_spacing: float = -1.0
        self.joint_l_min: int = -1
        self.joint_hill_n: float = 0.0
        self.reject_stringency_S: float = 1.0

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
        # move() cache: bin_id -> (kmer_hic_cumsum_copy, kmer_weights_copy).
        # Each entry costs ~ n_kmer * n_bins * 8 bytes (cumsum) + n_kmer * 8.
        # Write-only for cis bins (filtered by _cis_bins_set, populated by
        # Simu after genome.set_cis_trans_bins) so the dict stays bounded.
        # Shared by reference across replicates via spawn_replicate.
        # ---------------------------------------------------------------------
        self._move_cache: dict[int, tuple[FloatArray, FloatArray]] = {}
        self._cis_bins_set: frozenset[int] = frozenset()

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

        self._dloop_nascent: IndexedSet         = IndexedSet()
        self._dloop_extended: IndexedSet        = IndexedSet()
        self.dloops: dict[int, dl.Dloop]        = {}
        self.n_dloops: int                      = 0

        self._start_to_end: dict[int, int]      = {}
        self._extending: IndexedSet             = IndexedSet()
        self._dloop_ready: IndexedSet       = IndexedSet()
        self.n_extending: int                   = 0
        self.n_dloop_ready: int                       = 0
        self._dloop_uid_counter: int            = 0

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

    def bind_dataset_params(
            self,
            *,
            koff1_adj: float,
            koff1_clip_nt: int | None = None,
            dloop_min_size: int,
            dloop_mean_spacing: float,
            joint_l_min: int | None = None,
            joint_hill_n: float | None = None,
            reject_stringency_S: float = 1.0,
            # Deprecated pre-rename names (configs / param spaces); coalesced below.
            koff2_l_min: int | None = None,
            koff2_hill_n: float | None = None,
    ) -> None:
        """
        Bind dataset-level scalars and rebuild the small derived tables.

        Call once per dataset on the local template, BEFORE the first
        `spawn_replicate` of that dataset. Replicates share the resulting
        tables by reference (cheap; ~few KB per dataset).

        koff1 models disruption of Rad51-bound presynaptic fragments. With a
        3-nt Rad51 footprint, stabilization is computed by triplet-sized
        steps (e.g. koff1_adj=0.7 -> 1.0, 0.7, 0.49, ...). The per-triplet
        exponential decay is phenomenological -- koff1_adj is a free
        parameter calibrated against experimental ECDFs.

        koff1_clip_nt floors that decay: past `koff1_clip_nt` matched nt the
        table stops decreasing and holds its value. Beyond ~15 nt a tract is
        already statistically unique in the yeast genome (4^12 ~ genome size)
        and Qi et al. (2015) see the per-triplet stabilization plateau there,
        so without a clip the geometric decay runs to ~0 and makes long
        fragments spuriously irreversible. None -> no clip (legacy behaviour).

        joint_l_min / joint_hill_n build the joint-stability curve S(L); the
        EXTENSION gate kdext uses 1 - S(L) (see _kdext_adj_prob), so a joint
        shorter than joint_l_min is not productively extended. koff2 no longer
        reads length (see _koff2_adj_prob and _KOFF2_CLEAN_DISRUPT).
        """
        koff1_adj = float(koff1_adj)
        dloop_min_size = int(dloop_min_size)
        dloop_mean_spacing = float(dloop_mean_spacing)
        # Back-compat: koff2_l_min / koff2_hill_n are the pre-rename names.
        if joint_l_min is None:
            joint_l_min = koff2_l_min
        if joint_hill_n is None:
            joint_hill_n = koff2_hill_n
        # joint_l_min defaults to dloop_min_size (legacy crossover behaviour).
        joint_l_min = dloop_min_size if joint_l_min is None else int(joint_l_min)
        joint_hill_n = 0.0 if joint_hill_n is None else float(joint_hill_n)
        reject_stringency_S = float(reject_stringency_S)

        if dloop_min_size < 1:
            raise ValueError("dloop_min_size must be >= 1.")
        if dloop_mean_spacing <= 0.0:
            raise ValueError("dloop_mean_spacing must be strictly positive.")
        if joint_l_min < 1:
            raise ValueError("joint_l_min must be >= 1.")
        if joint_hill_n < 0.0:
            raise ValueError(
                "joint_hill_n must be >= 0 (0 = legacy hyperbola, >0 = Hill sigmoid)."
            )

        max_power = (self.size // 3) + 2
        # Triplet index at which koff1 saturates; min(i, clip_power) holds the
        # table flat past it. None / >= max_power -> no clip. The mapping from
        # matched nt to power mirrors _koff1_adj_prob exactly so the floor
        # kicks in at matched == koff1_clip_nt.
        if koff1_clip_nt is None:
            clip_power = max_power
        else:
            koff1_clip_nt = int(koff1_clip_nt)
            if koff1_clip_nt < self.ksize:
                raise ValueError(
                    f"koff1_clip_nt ({koff1_clip_nt}) must be >= ksize "
                    f"({self.ksize}); below the seed length the koff1 "
                    "microhomology filter is degenerate (flat at 1.0)."
                )
            clip_power = max(0, (koff1_clip_nt - self.ksize + 2) // 3)
        self._koff1_adj_table = tuple(
            koff1_adj ** min(i, clip_power) for i in range(max_power)
        )
        # Joint-stability TABLE S(L): high (~1) for a SHORT joint, low (~0) for a
        # LONG one. Extension (kdext) uses 1 - S(L), so short joints do not extend;
        # koff2 no longer reads it. Two forms, selected by joint_hill_n:
        #   == 0  legacy hyperbola min(1, joint_l_min/L) -- flat 1 up to the
        #         crossover, then a slow 1/L tail.
        #   >  0  Hill sigmoid 1/(1+(L/joint_l_min)**n) -- plateau ~1 below the
        #         midpoint joint_l_min, 0.5 at L == joint_l_min, and -> 0 above it
        #         (MEPS-like productive-invasion length; Danilowicz 2017 ~36-80 bp).
        #         Larger n = sharper short/long cutoff (less extension leak).
        if joint_hill_n > 0.0:
            self._joint_stability_table = tuple(
                1.0 / (1.0 + (L / joint_l_min) ** joint_hill_n)
                for L in range(self.size + 1)
            )
        else:
            self._joint_stability_table = tuple(
                1.0 if L <= joint_l_min else (joint_l_min / L)
                for L in range(self.size + 1)
            )
        self.dloop_min_size = dloop_min_size
        self.dloop_mean_spacing = dloop_mean_spacing
        self.joint_l_min = joint_l_min
        self.joint_hill_n = joint_hill_n
        self.reject_stringency_S = reject_stringency_S

    def set_cis_bins(self, cis_bins_idx) -> None:
        """
        Declare the set of bin ids that the move() cache is allowed to store.

        Called by Simu after `genome.set_cis_trans_bins` so the per-replicate
        cis bins gate writes into the (shared) `_move_cache`. Keeps the dict
        bounded to ~cis_window/binsize entries — without this filter, uniform
        bin sampling fills the cache with the entire genome (~32 MB per entry).
        """
        self._cis_bins_set = frozenset(cis_bins_idx)

    # -------------------------------------------------------------------------
    # Replicate constructor
    # -------------------------------------------------------------------------

    def spawn_replicate(self) -> "Filament":
        """
        Create a fresh per-simulation replicate.

        Shared template data is reused by reference.
        Mutable runtime state is fully reinitialized.

        Requires `bind_dataset_params` to have been called for the current
        dataset; otherwise the per-dataset tables are still sentinels.
        """
        if self.dloop_min_size < 1 or not self._koff1_adj_table:
            raise RuntimeError(
                "Filament.spawn_replicate called before bind_dataset_params. "
                "Bind koff1_adj / dloop_min_size / dloop_mean_spacing for the "
                "current dataset first."
            )
        new = object.__new__(Filament)

        # =====================================================================
        # Public shared / template data (shared by reference)
        # =====================================================================
        new.name = self.name
        new.sequence = self.sequence
        new._seq_bytes = self._seq_bytes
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
        new._joint_stability_table = self._joint_stability_table
        new.dloop_min_size = self.dloop_min_size
        new.dloop_mean_spacing = self.dloop_mean_spacing
        new.joint_l_min = self.joint_l_min
        new.joint_hill_n = self.joint_hill_n
        new.reject_stringency_S = self.reject_stringency_S


        # =====================================================================
        # Fresh mutable runtime state
        # =====================================================================
        new._reset_runtime_state()

        # Share the move cache with the template so successive replicates inherit
        # already-computed (bin_id -> cumsum/weights) entries. Safe because the
        # cached values are a pure function of shared read-only template data
        # (kmer_bin_count_matrix, hicmap). The LRU eviction order is shared too,
        # which is harmless given the small number of unique bins visited.
        new._move_cache = self._move_cache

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
        # `dloops` and `_dloop_ids` are keyed by the monotonic uid (collision
        # safe). `_start_to_end` is keyed by start (interval semantics, used
        # by update_open_sites_full and find_5_prime_roadblock).
        self.dloops[dloop.uid] = dloop
        self._dloop_nascent.add(dloop.uid)   # new D-loops start nascent
        self.n_dloops += 1
        self._start_to_end[dloop.start] = dloop.end

    def _next_dloop_uid(self) -> int:
        """Per-filament monotonic UID. Overrides Dloop's default (end +
        creation_time, prone to collisions across long runs)."""
        uid = self._dloop_uid_counter
        self._dloop_uid_counter += 1
        return uid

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

    def _promote_if_dloop_ready(self, uid: int, size: int) -> None:
        """Add `uid` to the dloop-ready pool once it reaches dloop_min_size.
        Dloop-ready fragments keep elongating in `_extending` until kdloop
        fires — the two pools intentionally overlap."""
        if size >= self.dloop_min_size and uid not in self._dloop_ready:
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


    def _materialize_open_sites(self) -> np.ndarray:
        """Return the flat index array of open k-mer sites, rebuilding if stale."""
        if self._open_sites_dirty:
            np.equal(self._blocked_counts, 0, out=self._open_sites_mask)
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

    def _remove_dloop_by_uid(self, uid: int) -> dl.Dloop:
        dlp = self.dloops.pop(uid)
        # Disjoint pools: discard from both (no-op on the absent one).
        self._dloop_nascent.discard(uid)
        self._dloop_extended.discard(uid)
        self.n_dloops -= 1
        # Defensive: if two D-loops ever briefly share a start, the single
        # start-keyed _start_to_end entry is overwritten, so the key may already
        # be gone. The overlap sweep in dloop_formation prevents this at the
        # source; this guard keeps removal crash-safe regardless.
        self._start_to_end.pop(dlp.start, None)
        return dlp

    def _koff1_adj_prob(self, fragment: fg.Fragment) -> float:
        """koff1 size-stability factor from the MATCHED length (fragment size
        minus tolerated mismatches), counted in Rad51-footprint triplets: an
        isolated interspersed mismatch does not count as stabilizing duplex
        (Danilowicz/Prentiss energetics). Returns the per-attempt probability
        that a koff1 firing actually disrupts the fragment -- smaller = more
        stable. The per-triplet decay is floored past koff1_clip_nt matched nt
        (the table is pre-clipped in bind_dataset_params)."""
        matched = fragment.size - fragment.n_mismatches
        adj_power = (matched - self.ksize + 2) // 3   # ceil without math
        if adj_power < 0:
            adj_power = 0
        return self._koff1_adj_table[adj_power]

    def _koff2_adj_prob(self, dloop: dl.Dloop) -> float:
        """Per-attempt probability that koff2 disrupts this NASCENT D-loop.

        LENGTH-INDEPENDENT: the size crossover was moved to EXTENSION (kdext,
        _kdext_adj_prob); koff2 is now a flat spontaneous reversal, baseline
        _KOFF2_CLEAN_DISRUPT (=1.0 -> always disrupts when it fires). The
        heteroduplex-rejection term (Sgs1-Msh2/Msh6; Datta) is kept but only bites
        once the clean baseline drops below 1.0, driving disruption of a divergent
        joint toward 1 as S**(-density) -> 0. It is dormant at the default 1.0 --
        divergence rejection of LONG homeologous joints is meant to live on koff3."""
        clean = _KOFF2_CLEAN_DISRUPT
        if dloop.n_mismatches == 0 or self.reject_stringency_S <= 1.0:
            return clean
        density = 100.0 * dloop.n_mismatches / dloop.size
        return 1.0 - (1.0 - clean) * self.reject_stringency_S ** (-density)

    def _kdext_adj_prob(self, dloop: dl.Dloop) -> float:
        """Per-attempt probability that kdext actually EXTENDS this nascent joint:
        the joint-stability activation 1 - S(L) (S = _joint_stability_table). ~0
        for a joint shorter than joint_l_min, -> 1 above it (MEPS-like productive
        length). SEQUENCE-NEUTRAL: the polymerase primes from the matched 3' seed
        and copies the donor, it does not re-read the heteroduplex, so extension
        is blind to interspersed mismatches (divergence acts at reversal, not here).
        A short joint fails here, stays nascent, and is cleared by koff2 (turnover)."""
        return 1.0 - self._joint_stability_table[dloop.size]


    # ------------------------------------------------------------------
    # Core dynamics
    # ------------------------------------------------------------------

    def dloop_disruption(self, t: int, tracker: tr.Tracker) -> None:
        """koff2: reverse a NASCENT D-loop (size-gated). Extended D-loops are
        reversed by koff3 (extended_disruption), not here."""

        n_nascent = len(self._dloop_nascent)
        if n_nascent == 0:
            return

        index = 0 if n_nascent == 1 else int(random.random() * n_nascent)
        uid = self._dloop_nascent[index]
        dloop: dl.Dloop = self.dloops[uid]

        # koff2 disruption probability = size stability + heteroduplex rejection
        # (a divergent nascent D-loop is unwound more readily; Sgs1-Msh2/Msh6).
        adj_prob: float = self._koff2_adj_prob(dloop)
        rr = random.random()
        if rr >= adj_prob:
            return # disruption attempt failed due to size-based stability adjustment

        # TRACK PART
        tracker.counter["n_koff2"] += 1
        tracker.remove_dloop(t, dloop.donor_id, dloop.size)

        tracker.dloops[uid]["t_disruption"] = t
        t0 = tracker.dloops[uid]["t_creation"]
        tracker.dloops[uid]["period"] = t - t0 + 1

        self._remove_dloop_by_uid(uid)
        self.update_open_sites_free(dloop.start, dloop.end)


    def dloop_formation(
            self,
            t: int,
            tracker: tr.Tracker,
            genome: gn.Genome,
            mismatch_gap: int,
    ) -> None:
        """Effective D-loop formation on a large fragment.

        Rad54 nucleates the D-loop at fragment.end and instantaneously
        translocates 5' (Rad54 ~ 10^4 nt/min >> all other timescales), opening
        the donor duplex; Rad54 is a sequence-agnostic dsDNA motor (Mazina 2012;
        Wright & Heyer 2014). The 5' extent is bounded by a roadblock (Rdh54 /
        prior D-loop / sequence start) or by the Rad51 homology-recognition edge
        (mismatch_gap -- the SAME rule as 3' extension; Lee 2017). Fragments lying
        in the swept interval are disrupted along the way.
        """

        n_dloop_ready = self.n_dloop_ready
        if n_dloop_ready == 0:
            return
        index = 0 if n_dloop_ready == 1 else int(random.random() * n_dloop_ready)
        fragment = self.fragments[self._dloop_ready[index]]

        dloop_start, roadblock_type = self.find_5_prime_roadblock(fragment)

        chr_, strand = fragment.donor_chr, fragment.donor_strand
        donor_end = fragment.donor_end

        # Mismatch check on the swept interval [dloop_start, fragment.end].
        full_seq = self.sequence[dloop_start:fragment.end + 1]
        full_size = len(full_seq)
        donor_start = donor_end - full_size + 1
        donor_seq = genome.chr_sequences[chr_][strand][donor_start:donor_end + 1]

        flt_arr = np.frombuffer(full_seq.encode(), dtype=np.uint8)
        don_arr = np.frombuffer(donor_seq.encode(), dtype=np.uint8)
        mismatches = (np.where(flt_arr != don_arr)[0] + dloop_start).tolist()

        # Homology boundary of the nascent heteroduplex: the SAME Rad51
        # recognition-edge rule as 3' extension (mismatch_gap), applied to the 5'
        # sweep. Rad54 itself is a sequence-agnostic dsDNA motor that translocates
        # THROUGH heterology (Mazina 2012) -- it does NOT read mismatches; the
        # stringency is Rad51's (Lee 2017: a single mismatch in a terminal triplet
        # blocks stabilization). Walk the swept interval 3' -> 5' (fragment.end
        # downward): an isolated mismatch is tolerated, a second mismatch within
        # mismatch_gap nt of the previous one breaks homology, so the heteroduplex
        # starts just 3' of the break. Scattered tolerated mismatches remain and
        # feed koff2's divergence term (Sgs1-Msh2/Msh6 rejection, a separate step).
        if mismatches:
            last_mm = mismatches[-1]              # closest to the 3' invasion end
            for m in reversed(mismatches[:-1]):
                if last_mm - m <= mismatch_gap:
                    dloop_start = m + 1
                    roadblock_type = "het_block"
                    break
                last_mm = m

        dloop_size = fragment.end - dloop_start + 1
        if dloop_size < self.dloop_min_size:
            return
        donor_start = donor_end - dloop_size + 1

        # Scattered (tolerated) mismatches remaining in the nascent heteroduplex
        # span -- feed koff2's heteroduplex-rejection term (_koff2_adj_prob) and
        # are recorded in the tracker JSON.
        n_dloop_mismatches = sum(1 for m in mismatches if m >= dloop_start)

        new_dloop = dl.Dloop(
            start=dloop_start,
            end=fragment.end,
            roadblock=roadblock_type,
            n_mismatches=n_dloop_mismatches,
            creation_time=t,
            donor_chr=chr_,
            donor_strand=strand,
            donor_start=donor_start,
            donor_end=donor_end,
            donor_bin=fragment.donor_bin,
            donor_bin_idx=fragment.donor_bin_idx,
            donor_id=fragment.donor_id,
        )
        new_dloop.uid = self._next_dloop_uid()

        tracker.add_dloop(t, new_dloop.donor_id, new_dloop.size)
        tracker.dloops[new_dloop.uid] = {
            "t_microhomology": int(fragment.creation_time),
            "t_creation": int(new_dloop.creation_time),
            "t_disruption": -1,
            "t_extension": -1,
            "t_recombination": -1,
            "time_to_dloop": int(new_dloop.creation_time - fragment.creation_time) + 1,
            "period": -1,
            "size": int(new_dloop.size),
            "n_mismatches": int(new_dloop.n_mismatches),
            "chr": int(new_dloop.donor_chr),
            "strand": int(new_dloop.donor_strand),
            "bin": int(new_dloop.donor_bin),
            "type": tracker.donor_name_of(new_dloop.donor_id),
        }

        # Sweep: every fragment OVERLAPPING [dloop_start, dloop_end] is consumed
        # (the active one becomes the D-loop, the others are disrupted by Rad54
        # translocation). Interval-overlap, NOT start-in-range: a fragment that
        # starts 5' of dloop_start but extends into the swept region must also go
        # -- otherwise it survives overlapping the D-loop and can later spawn a
        # second D-loop sharing a start, which the start-keyed _start_to_end
        # cannot represent (-> KeyError on removal). The tracker needs to see the
        # consumed fragment too: add_dloop bumped n_bp_total by dloop.size but
        # the fragment's contribution still needs to be undone.
        for f_uid in [
            uid for uid, frag in self.fragments.items()
            if frag.start <= new_dloop.end and frag.end >= dloop_start
        ]:
            frag = self.fragments[f_uid]
            tracker.remove_fragment(t, frag.donor_id, frag.size)
            self._remove_from_extending(f_uid)
            self._remove_from_dloop_ready(f_uid)
            self._remove_fragment(f_uid)

        self._add_dloop(new_dloop)
        tracker.counter["n_kdloop"] += 1
        self.update_open_sites_full()

    def find_5_prime_roadblock(self, fragment: fg.Fragment) -> tuple[int, str]:
        """Most 3' position that bounds the D-loop on the 5' side.

        Returns (dloop_start, roadblock_type). Considers:
          - Rdh54 (stochastic Exp(dloop_mean_spacing) draw)
          - 3' edge of any pre-existing D-loop sitting 5' of the fragment
          - donor sequence start (donor position 0)
          - filament start (position 0)
        Fragments in the swept interval are NOT obstacles: Rad54
        disrupts them along its path (handled by dloop_formation).
        """
        s = fragment.start
        donor_start = fragment.donor_start

        # Default: D-loop reaches filament position 0.
        best_pos = -1
        best_start = 0
        best_type = "filament_0"

        # Rdh54 roadblock (stochastic).
        rdh54_pos = fragment.end - int(np.random.exponential(self.dloop_mean_spacing))
        if rdh54_pos > best_pos:
            best_pos = rdh54_pos
            best_start = rdh54_pos + 1
            best_type = "rdh54"

        # Pre-existing D-loop 5' of the fragment.
        dlp_end = max(
            (dlp.end for dlp in self.dloops.values() if dlp.end < s),
            default=None,
        )
        if dlp_end is not None and dlp_end > best_pos:
            best_pos = int(dlp_end)
            best_start = int(dlp_end) + 1
            best_type = "dloop"

        # Donor start (no more donor sequence to invade in 5').
        donor_floor = s - donor_start
        if donor_floor > best_start:
            best_pos = donor_floor - 1
            best_start = donor_floor
            best_type = "donor_0"

        return best_start, best_type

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
        obstacle (mismatch beyond ``mismatch_gap``, donor end, filament end,
        another fragment / D-loop). Writes the stop reason on
        ``fragment.edge_reason`` and, for OBSTACLE, the blocking position
        on ``fragment.edge_position``.

        Mismatch policy: an isolated mismatch is tolerated, a second
        mismatch within ``mismatch_gap`` nt of the previous one breaks
        the extension.
        """

        # Reset stop state — overwritten below if extension hits a wall.
        fragment.edge_reason   = fg.EdgeReason.NONE
        fragment.edge_position = -1

        if max_nt <= 0:
            return

        donor_bytes        : bytes = genome.chr_sequences_bytes[fragment.donor_chr][fragment.donor_strand]
        donor_chr_seq_size : int   = len(donor_bytes)

        frag_start : int = fragment.end + 1
        don_start  : int = fragment.donor_end + 1
        flt_size   : int = self.size

        # --- Fast path: max_nt == 1 (common case when r_elong * dt == 1 nt/step) ---
        if max_nt == 1:
            if frag_start in obstacles:
                fragment.edge_reason   = fg.EdgeReason.OBSTACLE
                fragment.edge_position = frag_start
                return
            if don_start >= donor_chr_seq_size:
                fragment.edge_reason = fg.EdgeReason.DONOR_END
                return
            if frag_start >= flt_size:
                fragment.edge_reason = fg.EdgeReason.FILAMENT_END
                return
            if self._seq_bytes[frag_start] != donor_bytes[don_start]:
                if fragment.n_mismatches == 0:
                    fragment.last_mismatch = frag_start
                    fragment.n_mismatches = 1
                elif frag_start - fragment.last_mismatch <= mismatch_gap:
                    fragment.edge_reason = fg.EdgeReason.MISMATCH
                    return
                else:
                    fragment.last_mismatch = frag_start
                    fragment.n_mismatches += 1
            fragment.size      += 1
            fragment.end        = frag_start
            fragment.donor_end  = don_start
            tracker.add_bp(t, fragment.donor_id, 1)
            return

        # --- General path: max_nt > 1, vectorised sequence comparison ---
        avail_flt = flt_size - frag_start
        avail_don = donor_chr_seq_size - don_start
        budget    = min(max_nt, avail_flt, avail_don)

        boundary_reason = fg.EdgeReason.NONE
        if budget < max_nt:
            boundary_reason = (
                fg.EdgeReason.DONOR_END if avail_don <= avail_flt
                else fg.EdgeReason.FILAMENT_END
            )

        if budget <= 0:
            fragment.edge_reason = boundary_reason
            return

        # First obstacle in [frag_start, frag_start + budget) — len(obstacles)
        # == n_fragments + n_dloops, typically O(10), so linear scan is cheap.
        first_obs = None
        for p in obstacles:
            if frag_start <= p < frag_start + budget:
                if first_obs is None or p < first_obs:
                    first_obs = p

        if first_obs is not None:
            budget = first_obs - frag_start
            boundary_reason = fg.EdgeReason.OBSTACLE
            if budget == 0:
                fragment.edge_reason   = fg.EdgeReason.OBSTACLE
                fragment.edge_position = first_obs
                return

        # Zero-copy views into pre-encoded bytes — avoids str indexing overhead.
        flt_arr = np.frombuffer(self._seq_bytes, dtype=np.uint8, count=budget, offset=frag_start)
        don_arr = np.frombuffer(donor_bytes,      dtype=np.uint8, count=budget, offset=don_start)
        mm_rel  = np.flatnonzero(flt_arr != don_arr)

        n_added = budget
        if mm_rel.size > 0:
            mm_abs    = mm_rel + frag_start
            prev_last = fragment.last_mismatch if fragment.n_mismatches > 0 else None

            # Check if first mismatch is too close to the previous call's last one.
            close_abs = None
            if prev_last is not None and int(mm_abs[0]) - prev_last <= mismatch_gap:
                close_abs = int(mm_abs[0])
            else:
                # mm_abs[0] is tolerated; check consecutive pairs onward.
                if mm_abs.size > 1:
                    close_idx = np.flatnonzero(np.diff(mm_abs) <= mismatch_gap)
                    if close_idx.size > 0:
                        close_abs = int(mm_abs[close_idx[0] + 1])

            if close_abs is not None:
                n_added = close_abs - frag_start
                fragment.edge_reason = fg.EdgeReason.MISMATCH
                tolerated = mm_abs[mm_abs < close_abs]
            else:
                tolerated = mm_abs

            if tolerated.size > 0:
                fragment.last_mismatch = int(tolerated[-1])
                fragment.n_mismatches += int(tolerated.size)

        if n_added > 0:
            fragment.size      += n_added
            fragment.end        = frag_start + n_added - 1
            fragment.donor_end  = don_start  + n_added - 1

        # Propagate boundary reason only if no mismatch terminated the run
        # and we consumed the full available budget.
        if fragment.edge_reason == fg.EdgeReason.NONE and n_added == budget:
            fragment.edge_reason = boundary_reason
            if boundary_reason == fg.EdgeReason.OBSTACLE:
                fragment.edge_position = first_obs

        tracker.add_bp(t, fragment.donor_id, n_added)

    def extend_all_processively(
        self,
        genome: gn.Genome,
        tracker: tr.Tracker,
        t: int,
        mismatch_gap: int,
        r_elong: float,
        dt_minutes: float,
    ) -> None:
        """
        Step-level orchestrator: advance every extensible fragment by
        r_elong * dt nucleotides, using :meth:`_extension_rad51` as worker.

        Rad51 elongation is modelled as a deterministic continuous process
        of velocity r_elong (nt/min). Each fragment carries a fractional
        accumulator ``ext_acc`` so the scheme is unbiased regardless of dt:
        whenever r_elong * dt / 60 is non-integer, the per-step nt budget
        alternates between floor and ceil so the long-run mean exactly
        matches r_elong (e.g. r_elong=45 nt/min, dt=2s -> 1.5 nt/step -> 1,2,1,2).

        Each call that actually adds bp increments ``tracker.counter["n_kext"]``.
        """
        n_extending: int = self.n_extending
        if n_extending == 0:
            return

        nt_per_step: float = r_elong * dt_minutes
        if nt_per_step <= 0.0:
            return

        obstacles = self._start_to_end.keys()

        # Structural stops (MISMATCH / DONOR_END / FILAMENT_END) are collected
        # and removed after the loop so we can iterate the IndexedSet directly
        # without a list() snapshot copy.
        to_remove: list[int] = []

        for fragment_id in self._extending:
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
                    # MISMATCH / DONOR_END / FILAMENT_END: structural stop.
                    to_remove.append(fragment_id)
                    continue

            # Processive accumulator: floor(acc + r_elong*dt) gives the integer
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

                # Promote to the kinetic Rad54/Rdh54 pool if the threshold is
                # crossed by this extension step.
                self._promote_if_dloop_ready(fragment.uid, fragment.size)

        for uid in to_remove:
            self._remove_from_extending(uid)

    def fragment_disruption(
            self,
            t: int,
            tracker: tr.Tracker
    ) -> None:
        """Disrupt a fragment on the filament (koff1, spontaneous Rad51 off).

        Picks uniformly from all bound fragments and applies the size-based
        koff1 adjustment as a survival check.
        """

        n_fragments = self.n_fragments
        if n_fragments == 0:
            return

        # O(1) random access via flat key list
        index = int(random.random() * n_fragments)
        uid = self._fragment_ids[index]
        fragment = self.fragments[uid]

        # koff1 survival from the MATCHED length (excludes tolerated mismatches),
        # per Rad51-footprint triplet.
        adj_prob: float = self._koff1_adj_prob(fragment)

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


    def get_population_sizes(self) -> tuple[int, int, int, int, int, int]:
        """
        Population sizes used to sample per-step events.
        n_free   : k-mer association trials on free filament space
        n_bound  : bound fragments (extending + dead-end)
        n_ext    : fragments still elongating
        n_dloop_ready  : fragments with size >= dloop_min_size (D-loop eligible)
        n_dloop_nascent : NASCENT D-loops (koff2 vs kdext competition)
        n_dloop_extended: EXTENDED D-loops (koff3 vs krecomb competition)
        """
        open_sites = self._materialize_open_sites()
        n_free          = open_sites.size // (self.ksize + self.kmer_spacing)
        n_bound         = self.n_fragments
        n_ext           = self.n_extending
        n_dloop_ready         = self.n_dloop_ready
        n_dloop_nascent = len(self._dloop_nascent)
        n_dloop_extended = len(self._dloop_extended)

        return n_free, n_bound, n_ext, n_dloop_ready, n_dloop_nascent, n_dloop_extended

    def kmer_sampling(
        self,
        t: int,
        donors: list[dn.Donor],
        n_bins: int,
        bins_parsed: list[tuple[int, int]],
        tracker: tr.Tracker
    ) -> None:

        """Sample a kmer on the filament"""
        # Materialize first: _n_open may be stale (events earlier in the
        # same step can have blocked sites without refreshing it).
        open_sites: np.ndarray = self._materialize_open_sites()
        n_open = self._n_open
        if n_open == 0:
            return

        # --- 1) Choose which k-mer to use, restricted to open sites ---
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
        # A k-mer match can already exceed the threshold (e.g. ksize >= min_size).
        self._promote_if_dloop_ready(fragment.uid, fragment.size)

        # update the open sites
        self.update_open_sites_fill(fragment.start, fragment.end)

    def move(self, new_bin_id: int, force: bool = False) -> None:
        """
        Move the filament viewpoint to a new Hi-C bin.

        Updates current_bin_id, viewpoint, and the k-mer probability arrays
        (kmer_hic_cumsum + kmer_weights). On a revisit the precomputed pair
        is restored from `_move_cache`, skipping the O(n_kmer * n_bins)
        cumsum.

        Caching policy: only cis bins are stored (filtered by
        `_cis_bins_set`). The bin choice is uniform over the whole genome,
        but cis bins are the ones effectively revisited; trans-only entries
        would inflate the dict without any hit benefit. The cache is shared
        by reference across all replicates of the same template (the cached
        values are a pure function of read-only template data).
        """

        if new_bin_id == self.current_bin_id and not force:
            return

        self.current_bin_id = new_bin_id
        self.viewpoint = self.hicmap[new_bin_id, :]

        cached = self._move_cache.get(new_bin_id)
        if cached is not None:
            self.kmer_hic_cumsum[...] = cached[0]
            self.kmer_weights[...]    = cached[1]
            return

        # Miss: compute. Store only if cis — keeps the shared dict bounded
        # to ~cis_window/binsize entries (the trans tail is recomputed each
        # visit, which is rare for any given trans bin anyway).
        self.update_kmer_probabilities_full()
        if new_bin_id in self._cis_bins_set:
            self._move_cache[new_bin_id] = (
                self.kmer_hic_cumsum.copy(),
                self.kmer_weights.copy(),
            )

    def dext(self, t: int, tracker: tr.Tracker) -> None:
        """kdext: move a NASCENT D-loop into the persistent EXTENDED state (Pol
        delta initiated). NOT a commitment -- the extended D-loop then competes,
        every step, between koff3 (reversal) and krecomb (commit), both sampled
        in Simu._sample_events exactly like koff2/kdext on the nascent pool. DLE
        observable = occupancy of the extended state (recorded at hDNA size Ln).
        """
        n_nascent = len(self._dloop_nascent)
        if n_nascent == 0:
            return

        index = 0 if n_nascent == 1 else int(random.random() * n_nascent)
        uid = self._dloop_nascent[index]
        dloop = self.dloops[uid]

        # kdext size gate: a joint must reach the joint-stability length to be
        # productively captured/extended. A short joint fails, stays nascent, and
        # is cleared by koff2 -- this is where donor discrimination now lives.
        if random.random() >= self._kdext_adj_prob(dloop):
            return

        dloop.extended = True
        self._dloop_nascent.discard(uid)
        self._dloop_extended.add(uid)

        tracker.add_extended(t, dloop.donor_id, dloop.size)
        tracker.dloops[uid]["t_extension"] = t
        tracker.counter["n_dext"] += 1

    def extended_disruption(self, t: int, tracker: tr.Tracker) -> None:
        """koff3: dissociate a random EXTENDED D-loop (flat, non-terminal) -- the
        reversal branch of the extended-state exit (SDSA turnover by Mph1/Srs2);
        together with f_commit it sets how many extension rounds precede a
        commitment. Frees the ssDNA so the DLE-occupancy trajectory turns over;
        the cumulative-DLE observable still counts this extension once (at its
        t_extension). No size/divergence gate: donor quality was already filtered
        at the nascent stage."""
        n_ext = len(self._dloop_extended)
        if n_ext == 0:
            return

        index = 0 if n_ext == 1 else int(random.random() * n_ext)
        uid = self._dloop_extended[index]
        dloop = self.dloops[uid]

        tracker.counter["n_koff3"] += 1
        tracker.remove_extended(t, dloop.donor_id, dloop.size)
        tracker.remove_dloop(t, dloop.donor_id, dloop.size)
        rec = tracker.dloops[uid]
        rec["t_disruption"] = t
        rec["period"] = t - int(rec["t_creation"]) + 1
        self._remove_dloop_by_uid(uid)
        self.update_open_sites_free(dloop.start, dloop.end)

    def recombine(self, t: int, tracker: tr.Tracker) -> bool:
        """krecomb: commit a random EXTENDED D-loop (flat, terminal, <=1 per
        cell) -- the commit branch of the extended-state exit (fraction f_commit).
        Sequence-neutral by design: divergence is filtered upstream by koff2, and
        once extended Pol-delta copies the chosen donor faithfully. The winner is
        uniform over the extended pool, so commitment is weighted by the
        extended-pool occupancy (donors with more extended D-loops commit
        proportionally)."""
        n_ext = len(self._dloop_extended)
        if n_ext == 0:
            return False

        index = 0 if n_ext == 1 else int(random.random() * n_ext)
        uid = self._dloop_extended[index]
        dloop = self.dloops[uid]

        tracker.counter["n_recomb"] += 1
        tracker.recombination_donor = tracker.donor_name_of(dloop.donor_id)
        tracker.t_recombination = t
        rec = tracker.dloops[uid]
        rec["t_recombination"] = t
        rec["period"] = t - int(rec["t_creation"]) + 1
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
            self.n_dloop_ready            = 0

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
            self.n_dloop_ready            = 0


            # then reset dloops
            if self.dloops:
                for dlp in self.dloops.values():
                    uid = dlp.uid
                    tracker.counter["n_koff2"] += 1
                    tracker.remove_dloop(t, dlp.donor_id, dlp.size)
                    # Extended D-loops also leave the DLE-occupancy pool.
                    if dlp.extended:
                        tracker.remove_extended(t, dlp.donor_id, dlp.size)

                    tracker.dloops[uid]["t_disruption"] = t
                    t0 = tracker.dloops[uid]["t_creation"]
                    tracker.dloops[uid]["period"] = t - t0 + 1

                self.dloops = {}
                self._dloop_nascent.clear()
                self._dloop_extended.clear()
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
        self._open_sites_dirty = True

    def update_open_sites_free(self, start: int, end: int) -> None:
        """
        Unregister a previously occupied segment (fragment or D-loop).
        """
        left, right = self._get_blocked_interval(start, end)
        if left >= right:
            return

        self._blocked_counts[left:right] -= 1
        self._open_sites_dirty = True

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

        # Dynamic fragment / D-loop intervals
        for start, end in self._start_to_end.items():
            left, right = self._get_blocked_interval(start, end)
            counts[left:right] += 1

        # Resection lock: sites [0, front) are not yet resected.
        boundary = self._kmer_boundary_from_resec(self.resection_front)
        if boundary > 0:
            counts[:boundary] += 1

        self._open_sites_dirty = True

    def advance_resection(self, nt_to_add: float) -> int:
        """
        Smooth Exo1 5' resection: move the front toward index 0 by ``nt_to_add``.

        Fractional accumulator (same scheme as r_elong) so the mean velocity is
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
            self._open_sites_dirty = True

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
            self._open_sites_dirty = True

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