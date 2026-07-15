""" Filament class"""

import random
from array import array
from bisect import bisect_right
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

# Rad51 monomer footprint on ssDNA (canonical, used to size koff1_adj triplets).
RAD51_SIZE_NT   = 3

# kon: draws before giving up on finding an unblocked site (see kmer_sampling).
# The loop is self-limiting rather than tuned -- acceptance falls as the filament
# fills, but n_kon falls with it (both track n_open), so the work per STEP is flat
# at ~3 draws whatever the occupancy. This cap is only a backstop: kmer_sampling
# runs solely when n_free > 0, hence n_open >= ksize + kmer_spacing, which floors
# acceptance well above zero and guarantees termination.
_KON_MAX_TRIES = 128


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
        "hicmap",
        "_n_bins",
        "dsb_bin_id",

        # ---------------------------------------------------------------------
        # The association table: every (filament site, genomic locus) pair whose
        # k-mer matches, laid out contiguously BY DONOR BIN. Parallel arrays, one
        # entry per pair; `array` (not ndarray) because the hot loop reads single
        # elements and wants plain Python ints back. Built once, shared, ~9 MB.
        #   _bin_ptr[b]:_bin_ptr[b+1]  slices the pairs of bin b
        #   _bin_pairs[b]              how many they are (float, for the weighting)
        # ---------------------------------------------------------------------
        "_pair_site",
        "_pair_pos",
        "_pair_strand",
        "_bin_ptr",
        "_bin_pairs",

        # =====================================================================
        # Public per-replicate mutable state
        # =====================================================================
        "current_bin_id",
        "viewpoint",

        "fragments",
        "dloops",

        "occupancy",

        # Min filament size eligible for D-loop nucleation (kdloop gate).
        "dloop_min_size",
        # Characteristic 5' extent (nt) of the heteroduplex tract: scale of the
        # exponential drawn at D-loop formation (stationary Rdh54 spacing).
        "dloop_mean_spacing",
        # Joint-stability length scale (nt). Gates EXTENSION: kdext uses 1 - S(L),
        # so a joint shorter than joint_l_min does not productively extend
        # (MEPS-like minimal invasion length; Danilowicz 2017 ~36-80 bp).
        "joint_l_min",
        # Hill coefficient of the joint-stability curve S(L). 0 -> hyperbola
        # min(1, joint_l_min/L); >0 -> 1/(1+(L/joint_l_min)**n), sharper cutoff.
        "joint_hill_n",
        # Heteroduplex-rejection stringency on kdext: S**(-density) thins the
        # extension of a divergent joint (Sgs1-Msh2/Msh6; Sugawara 2004,
        # Datta 1996). 1.0 = no rejection.
        "reject_stringency_S",

        # =====================================================================
        # Private shared / config
        # =====================================================================
        "_n_timepoints",
        "_capture_every",
        "_koff1_adj_table",
        "_joint_stability_table",
        # =====================================================================
        # Private per-replicate mutable helpers
        # =====================================================================
        # Blocking state. _blocked_counts is the single source of truth (a site
        # is open iff its count is 0); _n_open is a lazy count of it, not a
        # second bookkeeping that could drift.
        "_blocked_counts",
        "_n_open",
        "_open_dirty",

        # The donor-bin sampling law, rebuilt per move: cumsum(viewpoint *
        # _bin_pairs). _bin_cdf is the Python-list mirror the hot bisect reads.
        "_bin_w",
        "_bin_cdf",

        "_fragment_ids",
        # Nascent D-loops competing koff2 (reversal) vs kdext (recombination).
        "_dloop_nascent",
        "_extending",
        "_dloop_ready",
        # Monotonic source of collision-safe D-loop uids.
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

        self.hicmap: FloatArray = np.zeros((0, 0), dtype=np.float64)
        self._n_bins: int = 0
        self.dsb_bin_id: int = 0

        # Association table: empty until setup_shared_data builds it.
        self._pair_site: array = array("I")
        self._pair_pos: array = array("I")
        self._pair_strand: array = array("B")
        self._bin_ptr: list[int] = [0]
        self._bin_pairs: FloatArray = np.zeros(0, dtype=np.float64)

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
        self._bin_w: FloatArray = np.zeros(self._n_bins, dtype=np.float64)
        # [0.0] rather than [] so kmer_sampling's `cdf[-1]` reads as zero weight
        # (and returns) instead of raising, before the first move.
        self._bin_cdf: list[float] = [0.0]

        if self.hicmap.shape[0] > 0:
            self.viewpoint = self.hicmap[self.dsb_bin_id, :]
            self._rebuild_bin_cdf()

        # ---------------------------------------------------------------------
        # Open / blocked k-mer sites
        # ---------------------------------------------------------------------
        self._blocked_counts: UInt16Array = np.zeros(self.n_kmer_sites, dtype=np.uint16)
        self._n_open: int                 = int(self.n_kmer_sites)
        self._open_dirty: bool            = True

        # ---------------------------------------------------------------------
        # Fragments / D-loops
        # ---------------------------------------------------------------------
        self._fragment_ids: IndexedSet          = IndexedSet()
        self.fragments: dict[int, fg.Fragment]  = {}

        self._dloop_nascent: IndexedSet         = IndexedSet()
        self.dloops: dict[int, dl.Dloop]        = {}

        self._extending: IndexedSet             = IndexedSet()
        self._dloop_ready: IndexedSet           = IndexedSet()
        self._dloop_uid_counter: int            = 0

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
        in-place mutation of the large shared NumPy arrays. Defence in depth
        only: the flag does not survive the pickling of the MPI bcast, so on
        worker ranks these arrays are writable again.
        """
        for arr in (self.hicmap, self._bin_pairs):
            if arr.size > 0:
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

        Builds the association table: every (filament site, genomic locus) pair
        whose k-mer matches, sorted by donor bin. That single structure replaces
        the k-mer weights, the occurrence matrix and the per-k-mer locus index,
        because the sampling law collapses to one statement (see kmer_sampling):
        a pair's weight is the Hi-C contact of its bin, and nothing else.

        Note it never reads kmerus["matrix"]. That array is 4**ksize x n_bins
        (634 MB decompressed at k=8 / 5 kb) and was materialised in full just to
        select the filament's few thousand rows; the per-k-mer occurrence arrays
        carry the same information, per locus.
        """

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
        self._n_bins = int(H.shape[1])
        self.dsb_bin_id = int(dsb_bin_id)

        self._build_pair_table(kmerus)

        # --- Working state derived from shared data ---
        self.current_bin_id = self.dsb_bin_id
        self.viewpoint = self.hicmap[self.dsb_bin_id, :]
        self._bin_w = np.zeros(self._n_bins, dtype=np.float64)
        self._rebuild_bin_cdf()

    def _build_pair_table(self, kmerus: NpzFile) -> None:
        """Expand the per-k-mer occurrence arrays into the flat, bin-sorted
        association table read by kmer_sampling.

        Each occurrence row of `kmerus[kmer]` is (chr_id, strand, pos, bin_start),
        where bin_start is a genomic COORDINATE, not an index; `chr_bins` maps
        (chr_id, bin_start) onto the column shared by the Hi-C map, the k-mer
        matrix and genome.bins_names, which is the index the runtime speaks in.
        """
        chr_bins = [str(b) for b in kmerus["chr_bins"]]
        if len(chr_bins) != self._n_bins:
            raise ValueError(
                f"kmerus has {len(chr_bins)} bins but the Hi-C map has "
                f"{self._n_bins}: the two must share one bin indexing."
            )

        # (chr_id, bin_start) -> column, as one sortable int64 key so the
        # occurrence -> bin mapping below is a vectorised searchsorted.
        def _key(chrom: np.ndarray, start: np.ndarray) -> np.ndarray:
            return (chrom.astype(np.int64) << np.int64(32)) | start.astype(np.int64)

        bin_chr = np.empty(self._n_bins, dtype=np.int64)
        bin_start = np.empty(self._n_bins, dtype=np.int64)
        for i, name in enumerate(chr_bins):
            c, _, b = name.partition(":")
            bin_chr[i] = int(c)
            bin_start[i] = int(b)
        bin_keys = _key(bin_chr, bin_start)
        order = np.argsort(bin_keys)
        keys_sorted = bin_keys[order]
        cols_sorted = order.astype(np.int64)

        # One occurrence array per DISTINCT k-mer; a k-mer repeated along the
        # filament is read once and expanded onto each of its sites.
        rows: dict[str, NDArray] = {}
        chunks: list[tuple[int, NDArray]] = []
        for site in range(self.n_kmer_sites):
            kmer = self.sequence[site:site + self.ksize]
            arr = rows.get(kmer)
            if arr is None:
                arr = np.asarray(kmerus[kmer])
                rows[kmer] = arr
            if arr.size:
                chunks.append((site, arr))
        del rows

        if not chunks:
            raise ValueError(
                f"No genomic occurrence for any {self.ksize}-mer of filament "
                f"{self.name!r}: the kmerus does not match this sequence."
            )

        occ = np.concatenate([a for _, a in chunks])
        site_of = np.repeat(
            np.fromiter((s for s, _ in chunks), dtype=np.int64, count=len(chunks)),
            np.fromiter((len(a) for _, a in chunks), dtype=np.int64, count=len(chunks)),
        )
        del chunks

        occ_keys = _key(occ[:, 0], occ[:, 3])
        at = np.searchsorted(keys_sorted, occ_keys)
        np.clip(at, 0, self._n_bins - 1, out=at)
        # A locus whose bin is absent from the cooler is DROPPED, mirroring
        # kmerization.index_and_count_all_kmers, which skips it when filling the
        # matrix (`if col_idx is not None`) while still keeping the row here.
        # Keeping it would let the sampler reach loci the k-mer matrix, and so
        # the original model, never could.
        keep = keys_sorted[at] == occ_keys
        pair_bin = cols_sorted[at[keep]]
        occ = occ[keep]
        site_of = site_of[keep]

        # Group by bin: contiguous slices, so picking a pair inside a bin is one
        # uniform index. Stable, purely so the layout is reproducible.
        order = np.argsort(pair_bin, kind="stable")
        pair_bin = pair_bin[order]
        site_of = site_of[order]
        occ = occ[order]

        pos = occ[:, 2]
        strand = occ[:, 1]
        if pos.max(initial=0) > 0xFFFFFFFF or strand.max(initial=0) > 1:
            raise ValueError("Occurrence positions/strands do not fit the pair table.")

        # `array`, not ndarray: the hot loop reads one element at a time and
        # wants a plain int, which ndarray scalar indexing would box instead.
        self._pair_site = array("H" if self.n_kmer_sites <= 0xFFFF else "I",
                                site_of.tolist())
        self._pair_pos = array("I", pos.tolist())
        self._pair_strand = array("B", strand.tolist())

        counts = np.bincount(pair_bin, minlength=self._n_bins)
        ptr = np.zeros(self._n_bins + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        self._bin_ptr = ptr.tolist()
        self._bin_pairs = counts.astype(np.float64)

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
            # Accepted aliases for joint_l_min / joint_hill_n.
            koff2_l_min: int | None = None,
            koff2_hill_n: float | None = None,
    ) -> None:
        """
        Bind dataset-level scalars and rebuild the derived tables.

        Call once per dataset on the template, before its first
        `spawn_replicate`. Replicates share the resulting tables by reference.

        koff1 models disruption of Rad51-bound presynaptic fragments. With a
        3-nt Rad51 footprint, stabilization steps by triplets (koff1_adj=0.7 ->
        1.0, 0.7, 0.49, ...); koff1_adj is a free parameter fit to ECDFs.

        koff1_clip_nt floors that decay: past `koff1_clip_nt` matched nt the
        table holds its value. Beyond ~15 nt a tract is already unique in the
        yeast genome (4^12 ~ genome size) and the per-triplet stabilization
        plateaus (Qi 2015); without a clip the geometric decay runs to ~0 and
        makes long fragments spuriously irreversible. None -> no clip.

        joint_l_min / joint_hill_n build the joint-stability curve S(L); kdext
        uses 1 - S(L) (see _kdext_adj_prob), so a joint shorter than joint_l_min
        does not productively extend. koff2 is a flat reversal, length-blind.
        """
        koff1_adj = float(koff1_adj)
        dloop_min_size = int(dloop_min_size)
        dloop_mean_spacing = float(dloop_mean_spacing)
        # Fall back to the koff2_l_min / koff2_hill_n aliases if given.
        if joint_l_min is None:
            joint_l_min = koff2_l_min
        if joint_hill_n is None:
            joint_hill_n = koff2_hill_n
        # joint_l_min defaults to dloop_min_size.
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
                "joint_hill_n must be >= 0 (0 = hyperbola, >0 = Hill sigmoid)."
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
        # Joint-stability table S(L): ~1 for a SHORT joint, ~0 for a LONG one;
        # kdext uses 1 - S(L), so short joints do not extend. Two forms:
        #   == 0  hyperbola min(1, joint_l_min/L) -- flat 1, then a 1/L tail.
        #   >  0  Hill sigmoid 1/(1+(L/joint_l_min)**n) -- ~1 below joint_l_min,
        #         0.5 at L == joint_l_min, -> 0 above (MEPS-like productive length;
        #         Danilowicz 2017 ~36-80 bp). Larger n = sharper cutoff.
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

        new.hicmap = self.hicmap
        new._n_bins = self._n_bins
        new.dsb_bin_id = self.dsb_bin_id
        new._pair_site = self._pair_site
        new._pair_pos = self._pair_pos
        new._pair_strand = self._pair_strand
        new._bin_ptr = self._bin_ptr
        new._bin_pairs = self._bin_pairs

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

        return new

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _add_dloop(self, dloop: dl.Dloop) -> None:
        """Register a D-loop, keyed by its monotonic uid. Every live D-loop is
        nascent (koff2 vs kdext) until it reverses or commits to recombination."""
        self.dloops[dloop.uid] = dloop
        self._dloop_nascent.add(dloop.uid)

    def _next_dloop_uid(self) -> int:
        """Return the next monotonic, collision-safe D-loop uid."""
        uid = self._dloop_uid_counter
        self._dloop_uid_counter += 1
        return uid

    def _add_fragment(self, fragment: fg.Fragment) -> None:
        """Register a new fragment. `_fragment_ids` mirrors `fragments` to give
        select_step_targets O(1) indexed access for without-replacement sampling."""
        self.fragments[fragment.uid] = fragment
        self._fragment_ids.add(fragment.uid)

    def _add_to_extending(self, uid: int) -> None:
        self._extending.add(uid)

    def _block_interval(self, left: int, right: int) -> None:
        """Increment the blocking counter on [left, right)."""
        if left >= right:
            return
        self._blocked_counts[left:right] += 1

    def _promote_if_dloop_ready(self, uid: int, size: int) -> None:
        """Add `uid` to the dloop-ready pool once it reaches dloop_min_size.
        Ready fragments keep elongating in `_extending`; the two pools overlap."""
        if size >= self.dloop_min_size:
            self._dloop_ready.add(uid)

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

    def _count_open(self) -> int:
        """Number of unblocked k-mer sites, recounted only when stale.

        Counted from `_blocked_counts` rather than tracked incrementally: the
        count is read once per step but touched by every fill/free, so a
        maintained counter would buy nothing and could silently drift.
        """
        if self._open_dirty:
            self._n_open = self.n_kmer_sites - int(np.count_nonzero(self._blocked_counts))
            self._open_dirty = False
        return self._n_open

    def _obstacle_positions(self) -> set[int]:
        """Start positions of every fragment and D-loop: the walls a 3'
        extension stops against. Derived from `fragments` / `dloops` (the single
        source of truth for intervals), so distinct entities never collide."""
        obstacles = {f.start for f in self.fragments.values()}
        obstacles.update(d.start for d in self.dloops.values())
        return obstacles

    def _remove_fragment(self, uid: int) -> fg.Fragment:
        """Unregister a fragment; returns the removed object."""
        frag = self.fragments.pop(uid)
        self._fragment_ids.discard(uid)
        return frag

    def _remove_from_dloop_ready(self, uid: int) -> None:
        self._dloop_ready.discard(uid)

    def _remove_from_extending(self, uid: int) -> None:
        self._extending.discard(uid)

    def _remove_dloop_by_uid(self, uid: int) -> dl.Dloop:
        dlp = self.dloops.pop(uid)
        self._dloop_nascent.discard(uid)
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

    def _kdext_adj_prob(self, dloop: dl.Dloop) -> float:
        """Per-attempt probability that kdext actually EXTENDS this nascent joint.

        Two multiplicative gates, both thinning, so they compose with the
        exclusive koff2-vs-kdext binomial as a plain second draw:
          - joint stability 1 - S(L) (S = _joint_stability_table): ~0 for a joint
            shorter than joint_l_min, -> 1 above it (MEPS-like productive length;
            Danilowicz 2017 ~36-80 bp).
          - heteroduplex rejection S**(-density): a DIVERGENT joint extends less,
            failing to mature (Sgs1-Msh2/Msh6 intercept the nascent heteroduplex
            before Pol stabilizes it; Sugawara 2004, Datta 1996). density =
            mismatches per 100 nt; reject_stringency_S = 1.0 disables it.
        A joint that fails here stays nascent and is cleared by the flat koff2."""
        base = 1.0 - self._joint_stability_table[dloop.size]
        if dloop.n_mismatches == 0 or self.reject_stringency_S <= 1.0:
            return base
        density = 100.0 * dloop.n_mismatches / dloop.size
        return base * self.reject_stringency_S ** (-density)


    # ------------------------------------------------------------------
    # Core dynamics
    # ------------------------------------------------------------------

    def dloop_disruption(self, uid: int, t: int, tracker: tr.Tracker) -> None:
        """koff2: reverse the nascent D-loop `uid` (flat spontaneous reversal).
        This is the sink that clears joints failing to extend=recombine,
        including divergent joints rejected at the kdext gate.

        `uid` is drawn without replacement by select_step_targets; the liveness
        guard keeps removal crash-safe.
        """

        dloop = self.dloops.get(uid)
        if dloop is None or uid not in self._dloop_nascent:
            return

        tracker.counter["n_koff2"] += 1
        tracker.remove_dloop(t, dloop.donor_id, dloop.size)

        tracker.dloops[uid]["t_disruption"] = t
        t0 = tracker.dloops[uid]["t_creation"]
        tracker.dloops[uid]["period"] = t - t0 + 1

        self._remove_dloop_by_uid(uid)
        self.update_open_sites_free(dloop.start, dloop.end)


    def dloop_formation(
            self,
            uid: int,
            t: int,
            tracker: tr.Tracker,
            genome: gn.Genome,
            mismatch_gap: int,
    ) -> None:
        """Form a D-loop from the dloop-ready fragment `uid`.

        Rad54 nucleates at fragment.end and instantaneously translocates 5'
        (~1e4 nt/min >> all other timescales), opening the donor duplex. As a
        sequence-agnostic dsDNA motor (Mazina 2012) it does not read mismatches,
        so the 5' extent is bounded by a roadblock (Rdh54 / prior D-loop /
        sequence start) or by Rad51's homology edge (mismatch_gap, the same rule
        as 3' extension; Lee 2017). Fragments in the swept interval are consumed.

        `uid` is drawn without replacement (disjoint from koff1) by
        select_step_targets; the liveness guard covers an earlier kdloop this
        step already sweeping this fragment.
        """

        fragment = self.fragments.get(uid)
        if fragment is None or uid not in self._dloop_ready:
            return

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

        # 5' homology boundary: apply Rad51's mismatch_gap rule (same as 3'
        # extension) walking 3'->5' from fragment.end. An isolated mismatch is
        # tolerated; a second within mismatch_gap nt breaks homology, so the
        # heteroduplex starts just 3' of the break. Tolerated mismatches remain
        # and feed kdext's heteroduplex-rejection term.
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
        # span -- feed kdext's heteroduplex-rejection term (_kdext_adj_prob) and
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

        # Consume every fragment OVERLAPPING [dloop_start, dloop.end]: the active
        # one becomes the D-loop, the rest are disrupted by Rad54 translocation.
        # Interval-overlap (not start-in-range): a fragment starting 5' of
        # dloop_start but reaching into the swept region must also go. Undo each
        # in the tracker (add_dloop already counted the D-loop's bp).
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
        flt_bytes          : bytes = self._seq_bytes

        frag_start : int = fragment.end + 1
        don_start  : int = fragment.donor_end + 1
        flt_size   : int = self.size

        # Single unified path for any max_nt >= 1. `budget` clips max_nt to the
        # donor / filament / obstacle boundaries; the mismatch scan below then
        # extends up to the first homology-breaking mismatch. (The former
        # max_nt==1 special case is subsumed here. The only behaviour it changes
        # is a config with r_elong*dt < 2 nt/step where an obstacle sits exactly
        # at an exhausted donor end -- now reported as the more accurate
        # DONOR_END instead of a transient OBSTACLE.)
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

        # First obstacle in [frag_start, frag_start + budget). Scan the window
        # and break at the first hit rather than scanning every obstacle: the
        # loop cost then tracks obstacle DENSITY (distance to the nearest wall),
        # not the obstacle count. On a saturated 2 kb filament there are
        # ~80 live fragments + D-loops, so the former "for p in obstacles" scan
        # ran ~80 iterations for a ~4 nt window; obstacles are dense enough
        # (~1 per few tens of nt) that the break usually fires early even when
        # budget is large (high r_elong * dt). q ascends, so the first hit is
        # the minimum obstacle position, identical to the previous min-scan.
        first_obs = None
        for q in range(frag_start, frag_start + budget):
            if q in obstacles:
                first_obs = q
                break

        if first_obs is not None:
            budget = first_obs - frag_start
            boundary_reason = fg.EdgeReason.OBSTACLE
            if budget == 0:
                fragment.edge_reason   = fg.EdgeReason.OBSTACLE
                fragment.edge_position = first_obs
                return

        # Extend to the first homology-breaking mismatch: tolerate an isolated
        # mismatch, break on a second within mismatch_gap nt of the previous one
        # (carry-over from an earlier step, or in-window). Rad51 elongation adds
        # only a few nt per step, so a scalar byte loop is faster than numpy,
        # whose per-call dispatch would dwarf the work on so few bytes.
        n_added  = budget
        last     = fragment.last_mismatch
        has_prev = fragment.n_mismatches > 0
        for i in range(budget):
            p = frag_start + i
            if flt_bytes[p] != donor_bytes[don_start + i]:
                if has_prev and p - last <= mismatch_gap:
                    n_added = i
                    fragment.edge_reason = fg.EdgeReason.MISMATCH
                    break
                last = p
                has_prev = True
                fragment.last_mismatch = p
                fragment.n_mismatches += 1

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
        """Advance every extensible fragment by r_elong * dt nucleotides via
        :meth:`_extension_rad51`.

        Elongation is deterministic (velocity r_elong nt/min). Each fragment
        carries a fractional accumulator ``ext_acc``: the per-step budget is
        floor(acc + r_elong*dt) and the remainder carries over, so the long-run
        mean matches r_elong for any dt (e.g. 1.5 nt/step -> 1,2,1,2).
        """
        if not self._extending:
            return

        nt_per_step: float = r_elong * dt_minutes
        if nt_per_step <= 0.0:
            return

        # Walls a 3' extension stops against: the start of every other fragment
        # / D-loop. Snapshot once — starts are stable across this loop.
        obstacles = self._obstacle_positions()

        # Structural stops (MISMATCH / DONOR_END / FILAMENT_END) are collected
        # and removed after the loop, so we can iterate the IndexedSet in place.
        to_remove: list[int] = []

        for fragment_id in self._extending:
            fragment = self.fragments[fragment_id]

            # Carry-over stop from a previous step.
            reason = fragment.edge_reason
            if reason != fg.EdgeReason.NONE:
                if reason == fg.EdgeReason.OBSTACLE:
                    if fragment.edge_position in obstacles:
                        # Still blocked: freeze the accumulator (don't buffer nt).
                        continue
                    fragment.edge_reason   = fg.EdgeReason.NONE
                    fragment.edge_position = -1
                else:
                    # MISMATCH / DONOR_END / FILAMENT_END: leaves the pool.
                    to_remove.append(fragment_id)
                    continue

            # Integer nt budget for this step; fractional remainder carries over.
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
                self.update_open_sites_on_extension(fragment.start, old_end, fragment.end)
                self._promote_if_dloop_ready(fragment.uid, fragment.size)

        for uid in to_remove:
            self._remove_from_extending(uid)

    def fragment_disruption(
            self,
            uid: int,
            t: int,
            tracker: tr.Tracker
    ) -> None:
        """koff1: dissociate the bound fragment `uid` (spontaneous Rad51 off).

        `uid` is drawn without replacement by select_step_targets, then the
        size-based koff1 factor is applied as a per-fragment survival check. The
        liveness guard skips a fragment already consumed this step by an earlier
        kdloop sweep -- a fragment absorbed into a D-loop cannot also dissociate.
        """

        fragment = self.fragments.get(uid)
        if fragment is None:
            return

        # koff1 survival from the MATCHED length (excludes tolerated mismatches),
        # per Rad51-footprint triplet.
        adj_prob: float = self._koff1_adj_prob(fragment)

        if random.random() >= adj_prob:
            return  # survives this attempt

        tracker.counter["n_koff1"] += 1
        tracker.remove_fragment(t, fragment.donor_id, fragment.size)

        self._remove_from_extending(uid)
        self._remove_from_dloop_ready(uid)
        self._remove_fragment(uid)

        self.update_open_sites_free(fragment.start, fragment.end)


    def get_population_sizes(self) -> tuple[int, int, int, int, int]:
        """
        Population sizes used to sample per-step events.
        n_free   : k-mer association trials on free filament space
        n_bound  : bound fragments (extending + dead-end)
        n_ext    : fragments still elongating
        n_dloop_ready  : fragments with size >= dloop_min_size (D-loop eligible)
        n_dloop_nascent : NASCENT D-loops (koff2 vs kdext competition)
        """
        n_free          = self._count_open() // (self.ksize + self.kmer_spacing)
        n_bound         = len(self.fragments)
        n_ext           = len(self._extending)
        n_dloop_ready   = len(self._dloop_ready)
        n_dloop_nascent = len(self._dloop_nascent)

        return n_free, n_bound, n_ext, n_dloop_ready, n_dloop_nascent

    @staticmethod
    def _floyd_sample(pool, k: int) -> list[int]:
        """Return ``k`` distinct elements of ``pool`` (an IndexedSet or list),
        uniform without replacement, in O(k) via Floyd's algorithm.

        ``k`` is capped at ``len(pool)``: asking for more events than there are
        entities selects every entity once (a step cannot disrupt more fragments
        than exist).
        """
        n = len(pool)
        if k >= n:
            return [pool[i] for i in range(n)]
        if k <= 0:
            return []
        chosen: set[int] = set()
        # Floyd: for j in [n-k, n), pick t in [0, j]; if already taken, take j.
        for j in range(n - k, n):
            t = int(random.random() * (j + 1))
            chosen.add(j if t in chosen else t)
        return [pool[i] for i in chosen]

    def select_step_targets(
        self,
        n_koff1: int,
        n_kdloop: int,
        n_koff2: int,
        n_kdext: int,
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        """Pick the distinct entities hit by this step's event counts, sampling
        without replacement so each entity undergoes at most one event per step
        (the exact per-entity competing-risks law).

        Disjointness is structural:
          * koff1 vs kdloop: kdloop is drawn first from the dloop-ready pool,
            koff1 then from all fragments excluding those picks.
          * koff2 vs kdext: one draw from the nascent-D-loop pool, split into
            two slices.

        Returns (koff1_uids, kdloop_uids, koff2_uids, kdext_uids).
        """
        # --- fragments: kdloop first, then koff1 on the complement ---
        kdloop_uids = self._floyd_sample(self._dloop_ready, n_kdloop) if n_kdloop else []
        if n_koff1 <= 0:
            koff1_uids: list[int] = []
        elif kdloop_uids:
            # Rare path (a D-loop formed this step): exclude its fragment from the
            # koff1-eligible pool. O(n_bound), only when n_kdloop > 0.
            kd = set(kdloop_uids)
            eligible = [u for u in self._fragment_ids if u not in kd]
            koff1_uids = self._floyd_sample(eligible, n_koff1)
        else:
            koff1_uids = self._floyd_sample(self._fragment_ids, n_koff1)

        # --- nascent D-loops: one draw, split into koff2 | kdext slices ---
        n_dl = n_koff2 + n_kdext
        dl_sel = self._floyd_sample(self._dloop_nascent, n_dl) if n_dl else []
        koff2_uids = dl_sel[:n_koff2]
        kdext_uids = dl_sel[n_koff2:]

        return koff1_uids, kdloop_uids, koff2_uids, kdext_uids

    def kmer_sampling(
        self,
        t: int,
        donors: list[dn.Donor],
        bins_parsed: list[tuple[int, int]],
        tracker: tr.Tracker
    ) -> None:

        """kon: nucleate one microhomology (fragment) on an open k-mer site.

        ONE draw, from the association table: every (open site, matching genomic
        locus) pair, weighted by the Hi-C contact of the locus's bin.

            P(site, locus)  prop.  viewpoint[bin(locus)] * open(site)

        That is the whole law. It looks like a three-stage draw (site by k-mer
        abundance, then bin by abundance x contact, then locus in the bin) only
        because the abundances cancel: a bin holding c copies is weighted c times
        more, then splits its pick c ways. What survives is the contact term.

        Sampling it directly is what makes the table pay off. Pairs sharing a bin
        share a weight, so:
          1. draw the BIN, proportional to viewpoint[b] * (pairs in b). The pair
             counts are static, so a move only recomputes an n_bins CDF, never
             anything scaled by the filament length or the genome;
          2. take a UNIFORM pair inside it -- exact, since they are equiprobable;
          3. reject if its site is blocked, which restricts the law to open sites
             without ever enumerating them.
        The locus IS the pair, so there is no lookup afterwards.
        """
        cdf = self._bin_cdf
        total = cdf[-1]
        if total <= 0.0:
            return

        blocked = self._blocked_counts
        bin_ptr = self._bin_ptr
        pair_site = self._pair_site
        rand = random.random

        # A zero-weight bin is never returned by bisect_right (its CDF entry ties
        # with its predecessor), so the slice below is never empty.
        for _ in range(_KON_MAX_TRIES):
            bin_idx = bisect_right(cdf, rand() * total)
            lo = bin_ptr[bin_idx]
            pair = lo + int(rand() * (bin_ptr[bin_idx + 1] - lo))
            match = pair_site[pair]
            if blocked[match] == 0:
                break
        else:
            return

        donor_chr, donor_bin = bins_parsed[bin_idx]
        donor_strand = self._pair_strand[pair]
        donor_start = self._pair_pos[pair]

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

        for donor in donors:
            if donor.is_matched(fragment):
                fragment.donor_id       = donor.id
                fragment.is_homologous  = True
                break

        tracker.counter["n_kon"] += 1
        tracker.add_fragment(t, fragment.donor_id, fragment.size)

        self._add_fragment(fragment)
        self._add_to_extending(fragment.uid)
        # A seed can already exceed dloop_min_size (e.g. ksize >= min_size).
        self._promote_if_dloop_ready(fragment.uid, fragment.size)
        self.update_open_sites_fill(fragment.start, fragment.end)

    def move(self, new_bin_id: int, force: bool = False) -> None:
        """
        Move the filament viewpoint to a new Hi-C bin.

        Updates current_bin_id, viewpoint and the donor-bin CDF. O(n_bins), and
        independent of both the filament length and the genome-wide k-mer counts:
        a move now touches 2420 floats, not the million-odd (k-mer, bin) weights
        it used to rebuild. No cache is retained, so memory does not grow with
        the number of bins visited across replicates.
        """

        if new_bin_id == self.current_bin_id and not force:
            return

        self.current_bin_id = new_bin_id
        self.viewpoint = self.hicmap[new_bin_id, :]
        self._rebuild_bin_cdf()

    def dext(self, uid: int, t: int, tracker: tr.Tracker) -> bool:
        """kdext: the nascent D-loop `uid`, if it passes the extension gate,
        commits to recombination (terminal, <=1 per cell). The first productive
        extension IS the commitment, so there is no persistent extended state.
        Donor discrimination lives in the size x heteroduplex-rejection gate
        (_kdext_adj_prob): a joint that fails stays nascent and is cleared by
        koff2. Returns True when the cell recombines.

        `uid` is drawn without replacement (disjoint from koff2) by
        select_step_targets; the liveness guard keeps it crash-safe.
        """
        dloop = self.dloops.get(uid)
        if dloop is None or uid not in self._dloop_nascent:
            return False

        # Extension gate (size joint-stability x heteroduplex rejection). A joint
        # that fails stays nascent and is cleared by koff2 -- donor discrimination.
        if random.random() >= self._kdext_adj_prob(dloop):
            return False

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

        """Clear filament state on a relocation.

        level 0 : no-op
        level 1 : clear fragments / microhomologies (D-loops survive)
        level 2 : clear fragments and D-loops
        """
        if level == 0:
            return
        if level not in (1, 2):
            raise ValueError("Invalid reset level. Must be 0, 1, or 2.")

        # Fragments / microhomologies (both levels).
        for frag in self.fragments.values():
            tracker.remove_fragment(t, frag.donor_id, frag.size)
        self.fragments = {}
        self._fragment_ids.clear()
        self._extending.clear()
        self._dloop_ready.clear()

        # D-loops (level 2 only): each teardown counts as a koff2 reversal.
        if level == 2:
            for dlp in self.dloops.values():
                tracker.counter["n_koff2"] += 1
                tracker.remove_dloop(t, dlp.donor_id, dlp.size)
                rec = tracker.dloops[dlp.uid]
                rec["t_disruption"] = t
                rec["period"] = t - rec["t_creation"] + 1
            self.dloops = {}
            self._dloop_nascent.clear()

        self.update_open_sites_full()


    # ------------------------------------------
    # Updater methods
    # ------------------------------------------

    def _rebuild_bin_cdf(self) -> None:
        """Rebuild the donor-bin sampling law: cumsum(viewpoint * pairs-per-bin).

        The list mirror is what kmer_sampling bisects: on a plain list
        bisect_right is ~5x faster per draw than numpy's scalar searchsorted,
        and the kon path re-draws this CDF thousands of times between moves.
        """
        w = self._bin_w
        np.multiply(self.viewpoint, self._bin_pairs, out=w)
        np.cumsum(w, out=w)
        self._bin_cdf = w.tolist()

    def update_open_sites_fill(self, start: int, end: int) -> None:
        """
        Register a newly occupied segment (fragment or D-loop).
        """
        left, right = self._get_blocked_interval(start, end)
        self._block_interval(left, right)
        self._open_dirty = True

    def update_open_sites_free(self, start: int, end: int) -> None:
        """
        Unregister a previously occupied segment (fragment or D-loop).
        """
        left, right = self._get_blocked_interval(start, end)
        if left >= right:
            return

        self._blocked_counts[left:right] -= 1
        self._open_dirty = True

    def update_open_sites_full(self) -> None:
        """Rebuild the blocking state from scratch (initialization / reset).

        Exact but O(n_kmer_sites); the runtime uses the incremental
        update_open_sites_fill / _free / _on_extension instead.
        """
        counts = self._blocked_counts
        counts[:] = 0

        # Every fragment and D-loop blocks its interval. The whole filament is
        # exposed: the modelled tract is resected and Rad51-coated well before
        # t_rad51_onset, which is when the simulation starts.
        for entity in (*self.fragments.values(), *self.dloops.values()):
            left, right = self._get_blocked_interval(entity.start, entity.end)
            counts[left:right] += 1

        self._open_dirty = True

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
            self._open_dirty = True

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
