""" Filament class"""

import math
import random
from array import array
from bisect import bisect_left, bisect_right
from typing import Final

import numpy as np
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray

import sherpa.classes.dloop as dl
import sherpa.classes.donor as dn
import sherpa.classes.fragment as fg
import sherpa.classes.genome as gn
import sherpa.classes.kinetics as kn
import sherpa.classes.occupancy as oc
import sherpa.classes.tracker as tr
from sherpa.classes.indexset import IndexedSet

DEFAULT_WIDTH   = 1920
DEFAULT_HEIGHT  = 1080

# Rad51 monomer footprint on ssDNA (canonical, used to size koff1_adj triplets).
RAD51_SIZE_NT   = 3

# kon: draws before giving up on finding an unblocked site (see kmer_sampling).
# A backstop, not a tuning knob: kon only fires when free sites exist, so the
# rejection loop always terminates, in ~3.5 draws on average.
_KON_MAX_TRIES = 128


UInt32Array = NDArray[np.uint32]
UInt16Array = NDArray[np.uint16]
BoolArray   = NDArray[np.bool_]
FloatArray  = NDArray[np.float64]


def n_triplets(matched: int, ksize: int) -> int:
    """Rad51 triplets paired beyond the k-mer seed, from the MATCHED length
    (size minus tolerated mismatches). The stability unit shared by koff1 and
    koff2: 0 for the bare seed, +1 every 3 nt."""
    n = (matched - ksize + 2) // 3
    return n if n > 0 else 0


def koff2_midpoint_factor(n_dext: int) -> float:
    """c such that a clean joint of l_mid nt extends with probability 1/2.

    Extension takes n_dext steps of rate n_dext * r_dext, and koff2 competes at
    each one, so P(extension) = (n_dext / (n_dext + x))**n_dext with
    x = koff2 / r_dext. Solving P = 1/2 gives x = n_dext * (2**(1/n_dext) - 1):
    1 for one step, 0.78 for three, ln 2 in the limit."""
    return n_dext * (2.0 ** (1.0 / n_dext) - 1.0)


class Filament:
    """The resected 3' ssDNA tail, Rad51-coated, searching the genome for homology.

    One Filament is built per run as a TEMPLATE (sequence, Hi-C map, association
    table); `spawn_replicate()` then produces one lightweight copy per simulated
    cell. Template data is shared by reference, only the runtime state is
    per-cell.

    Entities on the filament
    ------------------------
    A Fragment is a microhomology: a k-mer that annealed to some genomic locus,
    then possibly elongated 3' by Rad51. A Dloop is a fragment that Rad54 has
    converted into an invaded joint. The lifecycle runs
    ``free site -> Fragment -> Dloop -> extension``, with a dissociation
    route out of each of the first two states. After an extension the search
    starts over from the DSB bin (restart_search), until it is stopped (r_stop).

    The five events, and the pool each draws from
    ---------------------------------------------
      kon     free k-mer sites  -> new fragment           kmer_sampling
      koff1   all fragments     -> fragment dissociates   fragment_disruption
      kdloop  _dloop_ready      -> fragment becomes joint dloop_formation
      koff2   _dloop_nascent    -> joint reverses         dloop_disruption
      kdext   _dloop_nascent    -> extension              dext

    Elongation is absent from that list on purpose: it is deterministic, not a
    stochastic event, and sweeps `_extending` once per step
    (extend_all_processively).

    In each competition the forward rate is flat and the backward rate carries
    the stability of the paired tract:
      koff1 = r_off1 * koff1_adj**min(n, n(koff1_clip_nt))     vs  kdloop = r_dloop
      koff2 = c * r_dext * 2**(-(L - l_mid) / l_half) * S**m   vs  kdext = r_dext
    koff1 counts Rad51 triplets n (n_triplets) and stops decreasing past
    koff1_clip_nt matched nt. l_min is the shortest matched length a fragment
    needs to become a D-loop. koff2 uses the matched length L in nt: a clean
    joint of l_mid nt extends with probability 1/2 (c, koff2_midpoint_factor,
    corrects for n_dext), koff2 halves every l_half nt, and each of the m
    tolerated mismatches multiplies it by S.

    D-loop extension is not a single event. Before Pol delta can copy the
    donor, proteins have to be brought to the 3' end of the invading strand,
    one after the other. For example:
      1. Rad54 clears Rad51 off the 3' end, so the end is free,
      2. RFC binds the primer/template junction and loads the PCNA clamp,
      3. Pol delta binds PCNA and starts synthesis.
    The synthesis itself is fast (~45 kb/h in BIR, Mendiboure 2026: the 396 nt
    read by the DLE assay take ~30 s). What takes time is the assembly. So
    kdext is cut into n_dext steps in a row, each at n_dext * r_dext. The mean
    time to extension stays 1/r_dext, but the times are less spread out
    (CV = 1/sqrt(n_dext)), and a D-loop that just formed cannot extend right
    away. The steps are a model, not one step per protein. If koff2 undoes the
    D-loop halfway, what was assembled on it is lost. n_dext = 1 is the old
    single exponential.

    How an event becomes an action on one specific entity
    -----------------------------------------------------
    Deliberately two stages:

      1. HOW MANY fire this step. Drawn in simulation.py from the pool sizes
         reported by get_population_sizes(), as Binomial(pool_size, p). Two
         events competing for the same pool are drawn as nested Binomials so
         they stay mutually exclusive.
      2. WHICH entities they hit. Done here by select_step_targets(), sampling
         without replacement so no entity undergoes two events in one step.

    The split is exact, not an approximation, and that is worth seeing. The
    obvious implementation would toss one biased coin per entity: N tosses for
    N fragments. Drawing Binomial(N, p) answers "how many of those N coins came
    up heads" in a SINGLE draw, and picking that many entities at random
    without replacement decides WHICH ones. The two procedures give the same
    distribution; the second costs one draw instead of N. select_step_targets
    explains how competing events are kept from picking the same entity.

    Nascent D-loops are the exception: koff2 depends on each joint's length and
    mismatches, so there is no common p to draw a Binomial from. They are few
    (0-3 alive), so draw_dloop_fates simply tosses one coin per joint.

    Occupancy invariants
    --------------------
    Both are load-bearing, and breaking either fails silently:

      1. Live fragments and D-loops occupy pairwise DISJOINT intervals. They may
         touch (an extension stops flush against its wall) but never overlap.
         Enforced by the padded blocking scheme, see _get_blocked_interval.
      2. A fragment's uid IS its start position. kmer_sampling sets both from
         the same k-mer site, and `start` never moves afterwards (only `end`
         grows). So the KEYS of `self.fragments` are exactly the fragment start
         positions, and "does a fragment start at position q?" is simply
         `q in self.fragments`, with no second structure to keep in sync.
         _obstacle_positions depends on this.
    """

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
        # Association table: every (filament site, genomic locus) pair whose
        # k-mer matches, laid out contiguously BY DONOR BIN so that the pairs of
        # one bin are a contiguous slice. Parallel arrays, one entry per pair.
        # Built once, shared, ~9 MB. Read by kmer_sampling.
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

        # Exo1 resection front: the lowest exposed nt index. Convention 0 = 5',
        # size-1 = 3'/DSB, so resection starts at the 3' end (front = size) and
        # DECREASES toward 0. Nt [0, front) are still duplex: no k-mer site
        # there is open and no D-loop reaches into it. 0 = fully exposed.
        "resection_front",

        # Nucleation length scale (matched nt): koff1 plateaus past it, and a
        # fragment or a D-loop shorter than it cannot form a joint.
        "l_min",
        # Rdh54 roadblocks: density (per kb) of the per-cell Poisson map, and
        # whether they also stop Rad51 3' extension (else only Rad54 is blocked).
        # 0 = rdh54 deletion.
        "rdh54_per_kb",
        "rdh54_blocks_elongation",
        # Heteroduplex rejection: each tolerated mismatch multiplies koff2 by S
        # (Sgs1-Msh2/Msh6; Sugawara 2004, Datta 1996). 1.0 = no rejection.
        "reject_stringency_S",

        # =====================================================================
        # Private shared / config
        # =====================================================================
        "_n_timepoints",
        "_capture_every",
        "_koff1_adj_table",
        # koff2 (1/min) of a clean joint, indexed by matched length (nt).
        "_koff2_rate_table",
        "_r_dext",
        "_n_dext",
        "_time_grid",
        # =====================================================================
        # Private per-replicate mutable helpers
        # =====================================================================
        # How many entities cover each k-mer site. A site is free iff its count
        # is 0, so this is what kon rejects against. _n_open is the running
        # count of zeros, updated by the same loops that write the counts.
        "_blocked_counts",
        "_n_open",

        # This cell's Rdh54 positions, sorted. Drawn once by place_rdh54.
        "_rdh54",

        # Donor-bin sampling law, rebuilt on every move: cumsum(viewpoint *
        # _bin_pairs). _bin_cdf is the Python-list mirror that kmer_sampling
        # bisects; _bin_w is the numpy scratch buffer used to build it.
        "_bin_w",
        "_bin_cdf",

        # Event pools. Each is an IndexedSet: a set that can ALSO be indexed
        # like a list, which is what _floyd_sample needs to fetch "element
        # number 7" without walking the whole set. One fragment can sit in
        # several pools at once.
        "_fragment_ids",   # koff1: every live fragment
        "_extending",      # elongation: not yet stopped by a wall
        "_dloop_ready",    # kdloop: matched length >= l_min
        "_dloop_nascent",  # koff2 vs kdext: every live D-loop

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
        self._koff2_rate_table: tuple[float, ...] = ()
        self._r_dext: float = 0.0
        self._n_dext: int = 1
        self._time_grid: kn.TimeGrid | None = None
        self.l_min: int = -1
        self.rdh54_per_kb: float = -1.0
        self.rdh54_blocks_elongation: bool = True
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
        # Do not convert to ndarray: accesses are scalar reads and ~20-element
        # increments, sizes where numpy dispatch costs more than the work.
        self._blocked_counts: list[int] = [0] * self.n_kmer_sites
        self._n_open: int               = int(self.n_kmer_sites)
        # Fully exposed by default; Simu moves it to the 3' end before the run.
        self.resection_front: int       = 0
        self._rdh54: list[int]          = []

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
        Mark the large shared arrays read-only once the template is built, so
        that a replicate cannot mutate data every other replicate sees.

        Defence in depth only: the read-only flag does not survive pickling, so
        after the MPI broadcast these arrays are writable again on worker ranks.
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
        Call exactly once, on the template filament.

        `hic_epsilon` softens the Hi-C map: contacts recorded as exactly zero
        get a small floor, so a bin is never made unreachable by sequencing
        depth alone. See the inline note for how the floor is scaled.
        """

        # --- Hi-C / DSB ---
        H = np.asarray(hicmap, dtype=np.float64)

        if hic_epsilon > 0.0:
            s = H.sum(axis=1)
            S = s.sum()
            if S > 0.0:
                # Scale the floor by expected contact under bin independence,
                # B[i,j] = s_i * s_j / S, rather than using a flat value. A zero
                # next to well-covered bins reads as a sampling artefact and
                # gets a real floor; a zero in a sequencing desert stays ~0.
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
        # A locus whose bin is absent from the cooler is DROPPED: with no Hi-C
        # row it has no contact weight, so the sampler could never score it.
        keep = keys_sorted[at] == occ_keys
        pair_bin = cols_sorted[at[keep]]
        occ = occ[keep]
        site_of = site_of[keep]

        # Group by bin so a bin's pairs form one contiguous slice: picking a
        # pair inside a bin is then a single uniform index. Stable sort, purely
        # so the layout is reproducible run to run.
        order = np.argsort(pair_bin, kind="stable")
        pair_bin = pair_bin[order]
        site_of = site_of[order]
        occ = occ[order]

        pos = occ[:, 2]
        strand = occ[:, 1]
        if pos.max(initial=0) > 0xFFFFFFFF or strand.max(initial=0) > 1:
            raise ValueError("Occurrence positions/strands do not fit the pair table.")

        # Do not convert to ndarray: kmer_sampling reads single elements and
        # wants plain ints back, which ndarray indexing would box.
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
            l_min: int,
            koff1_clip_nt: int | None = None,
            rdh54_per_kb: float,
            rdh54_blocks_elongation: bool = True,
            r_dext: float,
            n_dext: int = 1,
            l_mid: float,
            l_half: float,
            reject_stringency_S: float = 1.0,
            time_grid: kn.TimeGrid,
    ) -> None:
        """
        Bind dataset-level scalars and rebuild the derived tables.

        Call once per dataset on the template, before its first
        `spawn_replicate`. Replicates share the resulting tables by reference.

        koff1 models disruption of Rad51-bound presynaptic fragments. With a
        3-nt Rad51 footprint, stabilization steps by triplets (koff1_adj=0.7 ->
        1.0, 0.7, 0.49, ...). Past koff1_clip_nt matched nt the table holds its
        value: a tract that long is already unique in the yeast genome and the
        per-triplet stabilization plateaus (Qi 2015); without that floor the
        geometric decay runs to ~0 and makes long fragments irreversible.
        koff1_clip_nt = None takes l_min.

        l_min is the shortest matched length for a fragment to become a D-loop.

        koff2 is set relative to extension, so that its two parameters each do
        one thing: l_mid is the matched length at which a clean joint extends
        with probability 1/2, whatever r_dext and n_dext, and koff2 halves every
        l_half nt around it (the width of the threshold):
            koff2(L) = c * r_dext * 2**(-(L - l_mid) / l_half)
        with c = koff2_midpoint_factor(n_dext). Each mismatch multiplies it by
        reject_stringency_S. kdext is flat: n_dext steps of n_dext * r_dext
        each, so the mean time to extension is 1/r_dext whatever n_dext, and
        r_dext only sets the pace.
        """
        koff1_adj = float(koff1_adj)
        l_min = int(l_min)
        koff1_clip_nt = l_min if koff1_clip_nt is None else int(koff1_clip_nt)
        rdh54_per_kb = float(rdh54_per_kb)
        r_dext = float(r_dext)
        if n_dext != int(n_dext) or int(n_dext) < 1:
            raise ValueError(f"n_dext must be an integer >= 1 (got {n_dext}).")
        n_dext = int(n_dext)
        l_mid = float(l_mid)
        l_half = float(l_half)
        reject_stringency_S = float(reject_stringency_S)

        if l_min < self.ksize:
            raise ValueError(
                f"l_min ({l_min}) must be >= ksize ({self.ksize}): below the "
                "seed length every fragment would already be D-loop ready."
            )
        if koff1_clip_nt < self.ksize:
            raise ValueError(
                f"koff1_clip_nt ({koff1_clip_nt}) must be >= ksize ({self.ksize}): "
                "below the seed length koff1 would not depend on length at all."
            )
        if rdh54_per_kb < 0.0:
            raise ValueError("rdh54_per_kb must be >= 0.")
        if r_dext <= 0.0:
            raise ValueError(
                f"r_dext must be > 0 (got {r_dext}): koff2 is set relative to "
                "it, so with r_dext = 0 nascent D-loops would never resolve."
            )
        if not math.isfinite(l_mid):
            raise ValueError(f"l_mid must be finite (got {l_mid}).")
        if l_half <= 0.0:
            raise ValueError(f"l_half must be > 0 (got {l_half}).")
        if reject_stringency_S < 1.0:
            raise ValueError(
                f"reject_stringency_S must be >= 1 (got {reject_stringency_S}): "
                "below 1 a mismatch would stabilize the joint."
            )

        max_power = (self.size // 3) + 2
        clip_power = n_triplets(koff1_clip_nt, self.ksize)
        self._koff1_adj_table = tuple(
            koff1_adj ** min(i, clip_power) for i in range(max_power)
        )
        k_mid = koff2_midpoint_factor(n_dext) * r_dext
        self._koff2_rate_table = tuple(
            k_mid * 2.0 ** (-(L - l_mid) / l_half) for L in range(self.size + 1)
        )
        self._r_dext = r_dext
        self._n_dext = n_dext
        self._time_grid = time_grid
        self.l_min = l_min
        self.rdh54_per_kb = rdh54_per_kb
        self.rdh54_blocks_elongation = bool(rdh54_blocks_elongation)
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
        if self.l_min < 1 or self._time_grid is None:
            raise RuntimeError(
                "Filament.spawn_replicate called before bind_dataset_params. "
                "Bind the per-dataset parameters for the current dataset first."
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
        new._koff2_rate_table = self._koff2_rate_table
        new._r_dext = self._r_dext
        new._n_dext = self._n_dext
        new._time_grid = self._time_grid
        new.l_min = self.l_min
        new.rdh54_per_kb = self.rdh54_per_kb
        new.rdh54_blocks_elongation = self.rdh54_blocks_elongation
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
        """Hand out the next D-loop id: 0, 1, 2, ...

        Deliberately NOT the start position, unlike fragments. The tracker keeps
        one record per D-loop for the whole life of the cell, dead ones included
        (they are what summarize() and the JSON export read), so an id has to
        stay unique over TIME, not just among the D-loops currently alive. Start
        positions do get reused: a joint reverses and another forms at the same
        place later, which happens in essentially every cell. Keying on position
        would silently overwrite the earlier record.
        """
        uid = self._dloop_uid_counter
        self._dloop_uid_counter += 1
        return uid

    def _add_fragment(self, fragment: fg.Fragment) -> None:
        """Register a new fragment. `_fragment_ids` mirrors the keys of
        `fragments`, because _floyd_sample needs O(1) access BY INDEX and a
        plain dict cannot do that."""
        self.fragments[fragment.uid] = fragment
        self._fragment_ids.add(fragment.uid)

    def _add_to_extending(self, uid: int) -> None:
        self._extending.add(uid)

    def _block_interval(self, left: int, right: int) -> None:
        """Mark [left, right) as covered by one more entity.

        Counters rather than booleans because blocked ranges from neighbouring
        entities can overlap, so freeing one must not reopen sites the other
        still covers. `_n_open` is updated in the same pass: a site only leaves
        the free pool on the 0 -> 1 transition."""
        counts = self._blocked_counts
        n_closed = 0
        for i in range(left, right):
            c = counts[i]
            counts[i] = c + 1
            if c == 0:
                n_closed += 1
        self._n_open -= n_closed

    def _promote_if_dloop_ready(self, fragment: fg.Fragment) -> None:
        """Add the fragment to the dloop-ready pool once its MATCHED length
        reaches l_min. Ready fragments keep elongating in `_extending`; the two
        pools overlap."""
        if fragment.size - fragment.n_mismatches >= self.l_min:
            self._dloop_ready.add(fragment.uid)

    def _get_blocked_interval(self, start: int, end: int) -> tuple[int, int]:
        """
        Half-open range of k-mer sites [left, right) made unavailable by an
        entity covering [start, end]: its body, plus a margin of
        ksize - 1 + kmer_spacing on the 5' side and kmer_spacing on the 3'.

        The 5' margin is what enforces the disjointness invariant. A site s
        spans [s, s + ksize - 1], so a site starting up to ksize - 1 BEFORE the
        entity would still overlap it. Blocking that margin means no fragment
        can ever nucleate on top of a live one.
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

    def _obstacle_positions(self):
        """Start positions of every fragment and D-loop: the walls a 3'
        extension stops against.

        A fragment is stored in `self.fragments` under its own start position
        (invariant 2 on the class), so that dict can be searched as it is and
        there is nothing to build.

        D-loops are stored under a plain counter instead, which says nothing
        about where they are (see _next_dloop_uid for why), so their starts do
        have to be gathered. Cheap in practice, since a cell rarely has more
        than one D-loop alive at a time. Hence the two branches.

        WARNING: in the common case the returned mapping IS the live
        `self.fragments` dict, not a copy. Callers must not add or remove
        fragments while holding it.
        """
        if not self.dloops:
            return self.fragments
        obstacles = set(self.fragments)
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
        stable. The per-triplet decay is floored past koff1_clip_nt matched nt (the
        table is pre-clipped in bind_dataset_params)."""
        n = n_triplets(fragment.size - fragment.n_mismatches, self.ksize)
        return self._koff1_adj_table[n]

    def _set_fate_probs(self, dloop: dl.Dloop) -> None:
        """Per-step probabilities of the two fates of a nascent joint, computed
        once at its creation (its size and mismatches never change after).

        koff2 is read from the clean-joint table, then raised by S per tolerated
        mismatch (heteroduplex rejection). p_ext is the chance to pass ONE of
        the n_dext extension steps (rate n_dext * r_dext). koff2 is the same at
        every step: we assume a joint is no harder to undo once RFC/PCNA are
        on it. The
        two compete exactly:
        p_off + p_ext = 1 - exp(-(koff2 + n_dext * r_dext) dt)."""
        m = dloop.n_mismatches
        koff2 = self._koff2_rate_table[dloop.size - m]
        if m:
            koff2 *= self.reject_stringency_S ** m
        p_off, p_ext = self._time_grid.competing_rates_to_probs(
            koff2, self._n_dext * self._r_dext)
        dloop.p_off = p_off
        dloop.p_any = p_off + p_ext


    # ------------------------------------------------------------------
    # Core dynamics
    # ------------------------------------------------------------------

    def dloop_disruption(self, uid: int, t: int, tracker: tr.Tracker) -> None:
        """koff2: reverse the nascent D-loop `uid`. Short and divergent joints
        reverse fastest (see _set_fate_probs), which is where donor
        discrimination happens.

        `uid` comes from draw_dloop_fates; the liveness guard keeps removal
        crash-safe.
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
        # and raise koff2 (heteroduplex rejection).
        if mismatches:
            last_mm = mismatches[-1]              # closest to the 3' invasion end
            for m in reversed(mismatches[:-1]):
                if last_mm - m <= mismatch_gap:
                    dloop_start = m + 1
                    roadblock_type = "het_block"
                    break
                last_mm = m

        dloop_size = fragment.end - dloop_start + 1
        n_dloop_mismatches = sum(1 for m in mismatches if m >= dloop_start)
        if dloop_size - n_dloop_mismatches < self.l_min:
            return
        donor_start = donor_end - dloop_size + 1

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
        self._set_fate_probs(new_dloop)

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

    def place_rdh54(self) -> None:
        """Draw this cell's Rdh54 map, fixed for its whole life: a Poisson
        process of rdh54_per_kb over the tail, so every D-loop of the cell sees
        the same roadblocks. Call after seeding."""
        n = np.random.poisson(self.size * self.rdh54_per_kb / 1000.0)
        self._rdh54 = np.sort(np.random.randint(0, self.size, n)).tolist()

    def find_5_prime_roadblock(self, fragment: fg.Fragment) -> tuple[int, str]:
        """Most 3' position that bounds the D-loop on the 5' side.

        Returns (dloop_start, roadblock_type). Considers:
          - Rdh54: the closest one at or 5' of fragment.end on the cell's map
          - 3' edge of any pre-existing D-loop sitting 5' of the fragment
          - donor sequence start (donor position 0)
          - resection front (nt 5' of it are still duplex)
          - filament start (position 0)
        Fragments in the swept interval are NOT obstacles: Rad54
        disrupts them along its path (handled by dloop_formation).
        """
        s = fragment.start
        donor_start = fragment.donor_start

        best_pos = -1
        best_start = 0
        best_type = "filament_0"

        i = bisect_right(self._rdh54, fragment.end) - 1
        if i >= 0:
            best_pos = self._rdh54[i]
            best_start = best_pos + 1
            best_type = "rdh54"

        dlp_end = max(
            (dlp.end for dlp in self.dloops.values() if dlp.end < s),
            default=None,
        )
        if dlp_end is not None and dlp_end > best_pos:
            best_pos = int(dlp_end)
            best_start = int(dlp_end) + 1
            best_type = "dloop"

        # Invading 5' past the donor's own start is impossible, so how much
        # donor lies 5' of the anchor is itself a floor.
        donor_floor = s - donor_start
        if donor_floor > best_start:
            best_pos = donor_floor - 1
            best_start = donor_floor
            best_type = "donor_0"

        # No heteroduplex 5' of the resection front: that tract is not ssDNA yet.
        if self.resection_front > best_start:
            best_pos = self.resection_front - 1
            best_start = self.resection_front
            best_type = "resection"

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
        """Add up to ``max_nt`` nt to the 3' end of ONE fragment.

        Rad51 elongates into the donor duplex until it meets a wall, checked in
        this order: FILAMENT_END / DONOR_END (a sequence runs out), RDH54 (if
        rdh54_blocks_elongation), OBSTACLE (another entity is in the way),
        MISMATCH (homology breaks).

        The reason lands on ``fragment.edge_reason``, and for OBSTACLE the
        blocking position on ``fragment.edge_position``, so the caller can tell
        a temporary wall from a permanent one: an obstacle may vanish when its
        owner dissociates, the others never do.

        Homology rule: an isolated mismatch is tolerated and counted, but a
        second one within ``mismatch_gap`` nt of the previous ends the
        extension. Tolerated mismatches stay in the fragment and later feed the
        koff1 and kdext stability terms.
        """

        # Clear last step's stop state before re-deciding it below.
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

        # Clip the requested budget to whichever runs out first, the filament or
        # the donor sequence, and remember which one it was.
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

        # Rdh54 sits in a Rad51-free gap: pairing cannot run through it.
        if self.rdh54_blocks_elongation:
            j = bisect_left(self._rdh54, frag_start)
            if j < len(self._rdh54) and self._rdh54[j] < frag_start + budget:
                budget = self._rdh54[j] - frag_start
                boundary_reason = fg.EdgeReason.RDH54
                if budget == 0:
                    fragment.edge_reason = fg.EdgeReason.RDH54
                    return

        # Nearest wall inside the window. Walking the window rather than the
        # obstacle list costs O(distance to the wall) instead of O(obstacles),
        # and the window is only a few nt wide. Ascending order means the first
        # hit is also the closest.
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

        # Walk the window base by base, applying the homology rule: an isolated
        # mismatch is tolerated and recorded, but a second one within
        # mismatch_gap nt of the previous mismatch ends the extension. The
        # previous mismatch may date from an earlier step, hence the carry-over
        # via fragment.last_mismatch. A scalar byte loop beats numpy here: only
        # a few nt per step, so dispatch would cost more than the comparison.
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

        # A boundary only really stopped us if the fragment actually reached it.
        # Falling short means a mismatch ended the run first, and that reason
        # has already been recorded.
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
        """Advance every still-elongating fragment by r_elong * dt nucleotides.

        Unlike the five kinetic events, elongation is DETERMINISTIC: Rad51 pulls
        at a fixed velocity, so nothing is drawn here.

        The per-step budget r_elong * dt is rarely a whole number of bases, so
        each fragment carries a fractional accumulator ``ext_acc``: it spends
        floor(acc) nt now and carries the remainder over. At 1.5 nt/step a
        fragment grows 1, 2, 1, 2, ..., so the long-run rate matches r_elong
        instead of being rounded down (too slow) or up (too fast) forever.

        A fragment leaves the pool on a PERMANENT wall (mismatch, end of either
        sequence), but one stopped by an OBSTACLE stays and is retried, because
        the blocking entity may dissociate and free the way.
        """
        if not self._extending:
            return

        nt_per_step: float = r_elong * dt_minutes
        if nt_per_step <= 0.0:
            return

        # Walls a 3' extension stops against. Usually the live `fragments` dict
        # itself and NOT a copy, so nothing in this loop may create or destroy a
        # fragment. See _obstacle_positions.
        obstacles = self._obstacle_positions()

        # Fragments that hit a permanent wall are collected here and removed
        # after the loop, so the IndexedSet can be iterated in place.
        to_remove: list[int] = []

        for fragment_id in self._extending:
            fragment = self.fragments[fragment_id]

            # Was this fragment already stopped on an earlier step?
            reason = fragment.edge_reason
            if reason != fg.EdgeReason.NONE:
                if reason == fg.EdgeReason.OBSTACLE:
                    if fragment.edge_position in obstacles:
                        # Wall still there. Freeze the accumulator rather than
                        # letting it buffer nt, otherwise the fragment would
                        # lurch forward when the wall finally clears.
                        continue
                    # Wall gone: the blocking entity dissociated. Resume.
                    fragment.edge_reason   = fg.EdgeReason.NONE
                    fragment.edge_position = -1
                else:
                    # Mismatch or end of sequence: permanent, so stop retrying.
                    to_remove.append(fragment_id)
                    continue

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
                self._promote_if_dloop_ready(fragment)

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


    def get_population_sizes(self) -> tuple[int, int, int, int]:
        """
        Population sizes used to sample the per-step fragment events.
        n_free   : k-mer association trials on free filament space
        n_bound  : bound fragments (extending + dead-end)
        n_ext    : fragments still elongating
        n_dloop_ready  : fragments with matched length >= l_min (D-loop eligible)
        Nascent D-loops are drawn one by one (draw_dloop_fates), not by count.
        """
        n_free          = self._n_open // (self.ksize + self.kmer_spacing)
        n_bound         = len(self.fragments)
        n_ext           = len(self._extending)
        n_dloop_ready   = len(self._dloop_ready)

        return n_free, n_bound, n_ext, n_dloop_ready

    @staticmethod
    def _floyd_sample(pool, k: int) -> list[int]:
        """Draw ``k`` DISTINCT elements of ``pool``, every subset equally likely.

        Shuffling the pool and taking the first k would cost O(n) even for k=1
        or 2, which is the usual case here. Floyd's algorithm gets the identical
        distribution in O(k), by induction on the pool size: given a uniform
        sample of size k-1 from the first n-1 elements, draw a candidate `t` in
        [0, j] and keep it if free, otherwise take element `j`, which cannot be
        taken because it was out of range last round. That one substitution is
        what keeps every subset equally likely, with no draw ever rejected.

        ``k`` is capped at ``len(pool)``: a step cannot disrupt more fragments
        than exist, so asking for more selects each entity once.

        Returns uids in arbitrary (set-iteration) order. Callers must not read
        anything into that order.
        """
        n = len(pool)
        if k >= n:
            return [pool[i] for i in range(n)]
        if k <= 0:
            return []
        chosen: set[int] = set()
        for j in range(n - k, n):
            t = int(random.random() * (j + 1))
            chosen.add(j if t in chosen else t)
        return [pool[i] for i in chosen]

    def select_step_targets(
        self,
        n_koff1: int,
        n_kdloop: int,
    ) -> tuple[list[int], list[int]]:
        """Turn this step's fragment event counts into the fragments they hit.

        simulation.py decided how many events fire, this decides which objects.
        No entity may undergo two events in the same step, so the draws are made
        disjoint by construction rather than by arbitrating collisions, which
        would favour whichever event is arbitrated first.

        Returns (koff1_uids, kdloop_uids).
        """
        # kdloop draws first, from the smaller pool: every dloop-ready fragment
        # is a fragment but not the reverse, so the pools overlap and cannot be
        # drawn together. koff1 then draws from the complement, which costs a
        # walk over all fragments and only happens when a D-loop forms.
        kdloop_uids = self._floyd_sample(self._dloop_ready, n_kdloop) if n_kdloop else []
        if n_koff1 <= 0:
            koff1_uids: list[int] = []
        elif kdloop_uids:
            kd = set(kdloop_uids)
            eligible = [u for u in self._fragment_ids if u not in kd]
            koff1_uids = self._floyd_sample(eligible, n_koff1)
        else:
            koff1_uids = self._floyd_sample(self._fragment_ids, n_koff1)

        return koff1_uids, kdloop_uids

    def draw_dloop_fates(self) -> tuple[list[int], list[int]]:
        """koff2 vs kdext: one uniform draw per nascent D-loop, against the
        probabilities set at its creation (_set_fate_probs):

            u < p_off          -> koff2 (reversal)
            p_off <= u < p_any -> one more extension step; after the n_dext-th
                                  the D-loop is extended (kdext)
            otherwise          -> stays nascent

        With n_dext = 3, for instance: step 1 clears the 3' end, step 2 loads
        PCNA, step 3 brings Pol delta and the D-loop goes to kdext_uids.

        One draw can only fall in one interval, so a joint gets at most one fate
        per step. Called on the start-of-step pool, before kdloop adds new joints.

        Returns (koff2_uids, kdext_uids).
        """
        koff2_uids: list[int] = []
        kdext_uids: list[int] = []
        dloops = self.dloops
        n_dext = self._n_dext
        for uid in self._dloop_nascent:
            dloop = dloops[uid]
            u = random.random()
            if u < dloop.p_off:
                koff2_uids.append(uid)
            elif u < dloop.p_any:
                dloop.dext_step += 1
                if dloop.dext_step == n_dext:
                    kdext_uids.append(uid)
        return koff2_uids, kdext_uids

    def kmer_sampling(
        self,
        t: int,
        donors: list[dn.Donor],
        bins_parsed: list[tuple[int, int]],
        tracker: tr.Tracker
    ) -> None:

        """kon: nucleate one microhomology (fragment) on a free k-mer site.

        A "pair" here is one (filament site, genomic locus) combination whose
        k-mer matches; the association table holds all of them. This method
        draws exactly one such pair, with

            P(site, locus)  proportional to  viewpoint[bin(locus)] * free(site)

        That is the entire law: a pair's weight is the Hi-C contact of its bin,
        and nothing else. It is worth saying why, because one might expect
        abundant k-mers to be favoured. They are not, and the reason is that the
        abundance cancels. A bin holding c copies of a k-mer gets c times the
        weight, but then splits its pick c ways among them. Only contact
        survives.

        That cancellation is what allows the three cheap steps below instead of
        a weighted draw over millions of pairs:

          1. draw the BIN, with weight viewpoint[b] * (number of pairs in b).
             Pair counts are static, so relocating the filament only recomputes
             an n_bins CDF, never anything scaled by filament length or genome
             size;
          2. take a UNIFORM pair inside that bin. Exact, because pairs sharing a
             bin share a weight, and the table stores them contiguously;
          3. reject and retry if the drawn site is already covered. This is what
             restricts the law to free sites without ever enumerating them.

        The locus IS the pair, so nothing has to be looked up afterwards.
        """
        cdf = self._bin_cdf
        total = cdf[-1]
        if total <= 0.0:
            return

        blocked = self._blocked_counts
        bin_ptr = self._bin_ptr
        pair_site = self._pair_site
        rand = random.random

        # A bin with zero weight can never be returned: its CDF entry ties with
        # its predecessor, and bisect_right skips over ties. So the pair slice
        # below is never empty and `pair` is always valid.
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

        # uid == start, deliberately: it is what lets `self.fragments` serve as
        # the fragment-start index read by _obstacle_positions. Keep them equal.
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
        # A bare seed is already ready when l_min == ksize.
        self._promote_if_dloop_ready(fragment)
        self.update_open_sites_fill(fragment.start, fragment.end)

    def move(self, new_bin_id: int, force: bool = False) -> None:
        """
        Relocate the filament to a new Hi-C bin.

        The bin sets which contacts are likely, so moving means swapping the
        viewpoint row and rebuilding the donor-bin sampling law. O(n_bins), and
        independent of both filament length and genome-wide k-mer counts.
        Nothing is cached per visited bin, so memory does not grow with the
        number of relocations.
        """

        if new_bin_id == self.current_bin_id and not force:
            return

        self.current_bin_id = new_bin_id
        self.viewpoint = self.hicmap[new_bin_id, :]
        self._rebuild_bin_cdf()

    def dext(self, uid: int, t: int, tracker: tr.Tracker) -> bool:
        """kdext: the nascent D-loop `uid` is extended. The extended joint is
        disassembled (Srs2/Mph1; Piazza 2019) and the search starts over from
        the DSB bin (restart_search): a cell can extend several times, until
        the search is stopped at r_stop (simulation.py). kdext is flat: donor
        discrimination is done by koff2 clearing the weak joints first.
        Returns True when the extension happened.

        `uid` comes from draw_dloop_fates; the liveness guard keeps it
        crash-safe.
        """
        dloop = self.dloops.get(uid)
        if dloop is None or uid not in self._dloop_nascent:
            return False

        tracker.counter["n_recomb"] += 1
        tracker.extensions.append((t, dloop.donor_id))
        if tracker.t_recombination == -1:
            tracker.recombination_donor = tracker.donor_name_of(dloop.donor_id)
            tracker.t_recombination = t
        rec = tracker.dloops[uid]
        rec["t_recombination"] = t
        rec["period"] = t - int(rec["t_creation"]) + 1

        tracker.remove_dloop(t, dloop.donor_id, dloop.size)
        self._remove_dloop_by_uid(uid)
        self.restart_search(t, tracker)
        return True

    def restart_search(self, t: int, tracker: tr.Tracker) -> None:
        """Back to square one after an extension: the broken end, released from
        the extended joint, searches afresh from the DSB bin, as at onset. Every
        fragment and nascent D-loop is dropped, without being booked as koff1
        or koff2. What belongs to the cell, not to the search, is kept: the
        resection front and the Rdh54 map."""
        for dlp in self.dloops.values():
            tracker.remove_dloop(t, dlp.donor_id, dlp.size)
            rec = tracker.dloops[dlp.uid]
            rec["t_disruption"] = t
            rec["period"] = t - rec["t_creation"] + 1
        self.dloops = {}
        self._dloop_nascent.clear()
        # shed also reopens every site, those of the D-loops cleared above included
        self.shed(t=t, tracker=tracker, frags=True, dloops=False)
        self.move(self.dsb_bin_id, force=True)

    def shed(
            self,
            t: int,
            tracker: tr.Tracker,
            *,
            frags: bool,
            dloops: bool,
    ) -> None:

        """Clear filament state on a relocation.

        Models how much of the search is lost when the filament moves to a new
        genomic neighbourhood:
          frags  : the fragments (synaptic complexes) dissociate -- in effect a
                   koff1 paid on every move (YAML shed_frags);
          dloops : the D-loops dissociate too, booked as koff2. Only when D-loops
                   do not anchor the filament (YAML anchor_dloops: false); an
                   anchored filament never leaves its D-loops behind.

        NOTE: this empties `fragments` / `dloops` wholesale rather than going
        through _remove_fragment / _remove_dloop_by_uid, so every structure
        mirroring them must be cleared by hand below. Add a new pool to the
        class and you must clear it here too.
        """
        if not (frags or dloops):
            return

        if frags:
            for frag in self.fragments.values():
                tracker.remove_fragment(t, frag.donor_id, frag.size)
            self.fragments = {}
            self._fragment_ids.clear()
            self._extending.clear()
            self._dloop_ready.clear()

        # Each D-loop torn down here is booked as a koff2 reversal, so that the
        # counter stays a count of reversals however they were caused.
        if dloops:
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

        Do not convert the result to ndarray: kon searches it thousands of times
        between two moves, and bisect_right on a list is several times faster
        there than numpy's scalar searchsorted.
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

    def update_open_sites_free(self, start: int, end: int) -> None:
        """
        Release the sites covered by a departing fragment or D-loop. Mirror of
        _block_interval: a site rejoins the free pool on the 1 -> 0 transition.
        """
        left, right = self._get_blocked_interval(start, end)
        # Inlined rather than calling _release_interval: this runs on every
        # koff1, the hottest removal path.
        counts = self._blocked_counts
        n_opened = 0
        for i in range(left, right):
            c = counts[i] - 1
            counts[i] = c
            if c == 0:
                n_opened += 1
        self._n_open += n_opened

    def _release_interval(self, left: int, right: int) -> None:
        """Mark [left, right) as covered by one entity less. Mirror of
        _block_interval: a site rejoins the free pool on the 1 -> 0 transition."""
        counts = self._blocked_counts
        n_opened = 0
        for i in range(left, right):
            c = counts[i] - 1
            counts[i] = c
            if c == 0:
                n_opened += 1
        self._n_open += n_opened

    def _resection_lock(self) -> int:
        """Number of k-mer sites the resection front still holds closed: the
        site i spans nt [i, i + ksize - 1], so it is on exposed ssDNA iff
        i >= front. Sites [0, lock) are closed."""
        return min(max(self.resection_front, 0), self.n_kmer_sites)

    def update_open_sites_full(self) -> None:
        """Rebuild the blocking state from scratch (initialization / reset).

        Exact but O(n_kmer_sites); the runtime uses the incremental
        update_open_sites_fill / _free / _on_extension instead. The resection
        front counts as one more blocking entity over the unresected sites.
        """
        self._blocked_counts = [0] * self.n_kmer_sites
        self._n_open = self.n_kmer_sites

        lock = self._resection_lock()
        if lock > 0:
            self._block_interval(0, lock)
        for entity in (*self.fragments.values(), *self.dloops.values()):
            left, right = self._get_blocked_interval(entity.start, entity.end)
            self._block_interval(left, right)

    def advance_resection(self, new_front: int) -> None:
        """Move the resection front 5' to `new_front` and open the k-mer sites it
        uncovers. The front only ever moves toward 0: Exo1 does not re-anneal.
        Called once per step while resection runs, so kept to a few compares
        (the lock arithmetic of _resection_lock, inlined)."""
        old = self.resection_front
        if new_front >= old:
            return
        if new_front < 0:
            new_front = 0
        self.resection_front = new_front
        n = self.n_kmer_sites
        hi = old if old < n else n
        if new_front < hi:
            self._release_interval(new_front, hi)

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

    def update_records(
        self,
        t: int,
        tracker: tr.Tracker,
    ) -> None:
        """Snapshot the filament into the occupancy map and the contact bins.

        Called on the capture stride, not every step. Two outputs:

        occupancy row: one code per filament base, giving the state of the
        filament over time.
            0 free
            1 heterologous, bound but not invaded
            2 homologous, bound but not invaded
            3 heterologous, invaded (D-loop)
            4 homologous, invaded (D-loop)

        contact bins: bp of filament currently engaged with each genomic bin,
        counted twice over, once for all entities and once for D-loops alone.
        This is the simulated counterpart of a 4C profile.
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
