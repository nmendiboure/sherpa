"""The filament: the resected 3' ssDNA tail, Rad51-coated, searching the genome for homology.

The class holds the state of one cell's filament and its events (kon, koff1, kdloop, koff2,
kclip, kdext, elongation, moves), in the order of the steps of docs/model.md. What it reads but
does not own lives beside it:

    sites.py      which k-mer sites are free (SiteMap)
    pairs.py      the (site, genomic locus) association table kon draws from (PairTable)
    rates.py      the per-step probabilities of one parameter set (Rates)
    homology.py   how far a joint pairs: 3' wall, 3' tail, 5' bound
    joints.py     the fragments and D-loops themselves
"""

import random
from bisect import bisect_right

import numpy as np
from numpy.typing import NDArray

import sherpa.kmerization as km
import sherpa.model.genome as gn
import sherpa.model.homology as hom
import sherpa.model.joints as jt
import sherpa.model.rates as rts
import sherpa.model.tracker as tr
from sherpa.model.indexset import IndexedSet
from sherpa.model.pairs import PairTable
from sherpa.model.sites import SiteMap

# kon: draws before giving up on finding an unblocked site (see kmer_sampling).
# A backstop, not a tuning knob: kon only fires when free sites exist, so the
# rejection loop always terminates, in ~3.5 draws on average.
_KON_MAX_TRIES = 128

# np.random.binomial, looked up once: the same function (a method of numpy's global
# RandomState, the one np.random.seed seeds), without two module lookups per call.
_binomial = np.random.binomial


FloatArray = NDArray[np.float64]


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
    route out of each of the first two states. An extended joint leaves the
    filament; the rest of the filament (its fragments and D-loops) carries on
    where it is, until the search is stopped (k_stop, simulation.py).

    Terminal and internal joints
    ----------------------------
    Pol delta primes from the 3' end of the invading strand, so it needs that
    end paired. A joint whose homology with its donor runs (in register) to
    the 3' end of the filament is terminal: kdext can fire. Otherwise the
    filament 3' of the joint is a non-homologous flap of tail_3p nt; from
    l_flap nt on (YAML, 30 by default), Rad1-Rad10 must clip it first (kclip), and only then can
    kdext fire. koff2 competes at both steps. LYS2 joints are terminal; nearly
    every off-target joint is internal.

    The six events, and the pool each draws from
    --------------------------------------------
      kon     free k-mer sites  -> new fragment           kmer_sampling
      koff1   all fragments     -> fragment dissociates   fragment_disruption
      kdloop  all fragments     -> fragment becomes joint dloop_formation
              (only those of matched length >= l_commit can)
      koff2   _dloop_nascent    -> joint reverses         dloop_disruption
      kclip   _dloop_nascent    -> 3' flap clipped        dloop_clip
              (internal joints only, needs_clip)
      kdext   _dloop_nascent    -> extension              dext
              (terminal joints, or internal ones once clipped)

    Elongation is absent from that list on purpose: it is deterministic, not a
    stochastic event: a fragment jumps to its precomputed wall the step
    after it forms (extend_to_walls).

    In each competition the forward rate is flat and the backward rate carries
    the stability of the paired tract. k_X are the YAML rates (1/min); koff1(n)
    and koff2(L, m) are derived from them per fragment and per D-loop (rates.py):
      koff1(n)    = k_off1 * koff1_adj**min(n, n(l_commit))       vs  k_dloop
      koff2(L, m) = k_off2 * 2**(-(L - l_ref) / l_half) * s_mm**m    vs  k_dext
                                                                  (or k_clip first)
    koff1 counts Rad51 triplets n (n_triplets). l_commit is the commitment
    length: past it the paired tract is stable (koff1 stops decreasing, Qi 2015:
    ~15 nt resist facilitated exchange) and it can become a D-loop. koff1 stays
    on its plateau above l_commit: Srs2, Mph1 and the like still undo it. koff2
    uses the matched length L in nt: k_off2 is the rate of a clean joint of l_ref
    nt. P(extension) = k_dext / (k_dext + koff2), so the odds of extension are
    k_dext / k_off2 at l_ref and double every l_half nt (a logistic in L).
    Each of the m tolerated mismatches multiplies koff2 by S, i.e. costs
    l_half * log2(S) nt.

    D-loop extension is one exponential event at k_dext. The assembly before
    synthesis (Rad51 off the 3' end, RFC/PCNA, Pol delta) could be several
    steps in a row, but DLC and DLE do not constrain their number (X1000:
    posterior on n_dext = prior), so the model keeps the single step.

    How an event becomes an action on one specific fragment
    -------------------------------------------------------
    Every fragment carries its own per-step (p_off, p_any), read from
    Rates.frag_fates by its matched length, as every D-loop carries its own
    (Rates.set_dloop_fates). One uniform u per fragment would settle its fate:
    u < p_off -> koff1, u < p_any -> kdloop, else nothing. That is N draws per
    step for a ~2 % chance each, so draw_frag_fates thins instead:

      1. c ~ Binomial(N, p_max), p_max the largest p_any of the table: how
         many fragments are candidates. Same law as one p_max coin each.
      2. which c, without replacement, from the one pool of all fragments.
      3. u ~ U[0, p_max) per candidate, against its own p_off and p_any.

    P(koff1) = p_max * p_off / p_max = p_off, the same for kdloop: exact, at
    most one fate per fragment, and ~1 candidate per step whatever N.

    Nascent D-loops are few (0-3 alive), so draw_dloop_fates simply tosses one
    coin per joint: koff2, or its forward step (kclip while it needs_clip,
    kdext otherwise).

    Occupancy invariants
    --------------------
    Both are load-bearing, and breaking either fails silently:

      1. Live fragments and D-loops occupy pairwise DISJOINT intervals. They may
         touch (an extension stops flush against its wall) but never overlap.
         Enforced by the padded blocking scheme, see SiteMap.interval.
      2. A fragment's uid IS its start position. kmer_sampling sets both from
         the same k-mer site, and `start` never moves afterwards (only `end`
         grows). So the KEYS of `self.fragments` are exactly the fragment start
         positions, and "does a fragment start at position q?" is simply
         `q in self.fragments`, with no second structure to keep in sync.
         _obstacle_positions depends on this.
    """

    __slots__ = (
        # =====================================================================
        # Shared by every cell (template data)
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
        "pairs",            # PairTable: the (site, locus) pairs kon draws from
        "rates",            # Rates of the current parameter set (bind_dataset_params)
        "_n_timepoints",
        "_capture_every",

        # =====================================================================
        # One cell's state
        # =====================================================================
        "current_bin_id",
        "viewpoint",
        "fragments",
        "dloops",
        "occupancy",
        # SiteMap: how many entities cover each k-mer site, and the resection front
        "sites",
        # This cell's Rdh54 positions, sorted. Drawn once by place_rdh54.
        "_rdh54",

        # Donor-bin sampling law, rebuilt on every move: cumsum(viewpoint *
        # pairs.bin_pairs). _bin_cdf is the Python-list mirror that kmer_sampling
        # bisects; _bin_w is the numpy scratch buffer used to build it.
        "_bin_w",
        "_bin_cdf",

        # Event pools. The two that are drawn from are IndexedSets: a set that
        # can ALSO be indexed like a list, which is what _floyd_sample needs to
        # fetch "element number 7" without walking the whole set, and an order
        # that the draws follow. `_extending` draws nothing: a plain set.
        "_fragment_ids",   # koff1 and kdloop: every live fragment
        "_extending",      # elongation: not yet stopped by a wall
        "_dloop_nascent",  # koff2 vs kdext: every live D-loop

        "_dloop_uid_counter",
    )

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
        self.pairs: PairTable = PairTable()
        # Rates: none until bind_dataset_params (spawn_replicate checks).
        self.rates: rts.Rates | None = None

        self._n_timepoints: int = int(n_timepoints)
        self._capture_every: int = int(capture_every)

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
        # Free k-mer sites. Fully resected by default; Simu moves the front to
        # the 3' end before the run.
        # ---------------------------------------------------------------------
        self.sites: SiteMap             = SiteMap(self.n_kmer_sites, self.ksize, self.kmer_spacing)
        self._rdh54: list[int]          = []

        # ---------------------------------------------------------------------
        # Fragments / D-loops
        # ---------------------------------------------------------------------
        self._fragment_ids: IndexedSet          = IndexedSet()
        self.fragments: dict[int, jt.Fragment]  = {}

        self._dloop_nascent: IndexedSet         = IndexedSet()
        self.dloops: dict[int, jt.Dloop]        = {}

        # A plain set: elongation draws nothing, so the order it visits the
        # fragments in changes no result, and set.add/discard run in C.
        self._extending: set[int]               = set()
        self._dloop_uid_counter: int            = 0

        # ---------------------------------------------------------------------
        # Occupancy tracker
        # ---------------------------------------------------------------------
        self.occupancy: tr.Occupancy = tr.Occupancy(
            n_tp=self._n_timepoints,
            capture=self._capture_every,
            flt_size=self.size,
            flt_name=self.name,
        )


    # ----------------------------------------------------------------------
    # Shared template: built once, read by every cell
    # ----------------------------------------------------------------------
    def setup_shared_data(
            self,
            *,
            kmerus: "km.Kmerus",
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
        # A copy: the kmerus Hi-C is a read-only memory map, the floor writes.
        H = np.array(hicmap, dtype=np.float64)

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

        self.pairs = PairTable.build(kmerus, self.sequence, self.ksize, self._n_bins, self.name)

        # --- Working state derived from shared data ---
        self.current_bin_id = self.dsb_bin_id
        self.viewpoint = self.hicmap[self.dsb_bin_id, :]
        self._bin_w = np.zeros(self._n_bins, dtype=np.float64)
        self._rebuild_bin_cdf()

    def bind_donors(self, donors: list[gn.Donor], bins_names: list[str]) -> None:
        """Which donor each pair of the association table lands in (PairTable.bind_donors).
        Call after setup_shared_data and after every donor's set_positions."""
        self.pairs.bind_donors(donors, bins_names)

    def bind_dataset_params(self, **params) -> None:
        """Bind the rates of one parameter set: the keyword arguments of rates.Rates
        (k_off1, k_dloop, koff1_adj, l_commit, rdh54_per_kb, rdh54_blocks_elongation,
        k_off2, k_dext, k_clip, l_flap, l_ref, l_half, s_mm, time_grid).

        Call once per parameter set on the template, before its first
        `spawn_replicate`. Replicates share the resulting tables by reference.
        """
        self.rates = rts.Rates(ksize=self.ksize, size=self.size, **params)

    def freeze_shared_arrays(self) -> None:
        """
        Mark the large shared arrays read-only once the template is built, so
        that a replicate cannot mutate data every other replicate sees.

        Defence in depth only: the read-only flag does not survive pickling, so a
        worker that unpickles its copy (spawn, outside Linux) gets writable arrays.
        """
        for arr in (self.hicmap, self.pairs.bin_pairs):
            if arr.size > 0:
                arr.setflags(write=False)

    # ----------------------------------------------------------------------
    # One cell's copy
    # ----------------------------------------------------------------------
    def spawn_replicate(self) -> "Filament":
        """
        Create a fresh per-simulation replicate.

        Shared template data (sequence, Hi-C map, association table, rates) is
        reused by reference. Mutable runtime state is fully reinitialized.

        Requires `bind_dataset_params` to have been called for the current
        dataset.
        """
        if self.rates is None:
            raise RuntimeError(
                "Filament.spawn_replicate called before bind_dataset_params. "
                "Bind the per-dataset parameters for the current dataset first."
            )
        new = object.__new__(Filament)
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
        new.pairs = self.pairs
        new.rates = self.rates
        new._n_timepoints = self._n_timepoints
        new._capture_every = self._capture_every
        new._reset_runtime_state()
        return new

    # ----------------------------------------------------------------------
    # 1. Onset: the Rdh54 map and the resection front
    # ----------------------------------------------------------------------
    def place_rdh54(self) -> None:
        """Draw this cell's Rdh54 map, fixed for its whole life: a Poisson
        process of rdh54_per_kb over the tail, so every D-loop of the cell sees
        the same roadblocks. Call after seeding."""
        n = np.random.poisson(self.size * self.rates.rdh54_per_kb / 1000.0)
        self._rdh54 = np.sort(np.random.randint(0, self.size, n)).tolist()

    @property
    def resection_front(self) -> int:
        """The Exo1 resection front, held by the site map: nt [0, front) are still duplex."""
        return self.sites.front

    @resection_front.setter
    def resection_front(self, front: int) -> None:
        self.sites.front = front

    def advance_resection(self, new_front: int) -> None:
        """Move the resection front 5' to `new_front` (SiteMap.advance_resection)."""
        self.sites.advance_resection(new_front)

    # ----------------------------------------------------------------------
    # 2. Mobility
    # ----------------------------------------------------------------------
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
                   koff1 paid on every move (YAML frags_on_move: drop);
          dloops : the D-loops dissociate too, booked as koff2 (YAML
                   dloops_on_move: drop). With keep they stay on their donor and
                   go on (koff2, kclip, kdext) while the filament searches
                   elsewhere; with anchor the filament does not jump at all.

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

    def _rebuild_bin_cdf(self) -> None:
        """Rebuild the donor-bin sampling law: cumsum(viewpoint * pairs-per-bin).

        Do not convert the result to ndarray: kon searches it thousands of times
        between two moves, and bisect_right on a list is several times faster
        there than numpy's scalar searchsorted.
        """
        w = self._bin_w
        np.multiply(self.viewpoint, self.pairs.bin_pairs, out=w)
        np.cumsum(w, out=w)
        self._bin_cdf = w.tolist()

    # ----------------------------------------------------------------------
    # 3. Pairing (kon)
    # ----------------------------------------------------------------------
    def n_kon_trials(self) -> int:
        """kon trials this step: one per free k-mer slot (ksize + spacing)."""
        return self.sites.n_free_slots()

    def kmer_sampling(
        self,
        n_kon: int,
        t: int,
        bins_parsed: list[tuple[int, int]],
        tracker: tr.Tracker
    ) -> None:

        """kon: nucleate `n_kon` microhomologies (fragments) on free k-mer sites,
        one after the other (each sees the sites the previous ones took).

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
        if total <= 0.0 or n_kon <= 0:
            return

        # Everything below is read once for the n_kon draws: kon is the
        # commonest event, and a call per fragment cost more than the draw.
        blocked = self.sites.counts
        fill = self.sites.fill
        pairs = self.pairs
        bin_ptr = pairs.bin_ptr
        bin_n = pairs.bin_n
        pair_site = pairs.site
        pair_strand = pairs.strand
        pair_pos = pairs.pos
        pair_donor = pairs.donor
        fragments = self.fragments
        fragment_ids = self._fragment_ids
        extending = self._extending
        set_fates = self.rates.set_fragment_fates
        add_fragment = tracker.add_fragment
        counter = tracker.counter
        ksize = self.ksize
        rand = random.random
        Fragment = jt.Fragment

        for _ in range(n_kon):
            # A bin with zero weight can never be returned: its CDF entry ties
            # with its predecessor, and bisect_right skips over ties. So the
            # pair slice below is never empty and `pair` is always valid.
            for _ in range(_KON_MAX_TRIES):
                bin_idx = bisect_right(cdf, rand() * total)
                pair = bin_ptr[bin_idx] + int(rand() * bin_n[bin_idx])
                match = pair_site[pair]
                if blocked[match] == 0:
                    break
            else:
                continue

            donor_chr, donor_bin = bins_parsed[bin_idx]
            donor_start = pair_pos[pair]

            # uid == start, deliberately: it is what lets `self.fragments` serve
            # as the fragment-start index read by _obstacle_positions. Keep them
            # equal.
            fragment                    = Fragment(uid=match)
            fragment.creation_time      = t
            fragment.start              = match
            fragment.end                = match + ksize - 1
            fragment.size               = ksize
            fragment.donor_chr          = donor_chr
            fragment.donor_strand       = pair_strand[pair]
            fragment.donor_bin          = donor_bin
            fragment.donor_bin_idx      = bin_idx
            fragment.donor_start        = donor_start
            fragment.donor_end          = donor_start + ksize - 1

            donor_id = pair_donor[pair]  # precomputed by bind_donors
            if donor_id >= 0:
                fragment.donor_id       = donor_id
                fragment.is_ontarget    = True

            counter["n_kon"] += 1
            add_fragment(t, fragment.donor_id, ksize)

            # _add_fragment, inlined
            fragments[match] = fragment
            fragment_ids.add(match)
            extending.add(match)
            set_fates(fragment)
            fill(match, fragment.end)

    # ----------------------------------------------------------------------
    # 4. Growth
    # ----------------------------------------------------------------------
    def extend_to_walls(
        self,
        genome: gn.Genome,
        tracker: tr.Tracker,
        t: int,
        mismatch_gap: int,
    ) -> None:
        """Elongation: every fragment still able to grow jumps to its wall.

        Rad51 elongation is instantaneous on the model's time scale (seconds
        against minutes for koff1 and kdloop), so there is no velocity: a
        fragment created at step t reaches its wall at step t + 1, and the
        pool `_extending` only holds the fresh fragments and those blocked by a
        neighbour. A blocked fragment is skipped while its blocker is there and
        resumes, again at once, the step after it leaves. A fragment that
        reached its wall leaves the pool for good.
        """
        if not self._extending:
            return

        # Walls a 3' extension stops against. Usually the live `fragments` dict
        # itself and NOT a copy, so nothing in this loop may create or destroy a
        # fragment. See _obstacle_positions.
        obstacles = self._obstacle_positions()
        rates = self.rates
        fate_table = rates.frag_fates
        rdh54_blocks = rates.rdh54_blocks_elongation
        extend_sites = self.sites.extend
        extend_to_wall = self._extend_to_wall
        set_wall = hom.set_wall
        fragments = self.fragments
        chr_bytes = genome.chr_sequences_bytes
        counter = tracker.counter
        seq_bytes, size, rdh54 = self._seq_bytes, self.size, self._rdh54
        OBSTACLE = jt.EdgeReason.OBSTACLE

        # Fragments that reached their wall are collected here and removed
        # after the loop, so the set can be iterated in place.
        to_remove: list[int] = []

        for fragment_id in self._extending:
            fragment = fragments[fragment_id]

            if fragment.wall_end < 0:
                set_wall(fragment, seq_bytes, size,
                         chr_bytes[fragment.donor_chr][fragment.donor_strand],
                         rdh54, rdh54_blocks, mismatch_gap)
            elif fragment.edge_reason == OBSTACLE and fragment.edge_position in obstacles:
                continue  # still blocked by the same neighbour

            old_end = fragment.end
            n_added = extend_to_wall(fragment, tracker, t, obstacles)
            if fragment.edge_reason != OBSTACLE:
                to_remove.append(fragment_id)

            if n_added > 0:
                counter["n_kext"] += 1
                extend_sites(fragment.start, old_end, fragment.end)
                # Rates.set_fragment_fates, inlined: the matched length only moves here
                fragment.p_off, fragment.p_any = fate_table[
                    fragment.size - fragment.n_mismatches]

        self._extending.difference_update(to_remove)

    def _extend_to_wall(self, fragment: jt.Fragment, tracker: tr.Tracker, t: int,
                        obstacles) -> int:
        """Grow ONE fragment at once up to its wall, or up to the first entity
        in the way. Returns the nt added.

        ``edge_reason`` is the wall's reason when the wall is reached, OBSTACLE
        (with ``edge_position``) when a neighbour stops it first: that block is
        the only transient one, and the fragment is retried when it clears.
        """
        stop = fragment.wall_end
        reason = fragment.wall_reason
        blocker = -1
        # Nearest neighbour inside the reachable window, closest first.
        for q in range(fragment.end + 1, stop + 1):
            if q in obstacles:
                stop = q - 1
                reason = jt.EdgeReason.OBSTACLE
                blocker = q
                break

        fragment.edge_reason = reason
        fragment.edge_position = blocker
        n_added = stop - fragment.end
        if n_added > 0:
            fragment.size += n_added
            fragment.donor_end += n_added
            fragment.end = stop
            fragment.n_mismatches = bisect_right(fragment.mismatch_pos, stop)
            tracker.add_bp(t, fragment.donor_id, n_added)
        return n_added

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

    # ----------------------------------------------------------------------
    # 5. Fragment fate (koff1 or kdloop)
    # ----------------------------------------------------------------------
    def draw_frag_fates(self) -> tuple[list[int], list[int]]:
        """koff1 vs kdloop, each fragment against its own (p_off, p_any), by
        thinning on one pool (see the class docstring). Called after elongation
        has refreshed the probabilities. Returns (koff1_uids, kdloop_uids)."""
        koff1_uids: list[int] = []
        kdloop_uids: list[int] = []
        pool = self._fragment_ids
        p_max = self.rates.p_frag_max
        if not pool or p_max <= 0.0:
            return koff1_uids, kdloop_uids

        n_cand = int(_binomial(len(pool), p_max))
        if n_cand == 0:
            return koff1_uids, kdloop_uids

        fragments = self.fragments
        rand = random.random
        for uid in self._floyd_sample(pool, n_cand):
            fragment = fragments[uid]
            u = rand() * p_max
            if u < fragment.p_off:
                koff1_uids.append(uid)
            elif u < fragment.p_any:
                kdloop_uids.append(uid)
        return koff1_uids, kdloop_uids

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
        if k == 1:
            # The loop below for k = 1: one draw t in [0, n-1], same stream.
            return [pool[int(random.random() * n)]]
        chosen: set[int] = set()
        for j in range(n - k, n):
            t = int(random.random() * (j + 1))
            chosen.add(j if t in chosen else t)
        return [pool[i] for i in chosen]

    def fragment_disruption(
            self,
            uids: list[int],
            t: int,
            tracker: tr.Tracker
    ) -> None:
        """koff1: dissociate the bound fragments `uids` (spontaneous Rad51 off).

        `uids` come from draw_frag_fates, their own koff1 already applied there.
        The liveness guard skips a fragment already consumed this step by an
        earlier kdloop sweep -- a fragment absorbed into a D-loop cannot also
        dissociate.
        """
        fragments = self.fragments
        fragment_ids = self._fragment_ids
        extending = self._extending
        free = self.sites.free
        remove_fragment = tracker.remove_fragment
        counter = tracker.counter

        for uid in uids:
            fragment = fragments.pop(uid, None)
            if fragment is None:
                continue
            counter["n_koff1"] += 1
            remove_fragment(t, fragment.donor_id, fragment.size)
            extending.discard(uid)
            fragment_ids.discard(uid)
            free(fragment.start, fragment.end)

    # ----------------------------------------------------------------------
    # 6. D-loop formation (kdloop)
    # ----------------------------------------------------------------------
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

        `uid` comes from draw_frag_fates, which only picks a fragment of
        matched length >= l_commit; the liveness guard covers an earlier kdloop
        this step already sweeping this fragment.
        """

        fragment = self.fragments.get(uid)
        if fragment is None:
            return

        dloop_start, roadblock_type = hom.bound_5p(
            fragment, self._rdh54, self.dloops, self.sites.front)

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
        if dloop_size - n_dloop_mismatches < self.rates.l_commit:
            return
        donor_start = donor_end - dloop_size + 1

        new_dloop = jt.Dloop(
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
        new_dloop.tail_3p = hom.tail_3p(
            self._seq_bytes, self.size, fragment.end,
            genome.chr_sequences_bytes[chr_][strand], donor_end, mismatch_gap)
        new_dloop.needs_clip = new_dloop.tail_3p >= self.rates.l_flap
        self.rates.set_dloop_fates(new_dloop)

        tracker.add_dloop(t, new_dloop.donor_id, new_dloop.size)
        tracker.dloops[new_dloop.uid] = {
            "t_microhomology": int(fragment.creation_time),
            "t_creation": int(new_dloop.creation_time),
            "t_disruption": -1,
            "t_dext": -1,
            "t_clip": -1,
            "tail_3p": int(new_dloop.tail_3p),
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
            self._extending.discard(f_uid)
            self._remove_fragment(f_uid)

        self._add_dloop(new_dloop)
        tracker.counter["n_kdloop"] += 1
        self.update_open_sites_full()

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

    # ----------------------------------------------------------------------
    # 7. D-loop fate (koff2, kclip, kdext)
    # ----------------------------------------------------------------------
    def draw_dloop_fates(self) -> tuple[list[int], list[int], list[int]]:
        """koff2 vs the forward step: one uniform draw per nascent D-loop,
        against the probabilities set by Rates.set_dloop_fates:

            u < p_off          -> koff2 (reversal)
            p_off <= u < p_any -> kclip if the joint needs_clip, else kdext
            otherwise          -> stays nascent

        One draw can only fall in one interval, so a joint gets at most one fate
        per step (a clipped joint can extend from the next step on). Called on
        the start-of-step pool, before kdloop adds new joints.

        Returns (koff2_uids, kclip_uids, kdext_uids).
        """
        koff2_uids: list[int] = []
        kclip_uids: list[int] = []
        kdext_uids: list[int] = []
        dloops = self.dloops
        for uid in self._dloop_nascent:
            dloop = dloops[uid]
            u = random.random()
            if u < dloop.p_off:
                koff2_uids.append(uid)
            elif u < dloop.p_any:
                (kclip_uids if dloop.needs_clip else kdext_uids).append(uid)
        return koff2_uids, kclip_uids, kdext_uids

    def dloop_disruption(self, uid: int, t: int, tracker: tr.Tracker) -> None:
        """koff2: reverse the nascent D-loop `uid`. Short and divergent joints
        reverse fastest (see Rates.set_dloop_fates), which is where donor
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
        self.sites.free(dloop.start, dloop.end)

    def dloop_clip(self, uid: int, t: int, tracker: tr.Tracker) -> None:
        """kclip: Rad1-Rad10 clips the 3' flap of the internal joint `uid`. The
        joint stays nascent, now ready for kdext (its fate probabilities are
        reset to koff2 vs kdext). The flap is not removed from the filament:
        whatever it holds carries on until the search stops (k_stop).

        `uid` comes from draw_dloop_fates; the liveness guard keeps it
        crash-safe.
        """
        dloop = self.dloops.get(uid)
        if dloop is None or uid not in self._dloop_nascent or not dloop.needs_clip:
            return
        dloop.needs_clip = False
        self.rates.set_dloop_fates(dloop)
        tracker.counter["n_kclip"] += 1
        tracker.dloops[uid]["t_clip"] = t

    def dext(self, uid: int, t: int, tracker: tr.Tracker) -> bool:
        """kdext: the nascent D-loop `uid` is extended. The extended joint is
        disassembled (Srs2/Mph1; Piazza 2019) and leaves the filament, which
        stays where it is: its other fragments and D-loops carry on, and so does
        the search, until it is stopped at k_stop (simulation.py). A cell can
        therefore extend several times. kdext is flat: donor discrimination is
        done by koff2 clearing the weak joints first, and by kclip for internal
        joints.
        Returns True when the extension happened.

        `uid` comes from draw_dloop_fates; the liveness guard keeps it
        crash-safe.
        """
        dloop = self.dloops.get(uid)
        if dloop is None or uid not in self._dloop_nascent or dloop.needs_clip:
            return False

        tracker.counter["n_kdext"] += 1
        tracker.extensions.append((t, dloop.donor_id))
        if tracker.t_1st_dext == -1:
            tracker.donor_1st_dext = tracker.donor_name_of(dloop.donor_id)
            tracker.t_1st_dext = t
        rec = tracker.dloops[uid]
        rec["t_dext"] = t
        rec["period"] = t - int(rec["t_creation"]) + 1

        tracker.remove_dloop(t, dloop.donor_id, dloop.size)
        self._remove_dloop_by_uid(uid)
        self.sites.free(dloop.start, dloop.end)
        return True

    # ----------------------------------------------------------------------
    # What the cell records
    # ----------------------------------------------------------------------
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
            1 off-target, bound but not invaded
            2 on-target, bound but not invaded
            3 off-target, invaded (D-loop)
            4 on-target, invaded (D-loop)

        contact bins: bp of filament currently engaged with each genomic bin,
        counted twice over, once for all entities and once for D-loops alone.
        This is the simulated counterpart of a 4C profile.
        """

        occ_row = self.occupancy.mat[t]
        all_contacts = tracker.bins_contacts_all[t]
        dloop_contacts = tracker.bins_contacts_dloops[t]

        for fragment in self.fragments.values():
            occ_row[fragment.start:fragment.end + 1] = 2 if fragment.is_ontarget else 1
            all_contacts[fragment.donor_bin_idx] += fragment.size

        for dloop in self.dloops.values():
            occ_row[dloop.start:dloop.end + 1] = 4 if dloop.is_ontarget else 3
            bin_idx = dloop.donor_bin_idx
            dloop_contacts[bin_idx] += dloop.size
            all_contacts[bin_idx] += dloop.size

    # ----------------------------------------------------------------------
    # Bookkeeping: the live fragments and D-loops, the free sites
    # ----------------------------------------------------------------------
    def _add_fragment(self, fragment: jt.Fragment) -> None:
        """Register a new fragment. `_fragment_ids` mirrors the keys of
        `fragments`, because _floyd_sample needs O(1) access BY INDEX and a
        plain dict cannot do that."""
        self.fragments[fragment.uid] = fragment
        self._fragment_ids.add(fragment.uid)

    def _remove_fragment(self, uid: int) -> jt.Fragment:
        """Unregister a fragment; returns the removed object."""
        frag = self.fragments.pop(uid)
        self._fragment_ids.discard(uid)
        return frag

    def _add_dloop(self, dloop: jt.Dloop) -> None:
        """Register a D-loop, keyed by its monotonic uid. Every live D-loop is
        nascent (koff2 vs kdext) until it reverses or is extended (kdext)."""
        self.dloops[dloop.uid] = dloop
        self._dloop_nascent.add(dloop.uid)

    def _remove_dloop_by_uid(self, uid: int) -> jt.Dloop:
        dlp = self.dloops.pop(uid)
        self._dloop_nascent.discard(uid)
        return dlp

    def update_open_sites_full(self) -> None:
        """Recount the free k-mer sites from scratch (SiteMap.rebuild): at the start
        of a cell, after a D-loop sweeps its fragments, after a move sheds them."""
        self.sites.rebuild((*self.fragments.values(), *self.dloops.values()))
