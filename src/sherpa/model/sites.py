"""Which k-mer sites of the filament are free: where kon can nucleate a fragment.

A k-mer site s spans the nt [s, s + ksize - 1]. It is free when no fragment, no D-loop and no
unresected duplex covers it (with a margin, see SiteMap.interval). kon draws a site and rejects
it if it is not free (Filament.kmer_sampling), and the number of kon trials per step is the
number of free slots (n_kon_trials).
"""

from __future__ import annotations

from typing import Iterable


class SiteMap:
    """How many entities cover each k-mer site of one cell's filament.

    Counters rather than booleans, because the blocked ranges of neighbouring entities can
    overlap: freeing one must not reopen the sites the other still covers. A site is free iff
    its count is 0, and `n_open` is the running number of free sites, updated by the same
    loops that write the counts (a site leaves the free pool on 0 -> 1, rejoins it on 1 -> 0).

    The Exo1 resection front counts as one more entity over the sites not resected yet.
    Convention: nt 0 is the 5' end, nt size - 1 the 3' end at the DSB. Resection starts at the
    3' end (front = size) and the front DECREASES toward 0; nt [0, front) are still duplex.

    `counts` is a list, not an ndarray: accesses are scalar reads and increments of ~20
    elements, sizes where numpy's dispatch costs more than the work.
    """

    __slots__ = ("counts", "n_open", "n_sites", "front", "_pad5", "_pad3", "_slot")

    def __init__(self, n_sites: int, ksize: int, kmer_spacing: int) -> None:
        self.n_sites: int = int(n_sites)
        self.counts: list[int] = [0] * self.n_sites
        self.n_open: int = self.n_sites
        self.front: int = 0                      # fully exposed until Simu sets it
        self._pad5: int = (ksize - 1) + kmer_spacing
        self._pad3: int = kmer_spacing
        self._slot: int = ksize + kmer_spacing

    # ------------------------------------------------------------------
    # The blocked range of one entity
    # ------------------------------------------------------------------
    def interval(self, start: int, end: int) -> tuple[int, int]:
        """Half-open range of sites [left, right) made unavailable by an entity covering the
        nt [start, end]: its body, plus a margin of ksize - 1 + kmer_spacing on the 5' side
        and kmer_spacing on the 3'.

        The 5' margin is what keeps live fragments and D-loops DISJOINT (invariant 1 of
        Filament). A site starting up to ksize - 1 nt BEFORE the entity would still overlap
        it, so blocking that margin means no fragment can nucleate on top of a live one.
        """
        left = start - self._pad5
        if left < 0:
            left = 0
        right = end + self._pad3 + 1
        if right > self.n_sites:
            right = self.n_sites
        return left, right

    # ------------------------------------------------------------------
    # Incremental updates (the runtime path)
    # ------------------------------------------------------------------
    def fill(self, start: int, end: int) -> None:
        """A new fragment or D-loop covers the nt [start, end]."""
        # interval and _block, inlined: this runs on every kon
        left = start - self._pad5
        if left < 0:
            left = 0
        right = end + self._pad3 + 1
        if right > self.n_sites:
            right = self.n_sites
        counts = self.counts
        n_closed = 0
        for i in range(left, right):
            c = counts[i]
            counts[i] = c + 1
            if c == 0:
                n_closed += 1
        self.n_open -= n_closed

    def free(self, start: int, end: int) -> None:
        """The fragment or D-loop covering the nt [start, end] is gone."""
        # interval and _release, inlined: this runs on every koff1
        left = start - self._pad5
        if left < 0:
            left = 0
        right = end + self._pad3 + 1
        if right > self.n_sites:
            right = self.n_sites
        counts = self.counts
        n_opened = 0
        for i in range(left, right):
            c = counts[i] - 1
            counts[i] = c
            if c == 0:
                n_opened += 1
        self.n_open += n_opened

    def extend(self, start: int, old_end: int, new_end: int) -> None:
        """A fragment starting at `start` grew 3' from old_end to new_end: only the newly
        covered suffix is blocked."""
        if new_end <= old_end:
            return
        # The right ends of interval(start, old_end) and interval(start, new_end)
        n = self.n_sites
        pad3 = self._pad3
        old_right = old_end + pad3 + 1
        if old_right > n:
            old_right = n
        new_right = new_end + pad3 + 1
        if new_right > n:
            new_right = n
        if new_right > old_right:
            self._block(old_right, new_right)

    def advance_resection(self, new_front: int) -> None:
        """Move the resection front 5' to `new_front` and open the sites it uncovers. The front
        only ever moves toward 0: Exo1 does not re-anneal. Called once per step while resection
        runs, so kept to a few compares (the lock arithmetic of _resection_lock, inlined)."""
        old = self.front
        if new_front >= old:
            return
        if new_front < 0:
            new_front = 0
        self.front = new_front
        hi = old if old < self.n_sites else self.n_sites
        if new_front < hi:
            self._release(new_front, hi)

    def n_free_slots(self) -> int:
        """kon trials this step: one per free k-mer slot (ksize + spacing)."""
        return self.n_open // self._slot

    # ------------------------------------------------------------------
    # From scratch
    # ------------------------------------------------------------------
    def rebuild(self, entities: Iterable) -> None:
        """Recount every site from the resection front and the live `entities` (anything
        with .start and .end). Exact but O(n_sites): for a reset, the runtime uses the
        incremental updates above."""
        self.counts = [0] * self.n_sites
        self.n_open = self.n_sites
        lock = self._resection_lock()
        if lock > 0:
            self._block(0, lock)
        for entity in entities:
            left, right = self.interval(entity.start, entity.end)
            self._block(left, right)

    # ------------------------------------------------------------------
    # Counters
    # ------------------------------------------------------------------
    def _resection_lock(self) -> int:
        """Number of sites the resection front still holds closed: site i spans the nt
        [i, i + ksize - 1], so it is on exposed ssDNA iff i >= front. Sites [0, lock) are
        closed."""
        return min(max(self.front, 0), self.n_sites)

    def _block(self, left: int, right: int) -> None:
        """Sites [left, right) covered by one more entity."""
        counts = self.counts
        n_closed = 0
        for i in range(left, right):
            c = counts[i]
            counts[i] = c + 1
            if c == 0:
                n_closed += 1
        self.n_open -= n_closed

    def _release(self, left: int, right: int) -> None:
        """Sites [left, right) covered by one entity less."""
        counts = self.counts
        n_opened = 0
        for i in range(left, right):
            c = counts[i] - 1
            counts[i] = c
            if c == 0:
                n_opened += 1
        self.n_open += n_opened
