import sherpa.classic.classes.dloop as d
import sherpa.classic.classes.fragment as f
import sherpa.classic.classes.genome as g


class Donor:
    """
    Donor class representing a genomic region that can donate a fragment to a D-loop.
    """
    __slots__ = (
        'id',
        'name',
        'chr',
        'strand',
        'start',
        'end',
        'bins',
        'bins_str',
    )

    def __init__(self, name: str = "") -> None:
        # id is the integer key used in the hot path (Fragment/Dloop.donor_id).
        # -1 is reserved as the sentinel for the heterologous "H" pseudo-donor.
        self.id: int                = -1
        self.name: str              = name
        self.chr: int               = 0
        self.strand: int            = 0
        self.start: int             = 0
        self.end: int               = 0
        self.bins: list[int]        = []
        self.bins_str: list[str]    = []

    # ------------------------------------------------------------------
    # Computed position view — O(1), zero memory
    # ------------------------------------------------------------------

    @property
    def positions(self) -> range:
        """Contiguous genomic positions covered by this donor."""
        return range(self.start, self.end + 1)

    # ------------------------------------------------------------------

    @classmethod
    def default(cls) -> 'Donor':
        return cls()

    @classmethod
    def with_chr_and_strand(cls, name: str, chr_id: int, strand: int) -> 'Donor':
        donor = cls(name)
        donor.chr = chr_id
        donor.strand = strand
        return donor

    def _set_bins(self, start: int, end: int, bin_size: int) -> None:
        bins_start  = start // bin_size * bin_size
        bins_end    = end // bin_size * bin_size
        if bins_start == bins_end:
            self.bins = [bins_start]
            self.bins_str = [f"{self.chr}:{bins_start}"]
        else:
            self.bins = [bins_start, bins_end]
            self.bins_str = [
                f"{self.chr}:{bins_start}",
                f"{self.chr}:{bins_end}"
            ]

    def set_positions(self, bin_size: int, genome: g.Genome, k_size: int) -> None:
        """
        Compute and cache the bin boundaries for this donor.

        For strand 0 the bins are derived directly from (start, end).
        For strand 1 the coordinate is mirrored: p → chr_size - p - k_size,
        so the effective interval uses the reversed boundaries, computed in O(1)
        from the stored start/end scalars without materialising a position list.
        """
        if self.strand == 0:
            self._set_bins(self.start, self.end, bin_size)

        elif self.strand == 1:
            chr_size = genome.chr_sizes[self.chr]
            # The transform p → chr_size - p - k_size is strictly decreasing,
            # so the image of [start, end] is [chr_size-end-k_size, chr_size-start-k_size].
            # We pass them in the original order (start-mapped first) to match the
            # previous behaviour where reversed_positions[0] came from self.start.
            reversed_start = chr_size - self.start - k_size
            reversed_end   = chr_size - self.end   - k_size
            self._set_bins(reversed_start, reversed_end, bin_size)

    def is_matched(self, candidate: f.Fragment | d.Dloop) -> bool:
        """
        Return True if *candidate* originates from this donor region.

        All checks are O(1):
          - scalar comparisons for chr / strand,
          - list `in` for donor_bin (bins has at most 2 elements),
          - range membership for donor_positions[0] (Python 3 range.__contains__
            uses arithmetic, not iteration).
        """

        if self.chr != candidate.donor_chr:
            return False

        if self.strand != candidate.donor_strand:
            return False

        if candidate.donor_bin not in self.bins:
            return False

        if candidate.donor_start < self.start or candidate.donor_start > self.end:
            return False

        return True