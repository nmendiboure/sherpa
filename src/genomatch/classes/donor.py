import genomatch.classes.dloop as d
import genomatch.classes.fragment as f
import genomatch.classes.genome as g


class Donor:
    """
    Donor class representing a genomic region that can donate a fragment to a D-loop.
    """
    __slots__ = (
        'name',
        'chr',
        'strand',
        'start',
        'end',
        'positions',
        'bins',
        'bins_str'
    )

    def __init__(self, name: str = "") -> None:
        self.name: str              = name
        self.chr: int               = 0
        self.strand: int            = 0
        self.start: int             = 0
        self.end: int               = 0
        self.positions: list[int]   = []
        self.bins     : list[int]   = []
        self.bins_str : list[str]   = []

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
        self.positions: list[int] = [p for p in range(self.start, self.end + 1)]

        if self.strand == 0:
            self._set_bins(self.start, self.end, bin_size)

        elif self.strand == 1:
            reversed_positions  = [genome.chr_sizes[self.chr] - p - k_size for p in self.positions]
            reversed_start      = reversed_positions[0]
            reversed_end        = reversed_positions[-1]
            self._set_bins(reversed_start, reversed_end, bin_size)

    def is_matched(self, candidate: f.Fragment | d.Dloop) -> bool:
        if not isinstance(candidate, (f.Fragment, d.Dloop)):
            return False
        if self.chr != candidate.donor_chr:
            return False
        if self.strand != candidate.donor_strand:
            return False
        if candidate.donor_bin not in self.bins:
            return False
        if candidate.donor_positions[0] not in self.positions:
            return False
        return True
