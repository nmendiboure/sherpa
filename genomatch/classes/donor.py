from typing import List

import genomatch.classes.genome as g
import genomatch.classes.fragment as f
import genomatch.classes.dloop as d


class Donor:
    def __init__(self, name: str = "") -> None:
        self.name = name
        self.chr = 0
        self.strand = 0
        self.start = 0
        self.end = 0

        self.positions: List[int] = []
        self.bins: List[int] = []

    @classmethod
    def default(cls) -> 'Donor':
        return cls()

    @classmethod
    def with_chr_and_strand(cls, name: str, chr_id: int, strand: int) -> 'Donor':
        donor = cls(name)
        donor.chr = chr_id
        donor.strand = strand
        return donor

    def set_positions(self, bin_size: int, genome: g.Genome, k_size: int) -> None:
        self.positions: List[int] = [p for p in range(self.start, self.end + 1)]

        if self.strand == 1:
            self.bins: List[int] = [self.start // bin_size * bin_size, self.end // bin_size * bin_size]

        elif self.strand == -1:
            reversed_positions = [genome.chr_sizes[self.chr] - p - k_size for p in self.positions]
            reversed_start = reversed_positions[0]
            reversed_end = reversed_positions[-1]
            self.bins = [reversed_start // bin_size * bin_size, reversed_end // bin_size * bin_size]

    def is_matched(self, obj: f.Fragment) -> bool:
        if isinstance(obj, (f.Fragment, d.Dloop)):
            return (
                self.chr == obj.donor_chr and
                self.strand == obj.donor_strand and
                obj.donor_bin in self.bins and
                obj.donor_positions[0] in self.positions
            )
        return False
