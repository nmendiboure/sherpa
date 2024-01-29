from classes.fragment import Fragment
from typing import List


class Dloop(Fragment):
    def __init__(self, time: int = 0):
        super().__init__()

        self._creation_time: int = time
        self._inception: List[Dloop] = []

    @classmethod
    def from_fragment(cls, fragment: Fragment, time: int) -> 'Dloop':
        new_dloop = cls()
        for attr, value in fragment.__dict__.items():
            setattr(new_dloop, attr, value)

        new_dloop._creation_time = time
        return new_dloop

    @classmethod
    def from_dloops(cls, dloopA: 'Dloop', dloopB: 'Dloop', time: int) -> 'Dloop':
        new_dloop = cls()
        new_dloop.set_attributes_from_dloops(dloopA, dloopB)
        new_dloop._creation_time = time
        return new_dloop

    def set_attributes_from_dloops(self, dloopA: 'Dloop', dloopB: 'Dloop') -> None:
        self.uid = dloopB.uid
        self.sequence = dloopA.sequence + dloopB.sequence
        self.start = dloopA.start
        self.end = dloopB.end
        self.positions = dloopA.positions + dloopB.positions
        self.mismatches = dloopA.mismatches.union(dloopB.mismatches)
        self.donor_chr = dloopA.donor_chr
        self.donor_strand = dloopA.donor_strand
        self.donor_bin = dloopA.donor_bin
        self.donor_start = dloopA.donor_start
        self.donor_end = dloopB.donor_end
        self.donor_positions = dloopA.donor_positions + dloopB.donor_positions
        self.size = dloopA.size + dloopB.size
        self.edge_5_prime = dloopA.edge_5_prime
        self.edge_3_prime = dloopB.edge_3_prime

    @property
    def creation_time(self) -> int:
        return self._creation_time

    @property
    def inception(self) -> List['Dloop']:
        return self._inception

    def is_adjacent(self, other: 'Dloop') -> int:
        """
        Check if two dloops are adjacent to each other on the filament and on the donor.
        """
        if self.donor_chr == other.donor_chr and self.donor_strand == other.donor_strand:
            if self.end == other.start - 1 and self.donor_positions[-1] == other.donor_positions[0] - 1:
                return 1
            elif self.start == other.end + 1 and self.donor_positions[0] == other.donor_positions[-1] + 1:
                return 2

        return 0
