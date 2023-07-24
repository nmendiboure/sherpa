from typing import List, Set


class Fragment(object):
    def __init__(self, sequence, uid):

        self.sequence = sequence
        self.uid = uid
        self.size = len(self.sequence)
        self.positions: List[int] = []
        self.span: List[int] = []
        self.mismatches_positions: List[int] = []
        self.donor_positions: List[int] = []
        self.edges: List[str] = []
        self.creation_time = 0
        self.donor_chr = 'null'
        self.donor_strand = 'null'
        self.donor_bin = 'null'
        self.donor_type = 'null'


class Dloop(object):
    def __init__(self, time: int):

        self.creation_time: int = time
        self.uid: int = 0
        self.span: List[int] = []
        self.size: int = 0
        self.edges: List[str] = []
        self.positions: List[int] = []
        self.donor_positions: List[int] = []
        self.donor_chr: str = ""
        self.donor_strand: str = ""
        self.donor_bin: str = ""

        self.inception: Set[Dloop] = set()

    def create_from_fragment(self, fragment: Fragment):
        self.uid: int = fragment.span[1]
        self.span: List[int] = fragment.span
        self.size: int = fragment.size
        self.edges: List[str] = fragment.edges
        self.positions: List[int] = fragment.positions
        self.donor_positions: List[int] = fragment.donor_positions
        self.donor_chr: str = fragment.donor_chr
        self.donor_strand: str = fragment.donor_strand
        self.donor_bin: str = fragment.donor_bin

    def create_from_dloops(self, dloop1: 'Dloop', dloop2: 'Dloop'):
        if any([dloop1.inception, dloop2.inception]):
            self.inception = dloop1.inception.union(dloop2.inception)
        else:
            self.inception = {dloop1, dloop2}

        self.uid: int = dloop2.uid
        self.span: List[int] = [dloop1.span[0], dloop2.span[1]]
        self.size: int = self.span[1] - self.span[0] + 1
        self.edges: List[str] = [dloop1.edges[0], dloop2.edges[1]]
        self.positions: List[int] = dloop1.positions + dloop2.positions
        self.donor_positions: List[int] = dloop1.donor_positions + dloop2.donor_positions
        self.donor_chr: str = dloop1.donor_chr
        self.donor_strand: str = dloop1.donor_strand
        self.donor_bin: str = dloop1.donor_bin

    def is_adjacent(self, other: 'Dloop') -> int:
        """
        Check if two dloops are adjacent to each other on the filament and on the donor.
        """
        if self.donor_chr == other.donor_chr and self.donor_strand == other.donor_strand:
            if self.span[1] == other.span[0] - 1 and self.donor_positions[-1] == other.donor_positions[0] - 1:
                return 1
            elif self.span[0] == other.span[1] + 1 and self.donor_positions[0] == other.donor_positions[-1] + 1:
                return 2

        return 0
