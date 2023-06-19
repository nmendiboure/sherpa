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
        self.ends: List[str] = []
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
        self.ends: List[str] = []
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
        self.ends: List[str] = fragment.ends
        self.positions: List[int] = fragment.positions
        self.donor_positions: List[int] = fragment.donor_positions
        self.donor_chr: str = fragment.donor_chr
        self.donor_strand: str = fragment.donor_strand
        self.donor_bin: str = fragment.donor_bin

    def create_from_dloops(self, dloop1: 'Dloop', dloop2: 'Dloop'):
        self.inception |= {dloop1, dloop2}
        self.inception |= \
            (dloop1.inception if dloop1.inception else set()) | (dloop2.inception if dloop2.inception else set())

        self.uid: int = dloop2.uid
        self.span: List[int] = [dloop1.span[0], dloop2.span[1]]
        self.size: int = dloop1.size + dloop2.size
        self.ends: List[str] = [dloop1.ends[0], dloop2.ends[1]]
        self.positions: List[int] = dloop1.positions + dloop2.positions
        self.donor_positions: List[int] = dloop1.donor_positions + dloop2.donor_positions
        self.donor_chr: str = dloop1.donor_chr
        self.donor_strand: str = dloop1.donor_strand
        self.donor_bin: str = dloop1.donor_bin
