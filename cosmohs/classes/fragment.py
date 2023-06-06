from typing import List


class Fragment(object):
    def __init__(self, sequence, uid):

        self.sequence = sequence
        self.uid = uid
        self.size = len(self.sequence)
        self.positions: List[int] = []
        self.span: List[int] = []
        self.mismatches_positions: List[int] = []
        self.donor_positions: List[int] = []
        self.creation_time = 0
        self.donor_chr = 'null'
        self.donor_strand = 'null'
        self.donor_bin = 'null'
        self.donor_type = 'null'
        self.ends_type = 'null'
        self.extendable = 'no'


class Dloop(object):
    def __init__(self, fragment: Fragment, time: int):

        self.creation_time: int = time
        self.uid: int = fragment.span[1]
        self.span: List[int] = fragment.span
        self.size: int = fragment.size
        self.comp: str = fragment.ends_type
        self.positions: List[int] = fragment.positions
        self.donor_positions: List[int] = fragment.donor_positions
        self.donor_chr: str = fragment.donor_chr
        self.donor_strand: str = fragment.donor_strand
        self.donor_bin: str = fragment.donor_bin

