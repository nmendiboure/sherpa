from typing import List


class Donor(object):
    def __init__(
            self,
            name: str,
            chromosome: str,
            strand: str,
            positions: list,
            bins: list
    ):

        self.name: str = name
        self.chr: str = chromosome
        self.strand: str = strand
        self.positions: List[int] = positions
        self.bins: List[int] = bins
        self.sequence: str = ''
        self.description: str = ''
