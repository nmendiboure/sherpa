from typing import List

import classes.genome as g
import classes.fragment as f
import classes.dloop as d


class Donor:
    def __init__(self, name: str = "") -> None:
        self._name = name
        self._chr = 0
        self._strand = 0
        self._start = 0
        self._end = 0
        self._positions: List[int] = []
        self._bins: List[int] = []

    @classmethod
    def with_chr_and_strand(cls, name: str, chr_id: int, strand: int) -> 'Donor':
        donor = cls(name)
        donor.chr = chr_id
        donor.strand = strand
        return donor

    @classmethod
    def default(cls) -> 'Donor':
        return cls()

    @property
    def name(self) -> str:
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        self._name = value

    @property
    def chr(self) -> int:
        return self._chr

    @chr.setter
    def chr(self, value: int) -> None:
        self._chr = value

    @property
    def strand(self) -> int:
        return self._strand

    @strand.setter
    def strand(self, value: int) -> None:
        self._strand = value

    @property
    def bins(self) -> List[int]:
        return self._bins

    @property
    def start(self) -> int:
        return self._start

    @start.setter
    def start(self, value: int) -> None:
        self._start = value

    @property
    def end(self) -> int:
        return self._end

    @end.setter
    def end(self, value: int) -> None:
        self._end = value

    @property
    def positions(self) -> List[int]:
        return self._positions

    def set_positions(self, bin_size: int, genome: g.Genome, k_size: int) -> None:
        self._positions: List[int] = [p for p in range(self._start, self._end + 1)]

        if self._strand == 1:
            self._bins: List[int] = [self._start // bin_size * bin_size, self._end // bin_size * bin_size]

        elif self._strand == -1:
            reversed_positions = [genome.chr_sizes[self._chr] - p - k_size for p in self._positions]
            reversed_start = reversed_positions[0]
            reversed_end = reversed_positions[-1]
            self._bins = [reversed_start // bin_size * bin_size, reversed_end // bin_size * bin_size]

    def is_matched(self, obj: f.Fragment) -> bool:
        if isinstance(obj, (f.Fragment, d.Dloop)):
            return (
                self._chr == obj.donor_chr and
                self._strand == obj.donor_strand and
                obj.donor_positions[0] in self._positions
            )
        return False
