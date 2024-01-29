from typing import List

import classes.genome as g
import classes.fragment as f
import classes.dloop as d


class Donor:
    def __init__(self, name: str = "") -> None:
        self.__name = name
        self.__chr = 0
        self.__strand = 0
        self.__start = 0
        self.__end = 0
        self.__positions: List[int] = []
        self.__bins: List[str] = ["", ""]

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
        return self.__name

    @name.setter
    def name(self, value: str) -> None:
        self.__name = value

    @property
    def chr(self) -> int:
        return self.__chr

    @chr.setter
    def chr(self, value: int) -> None:
        self.__chr = value

    @property
    def strand(self) -> int:
        return self.__strand

    @strand.setter
    def strand(self, value: int) -> None:
        self.__strand = value

    @property
    def bins(self) -> List[str]:
        return self.__bins

    @property
    def start(self) -> int:
        return self.__start

    @start.setter
    def start(self, value: int) -> None:
        self.__start = value

    @property
    def end(self) -> int:
        return self.__end

    @end.setter
    def end(self, value: int) -> None:
        self.__end = value

    @property
    def positions(self) -> List[int]:
        return self.__positions

    def set_positions(self, bin_size: int, genome: g.Genome, k_size: int) -> None:
        positions: List[int] = [p for p in range(self.__start, self.__end)]
        if self.__strand == 1:
            self.__positions = positions
        elif self.__strand == -1:
            self.__positions = [genome.chr_sizes[self.__chr] - p - k_size for p in positions]

        self.__start = self.__positions[0]
        self.__end = self.__positions[-1]
        self.__bins[0] = f"{self.__chr}:{self.__start // bin_size * bin_size}"
        self.__bins[1] = f"{self.__chr}:{self.__end // bin_size * bin_size}"

    def is_matched(self, obj: f.Fragment) -> bool:
        if isinstance(obj, (f.Fragment, d.Dloop)):
            return (
                self.__chr == obj.donor_chr and
                self.__strand == obj.donor_strand and
                obj.donor_positions[0] in self.__positions
            )
        return False
