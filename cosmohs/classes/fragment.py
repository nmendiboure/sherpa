from typing import List, Set, Optional


class Fragment:
    def __init__(self, uid: Optional[int] = None, sequence: str = "", creation_time: Optional[int] = None) -> None:
        self.__uid: int = uid if uid is not None else 0
        self.__creation_time: int = creation_time if creation_time is not None else 0
        self.__size: int = 0
        self.__start: int = 0
        self.__end: int = 0
        self.__positions: List[int] = []
        self.__mismatches: Set[int] = set()

        self.__sequence: str = sequence
        self.__edge5prime: str = ""
        self.__edge3prime: str = ""

        self.__donor_chr: int = 0
        self.__donor_strand: int = 0
        self.__donor_start: int = 0
        self.__donor_end: int = 0
        self.__donor_bin: int = 0
        self.__donor_positions: List[int] = []

    """
    #############################
    ##### Inline getters ########
    #############################
    """

    @property
    def uid(self) -> int:
        return self.__uid

    @property
    def creation_time(self) -> int:
        return self.__creation_time

    @property
    def donor_bin(self) -> int:
        return self.__donor_bin

    @property
    def donor_chr(self) -> int:
        return self.__donor_chr

    @property
    def donor_end(self) -> int:
        return self.__donor_end

    @property
    def donor_positions(self) -> List[int]:
        return self.__donor_positions

    @property
    def donor_start(self) -> int:
        return self.__donor_start

    @property
    def donor_strand(self) -> int:
        return self.__donor_strand

    @property
    def edge_5_prime(self) -> str:
        return self.__edge5prime

    @property
    def edge_3_prime(self) -> str:
        return self.__edge3prime

    @property
    def end(self) -> int:
        return self.__end

    @property
    def mismatches(self) -> Set[int]:
        return self.__mismatches

    @property
    def positions(self) -> List[int]:
        return self.__positions

    @property
    def sequence(self) -> str:
        return self.__sequence

    @property
    def size(self) -> int:
        return self.__size

    @property
    def start(self) -> int:
        return self.__start

    """
    #############################
    ##### Inline setters ########
    #############################
    """

    @uid.setter
    def uid(self, uid: int) -> None:
        self.__uid = uid

    @creation_time.setter
    def creation_time(self, time: int) -> None:
        self.__creation_time = time

    @donor_bin.setter
    def donor_bin(self, bin: int) -> None:
        self.__donor_bin = bin

    @donor_chr.setter
    def donor_chr(self, chr: int) -> None:
        self.__donor_chr = chr

    @donor_end.setter
    def donor_end(self, end: int) -> None:
        self.__donor_end = end

    @donor_positions.setter
    def donor_positions(self, positions: List[int]) -> None:
        self.__donor_positions = positions

    @donor_start.setter
    def donor_start(self, start: int) -> None:
        self.__donor_start = start

    @donor_strand.setter
    def donor_strand(self, strand: int) -> None:
        self.__donor_strand = strand

    @edge_5_prime.setter
    def edge_5_prime(self, edge: str) -> None:
        self.__edge5prime = edge

    @edge_3_prime.setter
    def edge_3_prime(self, edge: str) -> None:
        self.__edge3prime = edge

    @end.setter
    def end(self, end: int) -> None:
        self.__end = end

    @mismatches.setter
    def mismatches(self, mismatches: Set[int]) -> None:
        self.__mismatches = mismatches

    @positions.setter
    def positions(self, positions: List[int]) -> None:
        self.__positions = positions

    @sequence.setter
    def sequence(self, sequence: str) -> None:
        self.__sequence = sequence

    @size.setter
    def size(self, size: int) -> None:
        self.__size = size

    @start.setter
    def start(self, start: int) -> None:
        self.__start = start

    # Methods with type hints
    def add_mismatches(self, mismatch: int) -> None:
        self.__mismatches.add(mismatch)
