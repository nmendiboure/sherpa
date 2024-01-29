from typing import List, Set, Optional


class Fragment:
    def __init__(self, uid: Optional[int] = None, sequence: str = "", creation_time: Optional[int] = None):
        self._uid: int = uid if uid is not None else 0
        self._creation_time: int = creation_time if creation_time is not None else 0
        self._size: int = 0
        self._start: int = 0
        self._end: int = 0
        self._positions: List[int] = []
        self._mismatches: Set[int] = set()

        self._sequence: str = sequence
        self._edge5prime: str = ""
        self._edge3prime: str = ""

        self._donor_chr: int = 0
        self._donor_strand: int = 0
        self._donor_start: int = 0
        self._donor_end: int = 0
        self._donor_bin: int = 0
        self._donor_positions: List[int] = []

    @classmethod
    def default(cls) -> 'Fragment':
        return cls()

    """
    #############################
    #### Properties getters #####
    #############################
    """

    @property
    def uid(self) -> int:
        return self._uid

    @property
    def creation_time(self) -> int:
        return self._creation_time

    @property
    def donor_bin(self) -> int:
        return self._donor_bin

    @property
    def donor_chr(self) -> int:
        return self._donor_chr

    @property
    def donor_end(self) -> int:
        return self._donor_end

    @property
    def donor_positions(self) -> List[int]:
        return self._donor_positions

    @property
    def donor_start(self) -> int:
        return self._donor_start

    @property
    def donor_strand(self) -> int:
        return self._donor_strand

    @property
    def edge_5_prime(self) -> str:
        return self._edge5prime

    @property
    def edge_3_prime(self) -> str:
        return self._edge3prime

    @property
    def end(self) -> int:
        return self._end

    @property
    def mismatches(self) -> Set[int]:
        return self._mismatches

    @property
    def positions(self) -> List[int]:
        return self._positions

    @property
    def sequence(self) -> str:
        return self._sequence

    @property
    def size(self) -> int:
        return self._size

    @property
    def start(self) -> int:
        return self._start

    """
    #############################
    #### Properties setters #####
    #############################
    """

    @uid.setter
    def uid(self, uid: int) -> None:
        self._uid = uid

    @creation_time.setter
    def creation_time(self, time: int) -> None:
        self._creation_time = time

    @donor_bin.setter
    def donor_bin(self, bin: int) -> None:
        self._donor_bin = bin

    @donor_chr.setter
    def donor_chr(self, chr: int) -> None:
        self._donor_chr = chr

    @donor_end.setter
    def donor_end(self, end: int) -> None:
        self._donor_end = end

    @donor_positions.setter
    def donor_positions(self, positions: List[int]) -> None:
        self._donor_positions = positions

    @donor_start.setter
    def donor_start(self, start: int) -> None:
        self._donor_start = start

    @donor_strand.setter
    def donor_strand(self, strand: int) -> None:
        self._donor_strand = strand

    @edge_5_prime.setter
    def edge_5_prime(self, edge: str) -> None:
        self._edge5prime = edge

    @edge_3_prime.setter
    def edge_3_prime(self, edge: str) -> None:
        self._edge3prime = edge

    @end.setter
    def end(self, end: int) -> None:
        self._end = end

    @mismatches.setter
    def mismatches(self, mismatches: Set[int]) -> None:
        self._mismatches = mismatches

    @positions.setter
    def positions(self, positions: List[int]) -> None:
        self._positions = positions

    @sequence.setter
    def sequence(self, sequence: str) -> None:
        self._sequence = sequence

    @size.setter
    def size(self, size: int) -> None:
        self._size = size

    @start.setter
    def start(self, start: int) -> None:
        self._start = start

    # Methods with type hints
    def add_mismatches(self, mismatch: int) -> None:
        self._mismatches.add(mismatch)
