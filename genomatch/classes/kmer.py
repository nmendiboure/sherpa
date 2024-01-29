import random
import numpy as np
from typing import Optional, Tuple

from classes.genome import Genome


class Kmer(object):
    def __init__(self, sequence: str, uid: int, matrix: Optional[np.array] = None):

        self._uid: str | int = uid
        self._sequence: str = str.lower(sequence)
        self._size: int = len(sequence)
        self._genome_count: int = matrix.shape[0] if matrix is not None else 0
        self._matrix: np.array = matrix

    """
    #############################
    #### Properties getters #####    
    #############################
    """

    @property
    def uid(self) -> str | int:
        return self._uid

    @property
    def sequence(self) -> str:
        return self._sequence

    @property
    def size(self) -> int:
        return self._size

    @property
    def genome_count(self) -> int:
        return self._genome_count

    @property
    def matrix(self) -> np.array:
        return self._matrix

    """
    #############################
    ##### Inline setters ########
    #############################
    """

    @uid.setter
    def uid(self, uid: str | int) -> None:
        self._uid = uid

    @sequence.setter
    def sequence(self, sequence: str) -> None:
        self._sequence = sequence

    @size.setter
    def size(self, size: int) -> None:
        self._size = size

    @genome_count.setter
    def genome_count(self, genome_count: int) -> None:
        self._genome_count = genome_count

    @matrix.setter
    def matrix(self, matrix: np.array) -> None:
        self._matrix = matrix

    """
    #############################
    ######### Methods ############
    #############################
    """

    def compute_locus(self, genome: Genome, chr_id: int, bin_id: int) -> Tuple[int, int]:

        all_candidates = self._matrix[(self._matrix[:, 0] == chr_id) & (self._matrix[:, 3] == bin_id)]
        if len(all_candidates) == 1:
            index = 0
        else:
            index = int(random.random() * len(all_candidates))

        row = all_candidates[index]
        strand = row[1]
        pos = row[2]
        if strand == -1:
            pos = genome.chr_sizes[chr_id] - pos + self.size

        return strand, pos
