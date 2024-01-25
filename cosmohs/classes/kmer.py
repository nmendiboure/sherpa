import random
import numpy as np
from typing import Optional, Tuple

from classes.genome import Genome


class Kmer(object):
    def __init__(self, sequence: str, uid: int, matrix: Optional[np.array] = None):

        self.__uid: str | int = uid
        self.__sequence: str = str.lower(sequence)
        self.__size: int = len(sequence)
        self.__genome_count: int = matrix.shape[0] if matrix is not None else 0
        self.__matrix: np.array = matrix

    """
    #############################
    #### Properties getters #####    
    #############################
    """

    @property
    def uid(self) -> str | int:
        return self.__uid

    @property
    def sequence(self) -> str:
        return self.__sequence

    @property
    def size(self) -> int:
        return self.__size

    @property
    def genome_count(self) -> int:
        return self.__genome_count

    @property
    def matrix(self) -> np.array:
        return self.__matrix

    """
    #############################
    ##### Inline setters ########
    #############################
    """

    @uid.setter
    def uid(self, uid: str | int) -> None:
        self.__uid = uid

    @sequence.setter
    def sequence(self, sequence: str) -> None:
        self.__sequence = sequence

    @size.setter
    def size(self, size: int) -> None:
        self.__size = size

    @genome_count.setter
    def genome_count(self, genome_count: int) -> None:
        self.__genome_count = genome_count

    @matrix.setter
    def matrix(self, matrix: np.array) -> None:
        self.__matrix = matrix

    """
    #############################
    ######### Methods ############
    #############################
    """

    def compute_locus(self, genome: Genome, chr_id: int, bin_id: int) -> Tuple[int, int]:

        all_candidates = self.__matrix[(self.__matrix[:, 0] == chr_id) & (self.__matrix[:, 3] == bin_id)]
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
