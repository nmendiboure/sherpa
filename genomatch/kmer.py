import random
import numpy as np
from typing import Optional, Tuple


class Kmer(object):
    def __init__(self, sequence: str, uid: int, matrix: Optional[np.array] = None):

        self.uid: str | int = uid
        self.sequence: str = str.lower(sequence)
        self.size: int = len(sequence)
        self.genome_count: int = matrix.shape[0] if matrix is not None else 0
        self.matrix: np.array = matrix

    def compute_locus(self, chr_id: int, bin_id: int) -> Tuple[int, int]:

        all_candidates = self.matrix[(self.matrix[:, 0] == chr_id) & (self.matrix[:, 3] == bin_id)]
        if len(all_candidates) == 1:
            index = 0
        else:
            index = int(random.random() * len(all_candidates))

        row = all_candidates[index]
        strand = row[1]
        pos = row[2]

        return strand, pos
