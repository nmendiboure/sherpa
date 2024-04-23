import random
import math
import numpy as np


class Kmerus(object):
    def __init__(self, matrix: np.array = np.array([], dtype=float), index: dict[str, np.array] = {}):
        self.matrix: np.array = matrix
        self.index: dict[str, np.array] = index
        self.occurrences: list[int] = matrix.shape[0]
        self.sequences: list[str] = list(index.keys())
        self.seq_to_id: dict[str, int] = {seq: i for i, seq in enumerate(self.sequences)}
        self.proba: np.array = np.array([])

        if self.matrix.shape[0] > 0:
            self._compute_proba()

    @classmethod
    def default(cls):
        return cls()

    def _compute_proba(self) -> None:
        kmers_proba = self.matrix[:, -1].copy()
        k_boost = math.floor(math.log10(1/max(kmers_proba)))
        kmers_proba = 10**k_boost * kmers_proba
        self.proba = kmers_proba

    def one_kmer_locus(self, kmer: str, chr_id: int, bin_id: int) -> tuple[int, int]:
        subindex = self.index[kmer]
        all_candidates = subindex[(subindex[:, 0] == chr_id) & (subindex[:, 3] == bin_id)]
        if len(all_candidates) == 1:
            index = 0
        else:
            index = int(random.random() * len(all_candidates))

        row = all_candidates[index]
        strand = row[1]
        pos = row[2]

        return strand, pos
