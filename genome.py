import numpy as np
from typing import Optional


class Fragment(object):

    def __init__(self,
                 sequence: str,
                 length: int,
                 name: str,
                 microhomologies: Optional[np.ndarray] = np.array([]),
                 mh_genome_occurrences: Optional[np.ndarray] = np.array([]),
                 mh_probs: Optional[np.ndarray] = np.array([]),
                 self_micros: Optional[np.ndarray] = np.array([])):
        self.sequence = sequence
        self.length = length
        self.name = name
        self.microhomologies = microhomologies
        self.mh_length = 8
        self.mh_genome_occurrences = mh_genome_occurrences
        self.mh_probs = mh_probs
        self.self_micros = self_micros
