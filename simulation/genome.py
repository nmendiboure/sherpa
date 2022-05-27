import numpy as np
from typing import Optional, Union


class Fragment(object):

    def __init__(self,
                 sequence: str,
                 uid: Optional[Union[int, str]],
                 length: int,
                 name: str,
                 microhomologies: Optional[np.ndarray] = np.array([]),
                 mh_occurrences: Optional[np.ndarray] = np.array([]),
                 mh_probs: Optional[np.ndarray] = np.array([]),
                 self_micros: Optional[np.ndarray] = np.array([])):

        self.sequence = sequence
        self.uid = uid
        self.length = length
        self.name = name
        self.microhomologies = microhomologies
        self.mh_length = 8
        self.mh_occurrences = mh_occurrences
        self.mh_probs = mh_probs
        self.self_micros = self_micros
        self.occupancies: np.ndarray = np.array([np.arange(self.length-7),
                                                 np.zeros(self.length-7)], dtype=int)
