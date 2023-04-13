import numpy as np


class Donor(object):
    def __init__(self,
                 name: str,
                 positions: list | np.ndarray,
                 bins: list | np.ndarray):

        self.name = name
        self.positions = positions
        self.bins = bins
        self.sequence: str = ''
        self.description: str = ''

