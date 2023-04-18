import numpy as np


class Donor(object):
    def __init__(
            self,
            name: str,
            positions: list,
            bins: list
    ):

        self.name = name
        self.positions = positions
        self.bins = bins
        self.sequence: str = ''
        self.description: str = ''

