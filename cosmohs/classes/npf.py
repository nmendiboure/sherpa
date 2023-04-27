import numpy as np
import random
from typing import Dict

from cosmohs.cython.utils import cy_varange
from classes.filament import Filament
from classes.fragment import Fragment
from classes.dloop import Dloop


class OccupancyNPF(object):
    """
    Attributes
    ____________

    nfp_state :
        RANGE : 0 -> len(nfp)
        0 : free
        1: heterologous
        2: homologous (donor)
        3: invaded heterologous (not on a donor)
        4: invaded homologous (on a donor)

    nfp_chrs:
        RANGE : 0 -> len(nfp)
        0 : not bound
        else: 1:16

    nfp_bins:
        RANGE : 0 -> len(nfp)
        -1 : not bound
        0:nb_bins -> idx_to_bins

    npf_mismatches :
        RANGE : 0 -> len(nfp)
        0 : not bound
        1 : match
        -1 : mismatch

    npf_microhomologies :
        RANGE : 0 -> len(nfp)
        -1: free
        else : microhomolgy.uid


    """
    def __init__(self):
        pass

