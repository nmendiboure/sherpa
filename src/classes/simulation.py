from dataclasses import dataclass


@dataclass
class Simu(object):
    """
    This allows to initialize a simulation specific protocol.
    That protocol will contain all the parameters that a simulation needs to run properly.
    """
    #   kon : float, probability of association for a micro-homology
    #   koff1 : float, probability of dissociation for a bound fragment
    #   koff2 : float, probability of disruption for a dloop / macro homology / zipped - fragment
    #          (actually all three represent the same thing)
    #   ke1 : float, probability of starting extension upon at a terminal dloop
    #   ke2 : float, probability of starting extension upon at an internal dloop
    #   nb_rad54 : int, number of rad54 to place on the filament
    #   nb_rdh54 : int, number of rdh54 to place on the filament
    #   mismatches : tuple(int, int), [0] number of maximum allowed mismatches per elongation / tethering
    #                                 [1] number of consecutive mismatches allowed per elongation / tethering

    kon: float | int
    koff1: float | int
    koff2: float | int
    ke1: float | int
    ke2: float | int
    nb_rad54: int
    nb_rdh54: int
    rad54_size: int
    rad54_fp: int
    threshold_mismatches: int
    consecutive_mismatches: int


