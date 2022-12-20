import numpy as np
from typing import Tuple

import src.simulation.core as core

from src.simulation.classes.proteins import RAD51, RAD54
from src.simulation.classes.genome import Genome
from src.simulation.classes.filament import Filament
from src.simulation.classes.experiment import SimProtocol


def homology_search(occupied_rad51: RAD51,
                    occupied_rad54: RAD54,
                    filament: Filament,
                    yeast_genome: Genome,
                    contact_bin_matrix: np.ndarray,
                    idx_to_bins: dict,
                    sim_protocol: SimProtocol,
                    sei_bindings_tries: int,
                    t: int) -> Tuple[RAD51, RAD54]:
        
    if len(occupied_rad51.fragments) > 0:
        """
        #####################################################################
        #######           EXTEND FRAGMENTS THAT ARE EXTENDABLE        #######
        #####################################################################
        """
        #   If the filament shares homology somewhere in the genome,
        #   it will try to extend the fragment that is already bound
        #   to form bigger and stronger fragment
        #   This will only work if the fragment has been previously classified as
        #       extendable by the 'pre_extension' function
        occupied_rad51 = core.extension(rad51=occupied_rad51,
                                        rad54=occupied_rad54,
                                        filament=filament,
                                        genome=yeast_genome,
                                        cutoff_mm=sim_protocol.threshold_mismatches,
                                        consec_mm=sim_protocol.consecutive_mismatches,
                                        pattern_size=8)

    """
    #####################################################################
    #######           GENOME WIDE SEARCH OF HOMOLOGIES            #######
    #####################################################################
    """

    #   Search for every free site on the filament if we can bind another microhomology
    occupied_rad51 = core.genome_wide_sei(rad51=occupied_rad51,
                                          rad54=occupied_rad54,
                                          current_timestep=t,
                                          initial_binding_tries=sei_bindings_tries,
                                          filament=filament,
                                          kon=sim_protocol.kon,
                                          bins_matrix=contact_bin_matrix,
                                          idx_to_bins=idx_to_bins)

    #   For each new bound microhomologies, we look if they are extendable, at least for pattern of
    #       x (parameters 'extendable_size') nts at both right
    #       and left of the newly bound microhomologies
    occupied_rad51 = core.pre_extension(rad51=occupied_rad51,
                                        filament=filament,
                                        genome=yeast_genome,
                                        mismatches_threshold=1,
                                        extendable_size=3)

    """
    #####################################################################
    #######           MICROHOMOLOGY DISRUPTIONS - KOFF1           #######
    #####################################################################
    """

    #   As there is a probability of association called Kon into the function genome_wide_sei,
    #   there is also a probability of dissociation called Koff  (1)
    #   This probability changes according the size of the bound fragment and the number
    #   of homologies that it contains.
    occupied_rad51 = core.fragment_disruption(rad51=occupied_rad51,
                                              koff1=sim_protocol.koff1)
    """
    #####################################################################
    #######      GENOME INVASION / DLOOP FORMATION  /  KOFF2      #######
    #####################################################################
    """
    #   When we get a longer enough fragment bound to the filament and that this one is
    #   'touching' a rad54, motor protein, it will trigger the formation of a dloop.
    #   For the moment there is few rules:
    #       - Only rad54 can move
    #       - rad54 only move from 3' to 5'
    #       - rad54 movement are stopped if it encounters a rdh54, another rad54,
    #           or a too high number of mismatches
    occupied_rad51, occupied_rad54 = core.dloop_formation(rad51=occupied_rad51,
                                                          rad54=occupied_rad54,
                                                          meps=None,
                                                          current_timestep=t)

    #   In the same way we have koff (1) to disrupt and regulates microhomologies binding
    #   and fragment extensions, we now have koff (2) which acts similar but only over the dloop,
    #   also called zipped fragment, because there are stronger, and thus it's harder to disrupt
    #   than no zipped fragment.
    #   Generally, koff2 << koff1
    occupied_rad51, occupied_rad54 = core.dloop_disruption(rad51=occupied_rad51,
                                                           rad54=occupied_rad54,
                                                           koff2=sim_protocol.koff2)

    return occupied_rad51, occupied_rad54
