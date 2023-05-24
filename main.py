#!/usr/bin/env  python3

import os
from os.path import join
from system.batch import Batch
from system.simulation import Simu
from classes.donor import Donor


if __name__ == '__main__':
    genome_name = "S288c"
    cwd = os.getcwd()
    """
    CREATING BATCH
    Order to give parameters :
        - seed, timepoint, threads,  nb_cells, bins_size, crosslink_density, microhomology_size, 
        make_plot, profiler, progressbar
    """

    batch = Batch(params=(999, 10000, 1, 1, 20000, 500, 8, True, False, True), name="test", cwd=cwd)
    print(batch)
    batch.create_genome(genome_name,  f"Genome_{genome_name}.fa", "")
    batch.create_filaments(
        join(batch.dirs['inputs'], "sequences.tsv"),
        join(batch.dirs['inputs'], f"prebinned_index_{genome_name}.pkl"),
        ["LY"])

    """
    CREATING DONOR(S)
    
    we need to give the range or slice of positions the donor takes on its chromosome
    the positions must be entered from 5' to 3', even if the donor is located on the crock (3' to 5') strand
    the constructor will automatically make the conversion of positions and bin according to the strand direction
    """

    lys2 = Donor('lys2', batch.genome, 'chr2', '3to5', list(range(339258, 341327)), batch.protocol.binsize)
    can1 = Donor('can1', batch.genome, 'chr5', '5to3', list(range(33026, 35095)), batch.protocol.binsize)
    batch.add_donors(lys2)

    """
    CREATING SIMULATION(S)
    
    Order to give parameters :
        - kon, koff1, koff2, ke1, ke2, prop_rad54, prop_rdh54, rad54_footprint, rad54_tolerance, 
        threshold_mismatches, consecutive_mismatches
    """

    simu_0 = Simu((0.8, 0.4, 0.0075, 0.000000002, 0.000000002, 1/250, 1/800, 10, 5, 3, 2))
    # simu_1 = Simu((0.9, 0.3, 0.0085, 0.00002, 0.00002, 1/200, 1/600, 10, 5, 3, 2))
    # simu_2 = Simu((0.9, 0.6, 0.025, 0.000002, 0.000002, 1/200, 1/680, 1, 1, 3, 3))
    # simu_3 = Simu((0.4, 0.5, 0.05, 0.00005, 0.00005, 1/400, 1/900, 1, 1, 2, 2))

    batch.add_simus(simu_0)
    batch.run()
