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
    """

    batch_params = dict(
        seed=1999, timepoints=10000, cpu=1, cells=1, binsize=20000, make_plots=True, profiler=False, progressbar=True)

    batch = Batch(params=batch_params, name="test2")
    batch.mkdir(cwd=cwd, clear_cache=False)
    print(batch)
    batch.create_genome(genome_name,  f"Genome_{genome_name}.fa", "")
    batch.create_filaments(
        join(batch.dirs['inputs'], "sshic/LeftDSB_sshic_contacts_20kb.tsv"),
        join(batch.dirs['inputs'], "sequences.tsv"),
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

    simu_params = dict(kon=0.8, koff1=0.4, koff2=0.0055, ke1=0.0000115, ke2=0.0000115, prop_rad54=1/200,
                       prop_rdh54=1/600, rad54_footprint=10, rad54_tolerance=3, mm_threshold=3, mm_consecutive=2)

    simu = Simu(simu_params)
    batch.add_simus(simu)
    batch.run()
