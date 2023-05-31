#!/usr/bin/env  python3

import os
import argparse
from os.path import join
from system.batch import Batch
from system.simulation import Simu
from classes.donor import Donor


if __name__ == '__main__':
    genome_name = "S288c"
    cwd = os.getcwd()

    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu', type=int, default=1, help='Number of CPUs to use (default: 1)')
    args = parser.parse_args()

    """
    CREATING BATCH
    """

    batch_params = dict(
        seed=2019, timepoints=7200, cpu=args.cpu, cells=10, binsize=20000,
        make_plots=True, profiler=False, progressbar=True)

    batch = Batch(params=batch_params, name="batch2")
    batch.mkdir(cwd=cwd, clear_cache=False)
    print(batch)
    batch.create_genome(genome_name,  f"Genome_{genome_name}.fa", "")
    batch.create_filaments(
        join(batch.dirs['inputs'], "sshic/LeftDSB_sshic_contacts_20kb.tsv"),
        join(batch.dirs['inputs'], "sequences.tsv"),
        ["Ty1LTR-LY", "LY"])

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

    simu_params_list = [
        dict(kon=0.8, koff1=0.4, koff2=0.005, ke1=0.0000025, ke2=0.0000025, prop_rad54=1/200,
             prop_rdh54=1/600, rad54_footprint=8, rad54_tolerance=2, mm_threshold=3, mm_consecutive=3),
        # dict(kon=0.9, koff1=0.2, koff2=0.008, ke1=0.0001, ke2=0.0001, prop_rad54=1/260,
        #      prop_rdh54=1/720, rad54_footprint=15, rad54_tolerance=3, mm_threshold=3, mm_consecutive=2),
        # dict(kon=0.1, koff1=0.2, koff2=0.02, ke1=0.0001, ke2=0.0001, prop_rad54=1 / 400,
        #      prop_rdh54=1 / 720, rad54_footprint=15, rad54_tolerance=3, mm_threshold=3, mm_consecutive=2),
        # dict(kon=0.7, koff1=0.7, koff2=0.008, ke1=0.0001, ke2=0.0001, prop_rad54=1 / 260,
        #      prop_rdh54=1 / 720, rad54_footprint=15, rad54_tolerance=3, mm_threshold=3, mm_consecutive=2),
        # dict(kon=0.3, koff1=0.9, koff2=0.008, ke1=0.0001, ke2=0.0001, prop_rad54=1 / 260,
        #      prop_rdh54=1 / 720, rad54_footprint=15, rad54_tolerance=3, mm_threshold=3, mm_consecutive=2),
        # dict(kon=0.9, koff1=0.8, koff2=0.008, ke1=0.000001, ke2=0.000001, prop_rad54=1 / 260,
        #      prop_rdh54=1 / 720, rad54_footprint=15, rad54_tolerance=3, mm_threshold=3, mm_consecutive=2),
        # dict(kon=0.9, koff1=0.18, koff2=0.01, ke1=0.000001, ke2=0.000001, prop_rad54=1 / 330,
        #      prop_rdh54=1 / 320, rad54_footprint=10, rad54_tolerance=2, mm_threshold=3, mm_consecutive=3),
        # dict(kon=0.755, koff1=0.2, koff2=0.000008, ke1=0.0001, ke2=0.0001, prop_rad54=1 / 260,
        #      prop_rdh54=1 / 720, rad54_footprint=15, rad54_tolerance=3, mm_threshold=3, mm_consecutive=3)
        ]

    for simu_params in simu_params_list:
        new_simu = Simu(simu_params)
        batch.add_simus(new_simu)
    batch.run()
