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

    batch_params = dict(
        seed=999, timepoints=14400, cpu=args.cpu, cells=120, binsize=20000,
        make_plots=True, profiler=False, progressbar=True)

    batch = Batch(params=batch_params, name="koff2-sensitivity")
    batch.mkdir(cwd=cwd, clear_cache=False)
    print(batch)
    batch.create_genome(genome_name,  f"Genome_{genome_name}.fa", "")
    batch.create_filaments(
        join(batch.dirs['inputs'], "sshic/donor_free/LeftDSB_sshic_contacts_20kb.tsv"),
        join(batch.dirs['inputs'], "sequences.tsv"),
        ["LY"])

    lys2 = Donor('lys2', batch.genome, 'chr2', '3to5', list(range(339258, 341327)), batch.protocol.binsize)
    can1 = Donor('can1', batch.genome, 'chr5', '5to3', list(range(33026, 35095)), batch.protocol.binsize)
    batch.add_donors(lys2)

    simu_params_list = []
    koff2_values = [0.0, 0.00005, 0.0005, 0.00075, 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.025, 0.05, 0.075, 0.1]
    for koff2 in koff2_values:
        simu_params_list.append({
            'kon': 0.9,
            'koff1': 0.4,
            'koff2': koff2,
            'ke1': 0.00001,
            'ke2': 0.00001,
            'prop_rad54': 1 / 300,
            'prop_rdh54': 1 / 600,
            'rad54_footprint': 15,
            'rad54_tolerance': 4,
            'mm_threshold': 3,
            'mm_consecutive': 2
        })

    for simu_params in simu_params_list:
        new_simu = Simu(simu_params)
        batch.add_simus(new_simu)
    batch.run()
