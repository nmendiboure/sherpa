#!/usr/bin/env  python3

import argparse
from os.path import join
from system.batch import Batch
from system.simulation import Simu
from classes.donor import Donor

if __name__ == '__main__':
    genome_name = "S288c-CAN1"
    wd = "/home/nicolas/Documents/Projects/dna_repair"
    sshic_contacts = join(wd, "data/inputs/sshic/LeftDSB_sshic_contacts_20kb.tsv")
    filaments_sequences = join(wd, "data/inputs/sequences.tsv")

    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu', type=int, default=1, help='Number of CPUs to use (default: 1)')
    args = parser.parse_args()
    batch_params = dict(
        seed=3999, timepoints=6600, cpu=args.cpu, cells=120, binsize=20000,
        make_plots=True, profiler=False, progressbar=True)

    batch = Batch(params=batch_params, name="LYY2_and_CAN1")
    batch.mkdir(cwd=wd, clear_cache=False)
    batch.create_genome(genome_name, f"Genome_{genome_name}.fa")
    batch.create_filaments(sshic_contacts, filaments_sequences, ["LY"])

    lys2 = Donor('lys2', batch.genome, 'chr2', '3to5', list(range(339258, 341327)), batch.protocol.binsize)
    can1 = Donor('can1', batch.genome, 'chr5', '5to3', list(range(33026, 35095)), batch.protocol.binsize)
    batch.add_donors(lys2, can1)

    simu_params_list = [
        dict(kon=0.9, koff1=0.3, koff2=0.0075, ke1=0.000085, ke2=0.000085, prop_rad54=1 / 300,
             prop_rdh54=1 / 800, rad54_footprint=10, rad54_tolerance=4, mm_threshold=3, mm_consecutive=2),
    ]

    for simu_params in simu_params_list:
        new_simu = Simu(simu_params)
        batch.add_simus(new_simu)
    batch.run()
