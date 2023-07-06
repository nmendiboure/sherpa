#!/usr/bin/env  python3

import os
import json
import argparse
from os.path import join
from system.batch import Batch
from classes.donor import Donor


if __name__ == '__main__':
    # Load the configuration file
    with open('./batches/kon-sensitivity.json', 'r') as file:
        config = json.load(file)

    # Extract the parameters from the configuration
    batch_params = config["batch"]["params"]
    batch_name = config["batch"]["name"]
    genome_name = config["genome"]["name"]
    genome_desc = config["genome"]["description"]
    hic_path = config['paths']['hic_contacts']
    sequences_path = config['paths']['sequences']
    filaments = config["filaments"]
    donors = config["donors"]
    simu_params = config['simus']

    # Create the batch
    batch = Batch(params=batch_params, name=batch_name)
    batch.mkdir(cwd=os.getcwd(), clear_cache=False)
    print(batch)
    batch.create_genome(genome_name, f"Genome_{genome_name}.fa", "")
    batch.create_filaments(join(batch.dirs['inputs'], hic_path), join(batch.dirs['inputs'], sequences_path), filaments)
    for donor in donors:
        batch.add_donors(
            Donor(donor["name"], batch.genome, donor["chr"], donor["strand"], donor["loci"], batch.protocol.binsize)
        )
    pass

    # genome_name = "S288c"
    # cwd = os.getcwd()
    #
    # parser = argparse.ArgumentParser()
    # parser.add_argument('--cpu', type=int, default=1, help='Number of CPUs to use (default: 1)')
    # args = parser.parse_args()
    #
    # batch_params = dict(
    #     seed=999, timepoints=10000, cpu=args.cpu, cells=1, binsize=20000,
    #     make_plots=True, profiler=False, progressbar=True)
    #
    # batch = Batch(params=batch_params, name="batch")
    # batch.mkdir(cwd=cwd, clear_cache=False)
    # print(batch)
    # batch.create_genome(genome_name,  f"Genome_{genome_name}.fa", "")
    # batch.create_filaments(
    #     join(batch.dirs['inputs'], "sshic/donor_free/LeftDSB_sshic_contacts_20kb.tsv"),
    #     join(batch.dirs['inputs'], "sequences.tsv"),
    #     ["LY"])
    #
    # lys2 = Donor('lys2', batch.genome, 'chr2', '3to5', list(range(339258, 341327)), batch.protocol.binsize)
    # can1 = Donor('can1', batch.genome, 'chr5', '5to3', list(range(33026, 35095)), batch.protocol.binsize)
    # batch.add_donors(lys2)
    #
    # simu_params_list = [
    #     dict(kon=0.9, koff1=0.4, koff2=0.05, ke1=0.0000125, ke2=0.0000125, prop_rad54=1/200,
    #          prop_rdh54=1/600, rad54_footprint=15, rad54_tolerance=4, mm_threshold=2, mm_consecutive=2)
    #     ]
    #
    # batch.create_simulations(simu_params_list)
    # batch.run()
