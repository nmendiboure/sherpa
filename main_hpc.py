#!/usr/bin/env  python3

import os
import argparse
from system.batch import Batch
from system.simulation import Simu
from classes.donor import Donor


def main(
        data_dir: str,
        genome_name: str,
        sshic_contacts_path: str,
        sequences_path: str,
        batch_params: list | tuple,
        simulation_params_list: list,
):
    batch = Batch(params=batch_params, name="test2")
    batch.mkdir(cwd=os.getcwd(), data=data_dir, clear_cache=False)
    print(batch)
    batch.create_genome(genome_name, f"Genome_{genome_name}.fa", "")
    batch.create_filaments(sshic_contacts_path, sequences_path)

    lys2 = Donor('lys2', batch.genome, 'chr2', '3to5', list(range(339258, 341327)), batch.protocol.binsize)
    can1 = Donor('can1', batch.genome, 'chr5', '5to3', list(range(33026, 35095)), batch.protocol.binsize)
    batch.add_donors(lys2)

    for params_set in simulation_params_list:
        simu = Simu((0.8, 0.4, 0.0055, 0.0000115, 0.0000115, 1 / 200, 1 / 600, 10, 5, 3, 2))
        batch.add_simus(simu)
    batch.run()


if __name__ == '__main__':

    """
    --data ./data
    --hic ./data/inputs/sshic/LeftDSB_sshic_contacts_20kb.tsv
    --sequences ./data/inputs/sequences.tsv
    --genome S288c
    --seed 999
    --tp 16000
    --cpu 8
    --cells 100
    --binsize 20000
    --crosslink 500
    --kmersize 8
    --plot
    """

    parser = argparse.ArgumentParser(
        description="Script that processes COSMOHS on HPC.")

    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--hic", type=str, required=True)
    parser.add_argument("--sequences", type=str, required=True)
    parser.add_argument("--genome", type=str, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--binsize", type=int, required=True)
    parser.add_argument("--crosslink", type=int, required=True)
    parser.add_argument("--kmersize", type=int, required=True)
    parser.add_argument("--plot", type=bool, required=True)
    args = parser.parse_args()

    #   kon, koff1, koff2, ke1, ke2, prop_rad54, prop_rdh54, rad54_footprint,
    #   rad54_tolerance, threshold_mismatches, consecutive_mismatches
    simu_protocols = [
        (0.9, 0.5, 0.0055, 0.0000115, 0.0000115, 1 / 200, 1 / 600, 1, 0, 3, 2),
        (0.6, 0.3, 0.0055, 0.0000115, 0.0000115, 1 / 200, 1 / 600, 9, 4, 3, 3),
        (0.8, 0.4, 0.0055, 0.0000115, 0.0000115, 1 / 200, 1 / 600, 11, 5, 3, 2),
        (0.8, 0.4, 0.025, 0.00005, 0.00005, 1 / 200, 1 / 600, 10, 5, 2, 2),
        (0.8, 0.4, 0.01, 0.000225, 0.000225, 1 / 220, 1 / 660, 15, 3, 3, 3),
    ]

    profiler = False if len(simu_protocols) > 1 else True
    progressbar = False if len(simu_protocols) > 1 else True

    #   seed, timepoint, threads,  nb_cells, bins_size, crosslink_density, microhomology_size,
    #   make_plot, profiler, progressbar
    batch_protocol = (args.seed, args.tp, args.cpu, args.cells, args.binsize,
                      args.crosslink, args.kmersize, args.plot, profiler, progressbar)

    main(args.data, args.genome, args.hic, args.sequences, batch_protocol, simu_protocols)

