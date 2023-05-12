#!/usr/bin/env  python3

import os
import system.protocol as protocol
import system.batch as batch
import system.simulation as simulation
import classes.donor as donor

if __name__ == '__main__':
    genome_name = "S288c"
    lys2 = donor.Donor(name='lys2', chromosome='chr2', strand="3to5",
                       positions=list(range(339258, 343437)),
                       bins=['chr2_320000_340000', 'chr2_340000_360000'])

    can1 = donor.Donor(name='can1', chromosome='chr5', strand="5to3",
                       positions=list(range(33026, 35095)), bins=['chr5_20000_40000'])

    cwd = os.getcwd()
    #   CREATING BATCH
    batch = batch.Batch(name="mybatch")
    print(batch)
    batch_protocol = protocol.GlobalProtocol()
    batch_protocol.seed = 999
    batch_protocol.timepoints = 5400
    batch_protocol.bins_size = 20*10**3
    batch_protocol.nb_cells = 23
    batch_protocol.threads = 1
    batch_protocol.crosslink_density = 500
    batch_protocol.microhomology_size = 8
    batch_protocol.make_plots = True
    batch_protocol.profiler = False
    batch_protocol.progressbar = True
    batch.add_protocol(batch_protocol)
    batch.dirs['cwd'] = cwd
    batch.build_dirs()
    batch.create_genome(genome_name, os.path.join(batch.dirs["inputs"], f"Genome_{genome_name}.fa"), "")
    batch.create_filaments(
        os.path.join(batch.dirs['inputs'], "sequences.tsv"),
        os.path.join(batch.dirs['inputs'], f"prebinned_index_{genome_name}.pkl"))
    batch.add_donors(lys2)

    #   CREATING SIMULATION
    simu = simulation.Simu()
    simu_protocol = protocol.SimuProtocol()
    simu_protocol.kon = 0.8
    simu_protocol.koff1 = 0.2
    simu_protocol.koff2 = 0.005
    simu_protocol.ke1 = 0.0001
    simu_protocol.ke2 = 0.0001
    simu_protocol.prop_rad54 = 1/180
    simu_protocol.prop_rdh54 = 1/660
    simu_protocol.rad54_footprint = 10
    simu_protocol.rad54_tolerance = 4
    simu_protocol.threshold_mismatches = 3
    simu_protocol.consecutive_mismatches = 2
    simu.protocol = simu_protocol

    batch.add_simu(simu)
    batch.run()
