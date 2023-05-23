#!/usr/bin/env  python3

import os
import system.protocol as protocol
import system.batch as batch
import system.simulation as simulation
import classes.donor as donor

if __name__ == '__main__':
    genome_name = "S288c"
    cwd = os.getcwd()
    #   CREATING BATCH
    batch = batch.Batch(name="profile2")
    print(batch)
    batch_protocol = protocol.GlobalProtocol()
    batch_protocol.seed = 999
    batch_protocol.timepoints = 13600
    batch_protocol.bins_size = 20*10**3
    batch_protocol.nb_cells = 54
    batch_protocol.threads = 1
    batch_protocol.crosslink_density = 500
    batch_protocol.microhomology_size = 8
    batch_protocol.make_plots = True
    batch_protocol.profiler = False
    batch_protocol.progressbar = True
    batch.add_protocol(batch_protocol)
    batch.dirs['cwd'] = cwd
    batch.build_dirs()
    batch.create_genome(genome_name,  f"Genome_{genome_name}.fa", "")
    batch.create_filaments(
        os.path.join(batch.dirs['inputs'], "sequences.tsv"),
        os.path.join(batch.dirs['inputs'], f"prebinned_index_{genome_name}.pkl"),
        ["LY", "Ty1LTR-LY", "L500", "L", "LY65x32"])

    #   Creation of the donors
    #   we need to give the range or slice of positions the donor takes on its chromosome
    #   the positions must be entered from 5' to 3', even if the donor is located on the crock (3' to 5') strand
    #   the constructor will automatically make the conversion of positions and bin according to the strand direction
    lys2 = donor.Donor('lys2', batch.genome, 'chr2', '3to5', list(range(339258, 341327)), batch_protocol.bins_size)
    can1 = donor.Donor('can1', batch.genome, 'chr5', '5to3', list(range(33026, 35095)), batch_protocol.bins_size)

    batch.add_donors(lys2)

    #   CREATING SIMULATION
    simu = simulation.Simu()
    simu_protocol = protocol.SimuProtocol()
    simu_protocol.kon = 0.8
    simu_protocol.koff1 = 0.4
    simu_protocol.koff2 = 0.0075
    simu_protocol.ke1 = 0.0002
    simu_protocol.ke2 = 0.0002
    simu_protocol.prop_rad54 = 1/250
    simu_protocol.prop_rdh54 = 1/800
    simu_protocol.rad54_footprint = 10
    simu_protocol.rad54_tolerance = 5
    simu_protocol.threshold_mismatches = 3
    simu_protocol.consecutive_mismatches = 2
    simu.protocol = simu_protocol

    batch.add_simu(simu)
    batch.run()
