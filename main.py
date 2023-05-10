#!/usr/bin/env  python3

import os
import numpy as np

from classes.donor import Donor
import system.protocol as protocol
import system.batch as batch
import system.simulation as simulation

if __name__ == '__main__':
    cwd = os.getcwd()

    #   Expected donor (LYS2) information / location
    lys2 = Donor(
        name='lys2',
        chromosome='chr2',
        strand="3to5",
        positions=[p for p in np.arange(339258, 343437)],
        bins=['chr2_320000_340000', 'chr2_340000_360000']
    )

    can1 = Donor(
        name='can1',
        chromosome='chr5',
        strand="5to3",
        positions=[p for p in np.arange(33026, 35095)],
        bins=['chr5_20000_40000']
    )

    #   CREATING BATCH
    batch = batch.Batch(name="mybatch")
    print(batch)
    batch_protocol = protocol.GlobalProtocol()
    batch_protocol.seed = 999
    batch_protocol.timepoints = 1600
    batch_protocol.bins_size = 20*10**3
    batch_protocol.nb_cells = 3
    batch_protocol.threads = 1
    batch_protocol.crosslink_density = 500
    batch_protocol.microhomology_size = 8
    batch_protocol.make_plots = True
    batch_protocol.profiler = False
    batch_protocol.progressbar = True
    batch.add_protocol(batch_protocol)
    batch.protocol.checking()
    batch.dirs['cwd'] = cwd
    batch.build_dirs()
    batch.add_donors(lys2, can1)
    batch.load_binary_genome("S288c_can1")
    batch.load_binary_filaments("LY", "L", "L500")

    #   CREATING SIMULATION
    simu = simulation.Simu()
    simu_protocol = protocol.SimuProtocol()
    simu_protocol.kon = 0.6
    simu_protocol.koff1 = 0.2
    simu_protocol.koff2 = 0.002
    simu_protocol.ke1 = 0.00002
    simu_protocol.ke2 = 0.00001
    simu_protocol.prop_rad54 = 1/250
    simu_protocol.prop_rdh54 = 1/1000
    simu_protocol.rad54_footprint = 5
    simu_protocol.rad54_tolerance = 2
    simu_protocol.threshold_mismatches = 2
    simu_protocol.consecutive_mismatches = 2
    simu.protocol = simu_protocol

    batch.add_simu(simu)
    batch.run()
