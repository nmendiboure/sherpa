#!/usr/bin/env  python3

import os
import numpy as np

from classes.genome import Genome
from classes.filament import Filament
from classes.donor import Donor
import system.protocol as protocol
import system.batch as batch
import system.simulation as simulation

if __name__ == '__main__':
    cwd = os.getcwd()

    #   CREATING BATCH
    batch = batch.Batch(name="mybatch")
    batch_protocol = protocol.GlobalProtocol()
    batch_protocol.seed = 720
    batch_protocol.timepoints = 4400
    batch_protocol.bins_size = 20*10**3
    batch_protocol.nb_cells = 1
    batch_protocol.threads = 1
    batch_protocol.crosslink_density = 500
    batch_protocol.microhomology_size = 8
    batch_protocol.make_plots = True
    batch_protocol.profiler = False
    batch_protocol.progressbar = True
    batch.protocol = batch_protocol
    batch.protocol.checking()
    batch.dirs['cwd'] = cwd
    batch.build_dirs()
    print(f"Batch : {batch.uid}")

    #   CREATING SIMULATION
    simu = simulation.Simu()

    yeast_genome: Genome = Genome.load_pickle(cwd + '/data/pickle/yeast.gnm')
    print('Pickle : Successful importation of yeast genome')
    simu.genome = yeast_genome

    LY: Filament = Filament.load_pickle(cwd + '/data/pickle/LY.fil')
    print(f'Pickle : Successful importation of LY filament ({LY.length} bp)')
    LY.make_contacts_bins(data_dir=batch.dirs["data"], binning=batch.protocol.bins_size)
    simu.add_filament(LY)

    # L: Filament = Filament.load_pickle(cwd + '/data/pickle/L.fil')
    # print(f'Pickle : Successful importation of L filament ({L.length} bp)')
    # L.make_contacts_bins(data_dir=batch.dirs["data"], binning=batch.protocol.bins_size)
    # simu.add_filament(L)
    #
    # L500: Filament = Filament.load_pickle(cwd + '/data/pickle/L500.fil')
    # print(f'Pickle : Successful importation of L500 filament ({L500.length} bp)')
    # L500.make_contacts_bins(data_dir=batch.dirs["data"], binning=batch.protocol.bins_size)
    # simu.add_filament(L500)

    simu_protocol = protocol.SimuProtocol()
    simu_protocol.kon = 0.9
    simu_protocol.koff1 = 0.2
    simu_protocol.koff2 = 0.05
    simu_protocol.ke1 = 0.000001
    simu_protocol.ke2 = 0.000001
    simu_protocol.prop_rad54 = 1/250
    simu_protocol.prop_rdh54 = 1/1000
    simu_protocol.rad54_footprint = 5
    simu_protocol.rad54_tolerance = 2
    simu_protocol.threshold_mismatches = 2
    simu_protocol.consecutive_mismatches = 2
    simu.protocol = simu_protocol

    #   Expected donor (LYS2) information / location
    lys2 = Donor(
        name='lys2',
        chromosome='chr2',
        strand="3to5",
        positions=[p for p in np.arange(339258, 343437)],
        bins=['chr2_320000_340000', 'chr2_340000_360000']
    )

    simu.add_donor(lys2)
    batch.add_simu(simu)
    batch.run()
