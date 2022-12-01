from src.simulation.experiment import Batch, SimProtocol


def init_batch()->Batch:

    batch = Batch()
    batch.seed = 771
    batch.timepoints = 1400
    batch.nb_cells = 1
    batch.crosslink_density = 800
    batch.microhomology_size = 8
    batch.singlecell_saver = 6
    batch.profiler = False
    batch.progressbar = True

    sim_protocol = SimProtocol(kon=0.9, koff1=0.1, koff2=0.05, ke1=0.005, ke2=0.005,
                               nb_rad54=8, nb_rdh54=2, mismatches=(2, 2))

    sim_batch = Batch(simulations=[sim_protocol])
    dir_batch = records.build_batch_dir(timepoints=timepoints,
                                        seed=seed,
                                        nb_cells=nb_cells,
                                        crosslink_density=crosslink_density)

    return sim_batch