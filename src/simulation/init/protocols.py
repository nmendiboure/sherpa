# from typing import Tuple
# from src.simulation.experiment import Batch, SimProtocol
# import src.simulation.utils.records as records
#
#
# def init_batch() -> Tuple[Batch, str]:
#
#     new_batch = Batch()
#     new_batch.seed = 771
#     new_batch.timepoints = 1400
#     new_batch.nb_cells = 1
#     new_batch.crosslink_density = 800
#     new_batch.microhomology_size = 8
#     new_batch.singlecell_saver = 6
#     new_batch.profiler = False
#     new_batch.progressbar = True
#
#     sim_protocol = SimProtocol(kon=0.9, koff1=0.1, koff2=0.05, ke1=0.005, ke2=0.005,
#                                nb_rad54=8, nb_rdh54=2, mismatches=(2, 2))
#
#     new_batch.simulations = [sim_protocol]
#
#     dir_new_batch = records.build_batch_dir(my_batch=new_batch)
#
#     return new_batch, dir_new_batch
