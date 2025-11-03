import numpy as np
import os
import shutil
from os.path import join

import genomatch.utils as utils

from concurrent.futures import ThreadPoolExecutor


def _process_one(uid: str):
    rec_dir = join(root_dir, uid, "records")
    aggr_dir = join(root_dir, uid, rec_dir, "aggregated")
    os.makedirs(aggr_dir, exist_ok=True)

    files = [f for f in os.listdir(rec_dir) if f.endswith(".npz") or f.endswith(".tsv")]
    for f in files:

        # ### 1
        # if "DLC" in f:
        #     npz = np.load(join(rec_dir, f))
        #     arr_names = npz.files
        #     filament_name = f.split("_")[0]
        #
        #     for d_name in arr_names:
        #         mat2d = npz[d_name]
        #         n_cells, n_timepoints = mat2d.shape
        #         new_name = f"{filament_name}_{d_name}_dlc_raw.npz"
        #         np.savez_compressed(join(aggr_dir, new_name), arr=mat2d)
        #
        #         mat1d_cache = np.zeros((len(crosslinkers), n_timepoints), dtype=np.float32)
        #         for ii_xc, xc in enumerate(crosslinkers):
        #             mat1d: np.ndarray = utils.apply_crosslink(mat2d, xc, n_cells)
        #             mat1d_cache[ii_xc] = mat1d
        #
        #         np.savez_compressed(
        #             join(aggr_dir, f"{filament_name}_{d_name}_dlc_crosslinked_aggr.npz"),
        #             **{f"arr{xc}": mat1d_cache[ii_xc] for ii_xc, xc in enumerate(crosslinkers)}
        #         )
        #
        # else:
        #     src_path = join(rec_dir, f)
        #     dst_path = join(aggr_dir, f)
        #     shutil.copy2(src_path, dst_path)


        ### 2
        os.remove(join(rec_dir, f))



    print(f"Processed simulation (UID: {uid})")

def apply_new_crosslink(batch_path: str):
    sim_dirs = [d for d in os.listdir(batch_path) if os.path.isdir(join(root_dir, d)) and d.isdigit()]

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 12) as ex:
        list(ex.map(_process_one, sim_dirs))



if __name__ == "__main__":
    root_dir = "/home/adminico/Documents/projects-data/genomatch/HPC/2025-10-27-02-19-28"
    crosslinkers = [1, 100, 150, 200, 250, 300, 400, 500, 600, 750, 900, 1000]
    apply_new_crosslink(root_dir)