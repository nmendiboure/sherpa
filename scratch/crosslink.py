import numpy as np
import os
import shutil
from os.path import join
from concurrent.futures import ProcessPoolExecutor, as_completed

import genomatch.utils as utils


def _process_one(uid: str):
    rec_dir = join(root_dir, uid, "records")
    aggr_dir = join(rec_dir, "aggregated")
    os.makedirs(aggr_dir, exist_ok=True)

    files = [f for f in os.listdir(rec_dir) if f.endswith(".npz") or f.endswith(".tsv")]
    for f in files:
        src_path = join(rec_dir, f)

        # --- 1: process DLC NPZ files ---
        if "DLC" in f:
            npz = np.load(src_path)
            arr_names = npz.files
            filament_name = f.split("_")[0]

            for d_name in arr_names:
                mat2d = npz[d_name]
                n_cells, n_timepoints = mat2d.shape

                new_name = f"{filament_name}_{d_name}_dlc_raw.npz"
                np.savez_compressed(join(aggr_dir, new_name), arr=mat2d)

                mat1d_cache = np.zeros((len(crosslinkers), n_timepoints), dtype=np.float32)
                for ii_xc, xc in enumerate(crosslinkers):
                    mat1d = utils.apply_crosslink(mat2d, xc, n_cells)
                    mat1d_cache[ii_xc] = mat1d

                np.savez_compressed(
                    join(aggr_dir, f"{filament_name}_{d_name}_dlc_crosslinked_aggr.npz"),
                    **{f"arr{xc}": mat1d_cache[ii_xc] for ii_xc, xc in enumerate(crosslinkers)}
                )

        # --- 2: copy other files (.tsv or non-DLC npz) ---
        else:
            dst_path = join(aggr_dir, f)
            shutil.copy2(src_path, dst_path)

        # # --- 3: cleanup ---
        # os.remove(src_path)

    print(f"[OK] Processed simulation UID={uid}")


def apply_new_crosslink(batch_path: str):
    sim_dirs = [
        d for d in os.listdir(batch_path)
        if os.path.isdir(join(batch_path, d)) and d.isdigit()
    ]

    print(f"[INFO] Found {len(sim_dirs)} simulations to process")

    with ProcessPoolExecutor(max_workers=12) as ex:
        futures = [ex.submit(_process_one, uid) for uid in sim_dirs]
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as e:
                print(f"[ERR] Worker failed: {e}")


if __name__ == "__main__":
    root_dir = "/home/adminico/Documents/projects-data/genomatch/HPC/2025-10-31-10-17-06-test"
    crosslinkers = [100, 150, 200, 250, 300, 400, 500, 600, 750, 900, 1000]
    apply_new_crosslink(root_dir)