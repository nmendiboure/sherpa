
from __future__ import annotations

import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from os.path import join
from typing import Optional, Tuple

import numpy as np
import yaml


def apply_crosslink(arr2d: np.ndarray, xc: int, n_cells: int) -> np.ndarray:
    """Same output as sherpa.utils.apply_crosslink (min(a/xc,1) == min(a,xc)/xc,
    verified to ~1e-9 float32 rounding) but reformulated to stay in the source
    uint16 dtype until the final per-timepoint reduction, instead of promoting
    the full (n_cells, timepoints) array to float64 then float32 -- that was a
    ~2GB throwaway allocation per call, measured at 3.8x the cost of this version
    on a 6000x28800 array. Kept local (not imported from sherpa.utils) so this
    script never pulls in mpi4py, which calls MPI_Init() as an import side effect
    for no reason here and would get forked into every pool worker."""
    if xc > 1:
        mat1d = np.sum(np.minimum(arr2d, xc), axis=0, dtype=np.float32)
        mat1d /= xc
    else:
        mat1d = np.sum(arr2d, axis=0, dtype=np.float32)
    mat1d /= n_cells
    return mat1d


def find_aggregated_dirs(root: str) -> list[str]:
    """Every simulation's `records/aggregated/` directory under `root`, at any
    nesting depth -- works for a flat HPC batch and a sharded QMC study alike."""
    hits = []
    for dirpath, dirnames, _filenames in os.walk(root):
        if (os.path.basename(dirpath) == "aggregated"
                and os.path.basename(os.path.dirname(dirpath)) == "records"):
            hits.append(dirpath)
            dirnames[:] = []  # nothing of interest below an aggregated/ dir
    return hits


def backfill_one(aggr_dir: str, *, filament_name: str, donor_names: list[str],
                  crosslinkers: list[int], dlc_smoothing: Optional[int]
                  ) -> Tuple[str, int, int, Optional[str]]:
    """Write the missing `{filament}_{donor}_dlc_crosslinked_aggr.npz` for one sim.

    Returns (aggr_dir, n_written, n_skipped, error). n_skipped counts donors whose
    crosslinked file already exists (untouched) or whose dlc_raw.npz is absent.
    """
    n_written = n_skipped = 0
    try:
        for donor in donor_names:
            dst = join(aggr_dir, f"{filament_name}_{donor}_dlc_crosslinked_aggr.npz")
            if os.path.isfile(dst):
                n_skipped += 1
                continue
            src = join(aggr_dir, f"{filament_name}_{donor}_dlc_raw.npz")
            if not os.path.isfile(src):
                n_skipped += 1
                continue

            with np.load(src) as npz:
                mat2d = npz["arr"]
            n_cells, timepoints = mat2d.shape

            mat1d_cache = np.zeros((len(crosslinkers), timepoints), dtype=np.float32)
            for ii_xc, xc in enumerate(crosslinkers):
                mat1d = apply_crosslink(mat2d, xc, n_cells)
                if dlc_smoothing and dlc_smoothing > 1:
                    kernel = np.ones(dlc_smoothing, dtype=float) / float(dlc_smoothing)
                    mat1d = np.convolve(mat1d, kernel, mode="same")
                mat1d_cache[ii_xc] = mat1d

            tmp = dst + ".tmp"
            with open(tmp, "wb") as fh:
                np.savez_compressed(
                    fh, **{f"arr{xc}": mat1d_cache[ii_xc] for ii_xc, xc in enumerate(crosslinkers)}
                )
            os.replace(tmp, dst)   # atomic: dst only ever appears whole
            n_written += 1

        return (aggr_dir, n_written, n_skipped, None)
    except Exception as e:  # noqa: BLE001
        return (aggr_dir, n_written, n_skipped, f"{type(e).__name__}: {e}")


def main(batch_roots: list[str], config_yaml: str, workers: Optional[int] = None) -> None:
    with open(config_yaml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    filament_name = cfg["filament"]["name"]
    donor_names = [d["name"] for d in cfg.get("donors", [])]
    data_aggr = cfg["plots"]["aggr"]
    crosslinkers = list(data_aggr.get("crosslinkers", [500]))
    if 1 not in crosslinkers:
        crosslinkers = [1] + crosslinkers          # aggregate.py always includes xc=1 as reference
    dlc_smoothing = data_aggr.get("dlc_smoothing", None)

    print(f"[backfill] filament={filament_name} donors={donor_names} "
          f"crosslinkers={crosslinkers} dlc_smoothing={dlc_smoothing}")

    aggr_dirs: list[str] = []
    for root in batch_roots:
        root = os.path.abspath(root)
        if not os.path.isdir(root):
            raise FileNotFoundError(f"Batch directory does not exist: {root!r}")
        found = find_aggregated_dirs(root)
        print(f"[backfill] {root}: {len(found)} simulation(s) found")
        aggr_dirs.extend(found)

    print(f"[backfill] plan: {len(aggr_dirs)} simulation(s) total, workers={workers or 'auto'}")

    worker = partial(backfill_one, filament_name=filament_name, donor_names=donor_names,
                      crosslinkers=crosslinkers, dlc_smoothing=dlc_smoothing)

    n_ok = n_fail = n_written = n_skipped = 0
    t0 = time.time()

    if aggr_dirs:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, (aggr_dir, written, skipped, err) in enumerate(
                    ex.map(worker, aggr_dirs, chunksize=16), start=1):
                n_written += written
                n_skipped += skipped
                if err is None:
                    n_ok += 1
                else:
                    n_fail += 1
                    print(f"[backfill] ERROR: {aggr_dir}: {err}")
                if i % 500 == 0 or i == len(aggr_dirs):
                    print(f"[backfill] {i}/{len(aggr_dirs)} sims processed "
                          f"({time.time() - t0:.0f}s elapsed)")

    print("[backfill] done")
    print(f"    sims ok            : {n_ok}")
    print(f"    sims failed        : {n_fail}")
    print(f"    files written      : {n_written}")
    print(f"    files skipped      : {n_skipped} (already present or no dlc_raw.npz)")
    print(f"    elapsed            : {time.time() - t0:.0f}s")


if __name__ == "__main__":
    # Edit these before running.
    BATCH_ROOTS = [
        "/home/nicolas/Documents/projects-data/sherpa/HPC/ifb_batch_qmc_X2201",
    ]
    CONFIG_YAML = "/home/nicolas/Documents/projects-data/sherpa/HPC/ifb_batch_qmc_X2200-1M/config.yaml"
    WORKERS = 14

    main(BATCH_ROOTS, CONFIG_YAML, WORKERS)