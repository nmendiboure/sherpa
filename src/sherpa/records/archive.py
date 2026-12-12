"""A simulation folder as one archive: compress, extract, delete.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tarfile
import time
from typing import Any, Dict, List, Optional, Tuple

from mpi4py import MPI

from sherpa.records.layout import discover_sim_leaves, scan_leaf_sims

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()


def compress(folder: str, rm: bool = False):
    """Bundle the outputs of the simulation into an uncompressed .tar archive.

    The payload is ~96% .npz already written with savez_compressed, so gzip only
    re-scans incompressible data: measured ~9x slower for +8% size vs a plain tar.
    We therefore store (mode "w:") rather than "w:gz". Readers use "r:*"
    (auto-detect), so existing .tar.gz archives from older runs still extract.
    """
    start_time = time.time()
    with tarfile.open(folder + ".tar", "w") as ts_tar:
        ts_tar.add(folder, arcname="")

    if rm:
        shutil.rmtree(folder)

    elapsed = time.time() - start_time
    print(f"[UTL] :: [INFO ] :: [RANK{RANK}] : Simulation {os.path.basename(folder)} "
          f"archived to {folder}.tar in {elapsed:.2f} s", flush=True)






def _extract_archive(archive_path: str, dest_dir: str) -> None:
    """Extract ``<uid>.tar`` (or a legacy ``.tar.gz``) into ``dest_dir`` (= ``<leaf>/<uid>``).

    Archives were written with ``arcname=""`` (relative members + a bare root
    entry); member names are normalised and the root entry dropped before
    extraction. Raises on any tar error so callers never delete a tar that did
    not extract cleanly.
    """
    os.makedirs(dest_dir, exist_ok=True)
    # r:* auto-detects the compression, so both new .tar and legacy .tar.gz read.
    with tarfile.open(archive_path, "r:*") as tar:
        safe = []
        for m in tar.getmembers():
            m.name = m.name.lstrip("/")
            if not m.name or m.name in (".", "./"):
                continue
            safe.append(m)
        try:
            tar.extractall(dest_dir, members=safe, filter="fully_trusted")
        except TypeError:
            tar.extractall(dest_dir, members=safe)  # Python < 3.12 (no filter kw)


def _extract_worker(task: Tuple[str, str, bool]) -> Tuple[str, bool, bool, Optional[str]]:
    """Extract one archive (idempotent) and, unless keep_tar, remove it on success."""
    archive_path, dest_dir, keep_tar = task
    try:
        already = os.path.isdir(dest_dir) and bool(os.listdir(dest_dir))
        if not already:
            _extract_archive(archive_path, dest_dir)
        ok = os.path.isdir(dest_dir) and bool(os.listdir(dest_dir))
        removed = False
        if ok and not keep_tar and os.path.isfile(archive_path):
            os.remove(archive_path)
            removed = True
        return (dest_dir, ok, removed, None)
    except Exception as e:  # noqa: BLE001
        return (dest_dir, False, False, f"{type(e).__name__}: {e}")


def extract_simulations(
        batch_roots: List[str],
        keep_tar: bool = False,
        workers: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Extract every ``<uid>.tar`` (or legacy ``.tar.gz``) found under the given batch roots into a sibling
    ``<uid>/`` directory (in place), so the loader can read ``<uid>/records/...``
    straight from disk. Layout-agnostic: leaves are auto-detected at any nesting
    depth (flat HPC or ``shard_*``), exactly like ``merge``.

    By default the archive is REMOVED after a successful extraction (set
    ``keep_tar=True`` to keep it). Removal is per-archive and only happens when that
    archive extracted without error -- a failed extraction never deletes its tar.

    Already-extracted sims are skipped (idempotent); their tar is still removed
    unless ``keep_tar``.
    """
    if not batch_roots:
        raise ValueError("extract_simulations requires at least one batch directory.")

    batch_roots = [os.path.abspath(b) for b in batch_roots]

    tasks: List[Tuple[str, str, bool]] = []
    n_no_archive = 0
    for root in batch_roots:
        leaves = discover_sim_leaves(root)
        if not leaves:
            raise FileNotFoundError(f"No 'parameters_space.tsv' found anywhere under {root!r}.")
        for leaf, _rel in leaves:
            for _uid, rec in scan_leaf_sims(leaf).items():
                if not rec["archive_path"]:
                    n_no_archive += 1          # extracted-only sim, nothing to do
                    continue
                tasks.append((rec["archive_path"], rec["sim_path"], keep_tar))

    print(f"[UTL] :: [INFO ] : extract plan: {len(tasks)} archive(s) over "
          f"{len(batch_roots)} root(s)  keep_tar={keep_tar}  workers={workers or 'auto'}")
    if n_no_archive:
        print(f"[UTL] :: [INFO ] : {n_no_archive} sim(s) already extracted with no archive (skipped)")

    n_ok = n_fail = n_removed = 0
    if tasks:
        from concurrent.futures import ProcessPoolExecutor

        from tqdm import tqdm
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for dest, ok, removed, err in tqdm(
                    ex.map(_extract_worker, tasks), total=len(tasks),
                    desc="[EXTRACT]".ljust(18), unit="sim", ncols=120):
                if ok:
                    n_ok += 1
                    n_removed += int(removed)
                else:
                    n_fail += 1
                    print(f"[UTL] :: [ERROR] : extract failed for {dest}: {err}", flush=True)

    print("[UTL] :: [DONE ] : extraction complete")
    print(f"    extracted/ok : {n_ok}")
    print(f"    tar removed  : {n_removed}{'  (keep_tar)' if keep_tar else ''}")
    print(f"    failed       : {n_fail}")
    return {"n_tasks": len(tasks), "n_ok": n_ok, "n_failed": n_fail,
            "n_tar_removed": n_removed, "n_no_archive": n_no_archive,
            "keep_tar": bool(keep_tar)}


def rmtree(path: str):
    # Check if the path exists to avoid unnecessary errors from 'rm'.
    # os.path.lexists() is used to correctly handle broken symbolic links.
    if not os.path.lexists(path):
        print(f"[UTL] :: [INFO ] :: [RANK{RANK}] : Path does not exist, nothing to delete: {path}")
        return

    print(f"[UTL] :: [INFO ] :: [RANK{RANK}] : Deleting : {path}", flush=True)
    start_time = time.time()

    try:
        # Build the command. Using a list avoids shell injection vulnerabilities.
        command = ["rm", "-rf", path]

        # Execute the command.
        # check=True will raise a CalledProcessError if 'rm' returns a non-zero exit code.
        # This provides basic error handling.
        subprocess.run(command, check=True)

        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000
        print(f"[UTL] :: [INFO ] :: [RANK{RANK}] : Successfully deleted. Took {duration_ms:.2f} ms.", flush=True)

    except subprocess.CalledProcessError as e:
        print(f"[UTL] :: [ERROR] :: [RANK{RANK}] :  Failed to delete {path}. 'rm' command failed with exit code {e.returncode}.", flush=True)
        print(f"[UTL] :: [ERROR] :: [RANK{RANK}] : Stderr: {e.stderr}", flush=True)
    except FileNotFoundError:
        # This can happen if the 'rm' command itself is not found in the system's PATH.
        print(f"[UTL] :: [ERROR] :: [RANK{RANK}] : 'rm' command not found. This function requires a Unix-like environment.", flush=True)
    except Exception as e:
        # Catch any other unexpected errors.
        print(f"[UTL] :: [ERROR] :: [RANK{RANK}] : An unexpected error occurred: {e}", flush=True)


def write_extract_script(path: str) -> None:
    """
    Write a bash script to extract all .tar / .tar.gz archives in parallel, each into its own folder.
    """
    script = """

#!/bin/bash

# Extract all .tar / .tar.gz archives in parallel, each into its own folder (named after the archive)

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <directory_with_archives> <number_of_threads>"
  exit 1
fi

SOURCE_DIR=$1
THREADS=$2

PARALLEL_BIN=$(which parallel)

if [ -z "$PARALLEL_BIN" ]; then
  echo "Error: GNU parallel is not installed or not in PATH."
  exit 2
fi

if [ ! -d "$SOURCE_DIR" ]; then
  echo "Error: Directory '$SOURCE_DIR' does not exist."
  exit 3
fi

echo "Extracting archives from '$SOURCE_DIR' using $THREADS threads."

cd "$SOURCE_DIR" || exit 4

ls *.tar *.tar.gz 2> /dev/null | "$PARALLEL_BIN" -j "$THREADS" --eta '
  folder=$(basename {})
  folder=${folder%.tar.gz}
  folder=${folder%.tar}
  mkdir -p "$folder"
  tar -xf {} -C "$folder"
'

echo "Extraction completed."

"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(script)
