"""One archive per simulation: compress a folder <uid>/ into <uid>.tar, extract those of a batch."""

import os
import shutil
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from os.path import basename, exists, isdir, join

from tqdm import tqdm

from sherpa.records.layout import find_batches, list_simulations


def remove_folder(path: str) -> None:
    """A failure is logged, not raised: the results are already written."""
    try:
        shutil.rmtree(path)
    except OSError as exc:
        print(f"[UTL] :: [ERROR] : could not delete {path}: {exc}", flush=True)


def compress(folder: str, remove: bool = False) -> None:
    """Archive the folder in <folder>.tar. Not gzipped: its files already are, one more pass
    would take 9 times longer to gain 8 %. The renamings: <uid>/ and <uid>.tar are complete, or
    absent, even if the job is killed here."""
    start = time.time()
    with tarfile.open(folder + ".tar.part", "w") as tar:
        tar.add(folder, arcname="")
    os.replace(folder + ".tar.part", folder + ".tar")
    if remove:
        shutil.rmtree(folder + ".part", ignore_errors=True)
        os.rename(folder, folder + ".part")
        shutil.rmtree(folder + ".part")
    print(f"[UTL] :: [INFO ] : Simulation {basename(folder)} archived to {folder}.tar "
          f"in {time.time() - start:.2f} s", flush=True)


def _extract_one(folder: str, keep_tar: bool) -> str | None:
    """Unpack <folder>.tar unless it is done already, then remove it. Returns the error if there
    is one: the archive is then kept. Unpacked aside first, so that a folder is always complete."""
    aside = folder + ".part"
    try:
        if not isdir(folder):
            shutil.rmtree(aside, ignore_errors=True)
            os.makedirs(aside)
            with tarfile.open(folder + ".tar") as tar:
                tar.extractall(aside, members=[m for m in tar.getmembers() if m.name], filter="data")
            os.rename(aside, folder)
        if not keep_tar:
            os.remove(folder + ".tar")
        return None
    except Exception as e:
        shutil.rmtree(aside, ignore_errors=True)
        return f"{basename(folder)}: {type(e).__name__}: {e}"


def extract(roots: list[str], keep_tar: bool = False, n_workers: int = 1) -> int:
    """Unpack every <uid>.tar of these batches (or studies cut in jobs) next to it, and remove it
    unless `keep_tar`. Returns how many failed."""
    folders = [join(batch, uid) for root in roots for batch in find_batches(root)
               for uid in list_simulations(batch) if exists(join(batch, uid + ".tar"))]
    print(f"[UTL] :: [INFO ] : {len(folders)} archive(s) to extract, {n_workers} worker(s)", flush=True)
    errors = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for error in tqdm(pool.map(_extract_one, folders, [keep_tar] * len(folders)),
                          total=len(folders), desc="[EXTRACT]", unit="sim", ncols=100):
            if error:
                errors.append(error)
                print(f"[UTL] :: [ERROR] : {error}", flush=True)
    print(f"[UTL] :: [DONE ] : {len(folders) - len(errors)} extracted, {len(errors)} failed", flush=True)
    return len(errors)
