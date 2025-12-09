from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Literal

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

ResourceKind = Literal["dlc", "ecdf", "stats", "dloops"]


# ---------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------

@dataclass
class SimulationData:
    """Container for Genomatch simulation artifacts for a single UID."""
    uid     : int
    dlc     : Optional[Dict[str, Dict[int, np.ndarray]]]    = None
    ecdf    : Optional[Dict[str, np.ndarray]]               = None
    stats   : Optional[pd.DataFrame]                        = None
    dloops  : Optional[pd.DataFrame]                        = None

    # Diagnostics
    missing : Tuple[str, ...]   = ()
    error   : Optional[str]     = None

    @property
    def ok(self) -> bool:
        """True if there was no hard error and no requested file is missing."""
        return self.error is None and not self.missing


# ---------------------------------------------------------------------
# Core loader
# ---------------------------------------------------------------------

def load_simulation(
    uid: int,
    batch_dir: str | Path,
    filament: str,
    donors: Sequence[str] | None = None,
    what: Sequence[ResourceKind] | None = None,
    strict: bool = True,
) -> SimulationData:
    """
    Load one simulation's artifacts in a configurable way.

    Parameters
    ----------
    uid
        Simulation UID (directory name under batch_dir).
    batch_dir
        Path to the batch directory.
    filament
        Filament name (used as prefix for files).
    donors
        Donor names to load DLC NPZ/NPY for. Required if "dlc" is requested.
    what
        Iterable specifying which resources to load. Any subset of:
        {"dlc", "ecdf", "stats", "dloops"}.
        If None, defaults to loading all four.
    strict
        - If True: any missing requested file results in error and no partial
          data is returned.
        - If False: loads what is available, records missing paths in
          SimulationData.missing, and SimulationData.ok may be False even
          though some data is present.

    Returns
    -------
    SimulationData
    """
    batch_dir = Path(batch_dir)
    aggr_path = batch_dir / str(uid) / "records" / "aggregated"

    if what is None:
        requested: set[ResourceKind] = {"dlc", "ecdf", "stats", "dloops"}
    else:
        requested = set(what)

    data = SimulationData(uid=uid)

    try:
        missing: list[str] = []

        stats_path  = aggr_path / f"{filament}_summary_stats.tsv"
        dloops_path = aggr_path / f"{filament}_dloops.tsv"
        ecdf_path   = aggr_path / f"{filament}_ecdf_aggr.npz"

        # ---------------------- stats ----------------------
        if "stats" in requested:
            if stats_path.exists():
                data.stats = pd.read_csv(
                    stats_path,
                    sep="\t",
                    low_memory=True,
                    memory_map=True,
                    index_col=0,
                )
            else:
                missing.append(str(stats_path))
                if strict:
                    data.error = f"missing required file: {stats_path}"
                    data.missing = tuple(missing)
                    return data

        # ---------------------- dloops ---------------------
        if "dloops" in requested:
            if dloops_path.exists():
                data.dloops = pd.read_csv(
                    dloops_path,
                    sep="\t",
                    low_memory=True,
                    memory_map=True,
                )
            else:
                missing.append(str(dloops_path))
                if strict:
                    data.error = f"missing required file: {dloops_path}"
                    data.missing = tuple(missing)
                    return data

        # ---------------------- ecdf -----------------------
        if "ecdf" in requested:
            if ecdf_path.exists():
                ecdf_npz = np.load(ecdf_path, mmap_mode="r")
                ecdf_dict: Dict[str, np.ndarray] = {}
                for k in ecdf_npz.files:
                    ecdf_dict[k] = ecdf_npz[k]
                data.ecdf = ecdf_dict
            else:
                missing.append(str(ecdf_path))
                if strict:
                    data.error = f"missing required file: {ecdf_path}"
                    data.missing = tuple(missing)
                    return data

        # ---------------------- dlc (NPZ / NPY cache) -----
        if "dlc" in requested:
            if donors is None:
                raise ValueError("dlc requested but 'donors' is None")

            dlc: Dict[str, Dict[int, np.ndarray]] = {}
            for donor in donors:
                filename = f"{filament}_{donor}_dlc_crosslinked_aggr"
                npz_path = aggr_path / f"{filename}.npz"
                npy_folder = aggr_path / filename

                # prefer npy cache if present
                if npy_folder.exists():
                    cache: Dict[int, np.ndarray] = {}
                    for m in os.listdir(npy_folder):
                        if not m.endswith(".npy"):
                            continue
                        t = int(m.split(".")[0][3:])
                        cache[t] = np.load(npy_folder / m, mmap_mode="r")
                else:
                    if not npz_path.exists():
                        missing.append(str(npz_path))
                        if strict:
                            data.error = f"missing required file: {npz_path}"
                            data.missing = tuple(missing)
                            return data
                        else:
                            # skip this donor in non-strict mode
                            continue

                    cache = {}
                    npz = np.load(npz_path, mmap_mode="r")
                    os.makedirs(npy_folder, exist_ok=True)
                    for key in npz.files:
                        base = key.split(".")[0]
                        if not base.startswith("mat"):
                            continue
                        t = int(base[3:])
                        arr = npz[key]
                        cache[t] = arr
                        np.save(npy_folder / f"{base}.npy", arr)

                dlc[donor] = cache

            data.dlc = dlc

        data.missing = tuple(missing)
        return data

    except Exception as e:
        data.error = f"{type(e).__name__}: {e}"
        return data


# ---------------------------------------------------------------------
# Worker wrapper (for ProcessPoolExecutor)
# ---------------------------------------------------------------------

def worker_load_simulation_data(
    simu: int,
    batch_dir: str,
    filament: str,
    donors: Sequence[str] | None = None,
    what: Sequence[ResourceKind] | None = None,
    strict: bool = True,
) -> Tuple[
    bool,
    int,
    Dict[str, Dict[int, np.ndarray]] | None,
    Dict[str, np.ndarray] | None,
    pd.DataFrame | None,
    pd.DataFrame | None,
    str | None,
]:
    """
    Worker wrapper compatible with ProcessPoolExecutor.

    Returns
    -------
    ok : bool
        True if all requested pieces were loaded successfully.
    uid : int
        Simulation UID.
    dlc : dict[donor, dict[int, np.ndarray]] | None
    ecdf : dict[str, np.ndarray] | None
    df_stats : pd.DataFrame | None
    df_dloops : pd.DataFrame | None
    err : str | None
        Error message if loading failed or something is missing in strict mode.
    """
    data = load_simulation(
        uid=simu,
        batch_dir=batch_dir,
        filament=filament,
        donors=donors,
        what=what,
        strict=strict,
    )

    err = None
    if data.error:
        err = data.error
    elif data.missing:
        err = "missing: " + ", ".join(data.missing)

    return (
        data.ok,
        data.uid,
        data.dlc,
        data.ecdf,
        data.stats,
        data.dloops,
        err,
    )


# ---------------------------------------------------------------------
# Very simple main: edit constants and run
# ---------------------------------------------------------------------

if __name__ == "__main__":

    # -------- EDIT THESE CONSTANTS AS YOU LIKE --------
    BATCH_DIR = "/home/adminico/Documents/projects-data/genomatch/HPC/2025-12-08-15-00-28"
    WHAT: List[ResourceKind] = ["dlc", "ecdf", "stats", "dloops"]
    STRICT = True                          # False = allow partial loading
    WORKERS: Optional[int] = 10          # None => os.cpu_count()
    LIMIT: Optional[int] = None            # e.g. 100 to test only first 100 sims
    # --------------------------------------------------

    batch_dir = Path(BATCH_DIR).expanduser().resolve()
    if not batch_dir.is_dir():
        raise SystemExit(f"[ERROR] Batch directory not found: {batch_dir}")

    # ------------------------------------------------------------
    # Scan batch_dir for parameters, yaml and available simulations
    # ------------------------------------------------------------
    print("[STEP 1] Scanning batch directory…")
    print(f"[INFO] Batch dir: {batch_dir}")

    params_path: Optional[str] = None
    yaml_path: Optional[str] = None
    avail_uids: List[int] = []

    with os.scandir(batch_dir) as it:
        for entry in it:
            if entry.is_file():
                if entry.name == "parameters_space.tsv":
                    params_path = entry.path
                elif entry.name.endswith(".yaml") and yaml_path is None:
                    yaml_path = entry.path
            elif entry.is_dir() and entry.name.isdigit():
                avail_uids.append(int(entry.name))

    if not params_path:
        raise FileNotFoundError(f"No 'parameters_space.tsv' found in {batch_dir}")
    if not yaml_path:
        raise FileNotFoundError(f"No '.yaml' config file found in {batch_dir}")

    # ---------------------------
    # Load parameter file & YAML
    # ---------------------------
    print("[STEP 2] Loading parameter space and YAML config…")
    df_params = pd.read_csv(params_path, sep="\t")
    all_uids = df_params["uid"].astype(int).tolist()
    missing = len(set(all_uids) - set(avail_uids))
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {missing})")

    with open(yaml_path, "r", encoding="utf-8") as f:
        yaml_cfg = yaml.safe_load(f)

    filament     = yaml_cfg["filament"]["name"]
    donors       = [don["name"] for don in yaml_cfg.get("donors", [])]

    # Use only actually available UIDs
    sim_ids: List[int] = sorted(avail_uids)
    if not sim_ids:
        raise SystemExit(f"[ERROR] No simulation subdirectories found in {batch_dir}")

    if LIMIT is not None:
        sim_ids = sim_ids[:LIMIT]

    n_total = len(sim_ids)
    n_ok = 0
    results: List[Tuple[int, bool, Optional[str]]] = []

    print()
    print("[STEP 3] Parallel loading of simulations…")
    print(f"[INFO] Batch dir  : {batch_dir}")
    print(f"[INFO] YAML       : {yaml_path}")
    print(f"[INFO] Params TSV : {params_path}")
    print(f"[INFO] Filament   : {filament}")
    print(f"[INFO] Donors     : {donors}")
    print(f"[INFO] What       : {WHAT}")
    print(f"[INFO] Strict     : {STRICT}")
    print(f"[INFO] Workers    : {WORKERS or 'auto'}")
    print(f"[INFO] N sims     : {n_total}")

    worker = partial(
        worker_load_simulation_data,
        batch_dir=str(batch_dir),
        filament=filament,
        donors=donors,
        what=WHAT,
        strict=STRICT,
    )

    all_dlc     : dict[int, dict[str, dict[int, np.ndarray]]] = {}
    all_ecdf    : dict[int, dict[str, np.ndarray]] = {}
    all_stats   : dict[int, pd.DataFrame] = {}
    all_dloops  : dict[int, pd.DataFrame] = {}

    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        iterator = executor.map(worker, sim_ids)
        for ok, uid, dlc, ecdf, stats, dloops, err in tqdm(
                iterator,
                total=n_total,
                desc="[LOADING SIMULATIONS]".ljust(20),
                unit="sim",
                colour="cyan",
                ncols=120,
        ):
            results.append((uid, ok, err))
            if ok:
                n_ok += 1

                # Store what was actually requested / loaded
                if dlc is not None:
                    all_dlc[uid] = dlc
                if ecdf is not None:
                    all_ecdf[uid] = ecdf
                if stats is not None:
                    all_stats[uid] = stats
                if dloops is not None:
                    all_dloops[uid] = dloops
            else:
                print(f"[WARN] UID {uid}: {err}")

    print()
    print(f"[SUMMARY] {n_ok}/{n_total} simulations loaded successfully.")
