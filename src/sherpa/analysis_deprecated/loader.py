from __future__ import annotations

import io
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Literal

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm
import json
import pickle

ResourceKind = Literal["dlc", "ecdf", "stats", "dloops"]


# ---------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------

@dataclass
class SimulationData:
    """Container for Genomatch simulation artifacts for a single UID."""
    uid     : str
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
# Cache pickling utilities
# ---------------------------------------------------------------------


def _build_cache_meta(
    batch_dir: Path,
    filament: str,
    donors: Sequence[str],
    sim_ids: Sequence[str],
) -> dict:
    return {
        "batch_dir": str(batch_dir),
        "filament": filament,
        "donors": list(donors),
        "sim_ids": list(sorted(sim_ids)),
    }


def _meta_matches(old: dict, new: dict) -> bool:
    keys = ["batch_dir", "filament", "donors", "sim_ids"]
    for k in keys:
        if old.get(k) != new.get(k):
            return False
    return True


def try_load_cache(
    cache_dir: Path,
    meta_current: dict,
    what: Sequence[ResourceKind],
) -> Tuple[
    bool,
    dict[int, dict[str, dict[int, np.ndarray]]],
    dict[int, dict[str, np.ndarray]],
    dict[int, pd.DataFrame],
    dict[int, pd.DataFrame],
]:
    """
    Try to load cached all_* objects from pickles.

    cache_ok is True only if *all* requested kinds in `what` have a valid
    meta + pickle. If at least one requested kind is missing or invalid,
    cache_ok is False.
    """
    all_stats: dict[int, pd.DataFrame] = {}
    all_dloops: dict[int, pd.DataFrame] = {}
    all_ecdf: dict[int, dict[str, np.ndarray]] = {}
    all_dlc: dict[int, dict[str, dict[int, np.ndarray]]] = {}

    def _load_one(kind: ResourceKind) -> Optional[object]:
        meta_path = cache_dir / f"meta_loader_{kind}.json"
        pkl_path = cache_dir / f"all_{kind}.pkl"

        if not meta_path.exists() or not pkl_path.exists():
            return None

        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta_old = json.load(f)
        except Exception:
            return None

        if not _meta_matches(meta_old, meta_current):
            return None

        try:
            with pkl_path.open("rb") as f:
                return pickle.load(f)
        except Exception:
            return None

    loaded_kinds: set[ResourceKind] = set()

    if "stats" in what:
        obj_stats = _load_one("stats")
        if obj_stats is not None:
            all_stats = obj_stats
            loaded_kinds.add("stats")

    if "dloops" in what:
        obj_dloops = _load_one("dloops")
        if obj_dloops is not None:
            all_dloops = obj_dloops
            loaded_kinds.add("dloops")

    if "ecdf" in what:
        obj_ecdf = _load_one("ecdf")
        if obj_ecdf is not None:
            all_ecdf = obj_ecdf
            loaded_kinds.add("ecdf")

    if "dlc" in what:
        obj_dlc = _load_one("dlc")
        if obj_dlc is not None:
            all_dlc = obj_dlc
            loaded_kinds.add("dlc")

    # cache_ok only if *every* requested kind has been loaded
    cache_ok = all(kind in loaded_kinds for kind in what)

    return cache_ok, all_dlc, all_ecdf, all_stats, all_dloops


def save_cache(
    cache_dir: Path,
    meta: dict,
    all_dlc: dict[int, dict[str, dict[int, np.ndarray]]],
    all_ecdf: dict[int, dict[str, np.ndarray]],
    all_stats: dict[int, pd.DataFrame],
    all_dloops: dict[int, pd.DataFrame],
) -> None:
    os.makedirs(cache_dir, exist_ok=True)

    def _atomic_json(obj: dict, path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
        tmp.replace(path)

    def _atomic_pickle(obj: object, path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)

    # stats
    if all_stats:
        _atomic_json(meta, cache_dir / "meta_loader_stats.json")
        _atomic_pickle(all_stats, cache_dir / "all_stats.pkl")

    # dloops
    if all_dloops:
        _atomic_json(meta, cache_dir / "meta_loader_dloops.json")
        _atomic_pickle(all_dloops, cache_dir / "all_dloops.pkl")

    # ecdf
    if all_ecdf:
        _atomic_json(meta, cache_dir / "meta_loader_ecdf.json")
        _atomic_pickle(all_ecdf, cache_dir / "all_ecdf.pkl")

    # dlc
    if all_dlc:
        _atomic_json(meta, cache_dir / "meta_loader_dlc.json")
        _atomic_pickle(all_dlc, cache_dir / "all_dlc.pkl")


# ---------------------------------------------------------------------
# Core loader
# ---------------------------------------------------------------------

def scan_batch_dir(batch_dir: Path) -> Tuple[str, str, List[str]]:
    """
    Scan a batch_dir for parameters_space.tsv, YAML config and available UIDs.

    Returns
    -------
    params_path : str
    yaml_path   : str
    avail_uids  : list[str]
    """
    params_path: Optional[str] = None
    yaml_path: Optional[str] = None
    avail_uids: List[str] = []

    with os.scandir(batch_dir) as it:
        for entry in it:
            if entry.is_file():
                if entry.name == "parameters_space.tsv":
                    params_path = entry.path
                elif entry.name.endswith(".yaml") and yaml_path is None:
                    yaml_path = entry.path
            elif entry.is_dir() and re.fullmatch(r'[0-9a-f]+', entry.name):
                avail_uids.append(entry.name)

    if not params_path:
        raise FileNotFoundError(f"No 'parameters_space.tsv' found in {batch_dir}")
    if not yaml_path:
        raise FileNotFoundError(f"No '.yaml' config file found in {batch_dir}")

    return params_path, yaml_path, avail_uids



# ---------------------------------------------------------------------
# Unified per-sim resource reading (extracted dir OR .tar.gz, one code path)
# ---------------------------------------------------------------------
# Each artifact lives at ``records/aggregated/<filament>[_<donor>]_<kind>``. We
# fetch the requested members as raw bytes -- from an extracted directory, or in
# a SINGLE sequential pass over an archive's gzip stream -- then parse them once.
# Reading bytes (not pandas ``memory_map`` nor ``np.load(mmap_mode=...)``, both of
# which need a real file and emit deprecation warnings) keeps the two sources
# identical and warning-free.

_AGGR = "records/aggregated"


def _map_chunksize(n_total: int) -> int:
    """Modest chunksize to cut per-task IPC overhead for large pools."""
    return max(1, min(32, n_total // 50))


def _resource_suffix_map(
    filament: str, donors: Sequence[str] | None, requested: set
) -> Dict[str, str]:
    """Map each requested resource key to its member suffix (per-donor for dlc)."""
    smap: Dict[str, str] = {}
    if "stats" in requested:
        smap["stats"] = f"{_AGGR}/{filament}_summary_stats.tsv"
    if "dloops" in requested:
        smap["dloops"] = f"{_AGGR}/{filament}_dloops.tsv"
    if "ecdf" in requested:
        smap["ecdf"] = f"{_AGGR}/{filament}_ecdf_aggr.npz"
    if "dlc" in requested:
        for d in (donors or []):
            smap[f"dlc:{d}"] = f"{_AGGR}/{filament}_{d}_dlc_crosslinked_aggr.npz"
    return smap


def _blobs_from_dir(sim_dir: str, suffixes: Sequence[str]) -> Dict[str, bytes]:
    """Read the requested member files from an extracted ``<uid>/`` directory."""
    blobs: Dict[str, bytes] = {}
    for suf in suffixes:
        path = os.path.join(sim_dir, suf)
        if os.path.isfile(path):
            with open(path, "rb") as fh:
                blobs[suf] = fh.read()
    return blobs


def _parse_blobs(
    uid: str,
    blobs: Dict[str, bytes],
    smap: Dict[str, str],
    requested: set,
    donors: Sequence[str] | None,
    strict: bool,
) -> SimulationData:
    """Parse raw member bytes into a :class:`SimulationData` (source-agnostic)."""
    data = SimulationData(uid=uid)

    if "dlc" in requested and donors is None:
        data.error = "dlc requested but 'donors' is None"
        return data

    missing: List[str] = []
    try:
        if "stats" in requested:
            b = blobs.get(smap["stats"])
            if b is None:
                missing.append(smap["stats"])
            else:
                data.stats = pd.read_csv(io.BytesIO(b), sep="\t", index_col=0)

        if "dloops" in requested:
            b = blobs.get(smap["dloops"])
            if b is None:
                missing.append(smap["dloops"])
            else:
                data.dloops = pd.read_csv(io.BytesIO(b), sep="\t")

        if "ecdf" in requested:
            b = blobs.get(smap["ecdf"])
            if b is None:
                missing.append(smap["ecdf"])
            else:
                with np.load(io.BytesIO(b)) as npz:
                    data.ecdf = {k: npz[k] for k in npz.files}

        if "dlc" in requested:
            dlc: Dict[str, Dict[int, np.ndarray]] = {}
            for d in (donors or []):
                suf = smap.get(f"dlc:{d}", "")
                b = blobs.get(suf)
                if b is None:
                    missing.append(suf or f"dlc:{d}")
                    continue
                with np.load(io.BytesIO(b)) as npz:
                    cache: Dict[int, np.ndarray] = {}
                    for key in npz.files:
                        try:
                            t = int(key.split(".")[0][3:])
                        except (ValueError, IndexError):
                            continue
                        cache[t] = npz[key]
                dlc[d] = cache
            data.dlc = dlc

        data.missing = tuple(missing)
        if strict and missing:
            data.error = f"missing required file(s): {missing}"
        return data

    except Exception as e:  # noqa: BLE001
        data.error = f"{type(e).__name__}: {e}"
        return data


def load_simulation(
    uid: str,
    batch_dir: str | Path,
    filament: str,
    donors: Sequence[str] | None = None,
    what: Sequence[ResourceKind] | None = None,
    strict: bool = True,
) -> SimulationData:
    """
    Load one simulation's artifacts from its extracted ``<uid>/`` directory under
    ``batch_dir`` (``<uid>/records/aggregated/...``). ``what`` selects any subset of
    {"dlc","ecdf","stats","dloops"} (all four if None); with ``strict`` a missing
    requested file marks the sim failed.
    """
    requested: set = set(what) if what is not None else {"dlc", "ecdf", "stats", "dloops"}
    sim_dir = os.path.join(str(batch_dir), str(uid))
    smap = _resource_suffix_map(filament, donors, requested)
    try:
        blobs = _blobs_from_dir(sim_dir, list(smap.values()))
    except Exception as e:  # noqa: BLE001
        data = SimulationData(uid=uid)
        data.error = f"{type(e).__name__}: {e}"
        return data
    return _parse_blobs(uid, blobs, smap, requested, donors, strict)


# ---------------------------------------------------------------------
# Worker wrapper (for ProcessPoolExecutor)
# ---------------------------------------------------------------------

def worker_load_simulation_data(
    simu: str,
    batch_dir: str,
    filament: str,
    donors: Sequence[str] | None = None,
    what: Sequence[ResourceKind] | None = None,
    strict: bool = True,
) -> Tuple[
    bool,
    str,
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
    uid : str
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

def load(
    batch_dir: str | Path,
    what: Sequence[ResourceKind] = ("dlc", "ecdf", "stats", "dloops"),
    strict: bool = True,
    workers: Optional[int] = None,
    limit: Optional[int] = None,
    use_cache: bool = True,
    show_progress: bool = True,
):
    """
    High-level batch loader.

    - Scans batch_dir for parameters_space.tsv, YAML and simulation UIDs.
    - Extracts filament, donors, n_cells, n_timepoints.
    - Optionally uses a pickle cache.
    - Loads all requested resources in parallel.
    """
    batch_dir = Path(batch_dir).expanduser().resolve()
    if not batch_dir.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir}")

    # New-architecture dispatch: a merged batch carries a manifest of (possibly
    # compressed, scattered) simulations -> route to the manifest/archive loader.
    if (batch_dir / "manifest.tsv").is_file():
        return load_from_manifest(
            merged_dir=batch_dir, what=what, strict=strict, workers=workers,
            limit=limit, use_cache=use_cache, show_progress=show_progress,
        )

    print("[STEP 1] Scanning batch directory…")
    params_path, yaml_path, avail_uids = scan_batch_dir(batch_dir)

    # ---------------------------
    # Load parameter file & YAML
    # ---------------------------
    print("[STEP 2] Loading parameter space and YAML config…")
    df_params = pd.read_csv(params_path, sep="\t", dtype={"uid": str})
    all_uids = df_params["uid"].astype(str).tolist()
    missing = len(set(all_uids) - set(avail_uids))
    print(f"Found {len(avail_uids)}/{len(all_uids)} simulations (missing {missing})")

    with open(yaml_path, "r", encoding="utf-8") as f:
        yaml_cfg = yaml.safe_load(f)

    n_timepoints = int(df_params.get("n_timepoints", pd.Series([0])).iloc[0])
    n_cells      = int(df_params.get("n_cells", pd.Series([0])).iloc[0])
    filament     = yaml_cfg["filament"]["name"]
    donors       = [don["name"] for don in yaml_cfg.get("donors", [])]

    # Use only actually available UIDs
    sim_ids: List[str] = sorted(avail_uids)
    if not sim_ids:
        raise RuntimeError(f"No simulation subdirectories found in {batch_dir}")

    if limit is not None:
        sim_ids = sim_ids[:limit]

    n_total = len(sim_ids)
    print()
    print("[STEP 3] Preparing parallel loading…")
    print(f"[INFO] Batch dir  : {batch_dir}")
    print(f"[INFO] YAML       : {yaml_path}")
    print(f"[INFO] Params TSV : {params_path}")
    print(f"[INFO] Filament   : {filament}")
    print(f"[INFO] Donors     : {donors}")
    print(f"[INFO] What       : {list(what)}")
    print(f"[INFO] Strict     : {strict}")
    print(f"[INFO] Workers    : {workers or 'auto'}")
    print(f"[INFO] N sims     : {n_total}")

    # ---------------------- cache handling ----------------------
    CACHE_DIR = batch_dir / ".cache"
    meta_current = _build_cache_meta(
        batch_dir=batch_dir,
        filament=filament,
        donors=donors,
        sim_ids=sim_ids,
    )

    all_dlc    : dict[int, dict[str, dict[int, np.ndarray]]] = {}
    all_ecdf   : dict[int, dict[str, np.ndarray]] = {}
    all_stats  : dict[int, pd.DataFrame] = {}
    all_dloops : dict[int, pd.DataFrame] = {}
    results    : List[Tuple[int, bool, Optional[str]]] = []
    n_ok       : int = 0

    cache_ok = False
    if use_cache:
        cache_ok, all_dlc, all_ecdf, all_stats, all_dloops = try_load_cache(
            cache_dir=CACHE_DIR,
            meta_current=meta_current,
            what=what,
        )

    if cache_ok:
        print("[CACHE] Valid cache found for requested resources, skipping re-load from NPZ/TSV.")
        n_ok = n_total
    else:
        print("[CACHE] No valid cache for requested resources, loading from NPZ/TSV...")

        worker = partial(
            worker_load_simulation_data,
            batch_dir=str(batch_dir),
            filament=filament,
            donors=donors,
            what=what,
            strict=strict,
        )

        with ProcessPoolExecutor(max_workers=workers) as executor:
            iterator = executor.map(worker, sim_ids, chunksize=_map_chunksize(n_total))

            if show_progress:
                iterator = tqdm(
                    iterator,
                    total=n_total,
                    desc="[LOADING SIMULATIONS]".ljust(20),
                    unit="sim",
                    colour="cyan",
                    ncols=120,
                )

            for ok, uid, dlc, ecdf, stats, dloops, err in iterator:
                results.append((uid, ok, err))
                if ok:
                    n_ok += 1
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

        if use_cache:
            print("[CACHE] Saving cache to disk...")
            save_cache(
                cache_dir=CACHE_DIR,
                meta=meta_current,
                all_dlc=all_dlc,
                all_ecdf=all_ecdf,
                all_stats=all_stats,
                all_dloops=all_dloops,
            )

    print()
    print(f"[SUMMARY] {n_ok}/{n_total} simulations loaded successfully.")

    # Build a metadata dict you can pass around
    meta = {
        "batch_dir"    : batch_dir,
        "params_path"  : params_path,
        "yaml_path"    : yaml_path,
        "filament"     : filament,
        "donors"       : donors,
        "n_cells"      : n_cells,
        "n_timepoints" : n_timepoints,
        "sim_ids"      : sim_ids,
        "what"         : list(what),
        "strict"       : strict,
    }

    return meta, all_dlc, all_ecdf, all_stats, all_dloops, results


# ---------------------------------------------------------------------
# Manifest-aware loading (sims scattered across shard/HPC trees)
# ---------------------------------------------------------------------
# A merged batch (produced by `sherpa merge`, after `sherpa extract`) leaves its
# simulations as extracted `<uid>/` directories scattered in their original
# shard/HPC trees; `manifest.tsv` maps each uid to the absolute `sim_path` of that
# directory. These helpers load each sim straight from its dir, so the existing
# stats / calibration pipelines run on the (scattered) merged set unchanged.


def _worker_load_manifest(
    task: Tuple[str, str],
    filament: str,
    donors: Sequence[str] | None = None,
    what: Sequence[ResourceKind] | None = None,
    strict: bool = True,
):
    """Pool worker: load one merged-manifest sim from its extracted ``<uid>/`` dir
    (``sim_path``). ``batch_dir`` is the sim's parent shard dir."""
    uid, sim_path = task
    data = load_simulation(
        uid=uid, batch_dir=os.path.dirname(sim_path),
        filament=filament, donors=donors, what=what, strict=strict,
    )
    err = data.error if data.error else ("missing: " + ", ".join(data.missing) if data.missing else None)
    return data.ok, data.uid, data.dlc, data.ecdf, data.stats, data.dloops, err


def load_from_manifest(
    merged_dir: str | Path,
    what: Sequence[ResourceKind] = ("stats", "dloops"),
    strict: bool = True,
    workers: Optional[int] = None,
    limit: Optional[int] = None,
    use_cache: bool = True,
    show_progress: bool = True,
):
    """High-level loader for a merged batch (a dir produced by ``sherpa merge``).

    Reads ``manifest.tsv`` (uid -> ``sim_path`` dir), ``config.yaml`` (filament /
    donors) and ``completed_datasets.tsv`` (uid + parameters), then loads the
    requested resources for every completed simulation from its ``<uid>/`` directory,
    in parallel. Returns the SAME tuple as :func:`load`, so downstream code
    (``analysis.stats`` / ``calibrate`` / ``ecdf``) is agnostic to the layout.
    Requires the sims to be extracted first (``sherpa extract``).
    """
    merged_dir = Path(merged_dir).expanduser().resolve()
    manifest_path = merged_dir / "manifest.tsv"
    config_path   = merged_dir / "config.yaml"
    params_path   = merged_dir / "completed_datasets.tsv"
    for p in (manifest_path, config_path, params_path):
        if not p.is_file():
            raise FileNotFoundError(f"Merged batch is missing {p.name}: {p}")

    print("[STEP 1] Reading manifest + merged config…")
    manifest = pd.read_csv(manifest_path, sep="\t", dtype={"uid": str}).drop_duplicates("uid")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    filament = cfg["filament"]["name"]
    donors   = [d["name"] for d in cfg.get("donors", [])]

    df_params = pd.read_csv(params_path, sep="\t", dtype={"uid": str})
    n_timepoints = int(df_params.get("n_timepoints", pd.Series([0])).iloc[0]) if len(df_params) else 0
    n_cells      = int(df_params.get("n_cells", pd.Series([0])).iloc[0]) if len(df_params) else 0

    # Only sims that completed (have parameters) AND are listed in the manifest.
    completed_uids = set(df_params["uid"])
    keep = manifest[manifest["uid"].isin(completed_uids)].copy()
    src = {r.uid: str(r.sim_path) for r in keep.itertuples(index=False)
           if isinstance(r.sim_path, str)}

    sim_ids: List[str] = sorted(src.keys())
    if not sim_ids:
        raise RuntimeError(f"No completed simulations found via manifest in {merged_dir}")
    if limit is not None:
        sim_ids = sim_ids[:limit]
    n_total = len(sim_ids)

    print(f"[INFO] Merged dir : {merged_dir}")
    print(f"[INFO] Filament   : {filament}   Donors: {donors}")
    print(f"[INFO] What       : {list(what)}   Strict: {strict}   Workers: {workers or 'auto'}")
    print(f"[INFO] N sims     : {n_total} (of {len(manifest)} in manifest, {len(completed_uids)} completed)")

    CACHE_DIR = merged_dir / ".cache"
    meta_current = _build_cache_meta(merged_dir, filament, donors, sim_ids)

    all_dlc: dict = {}
    all_ecdf: dict = {}
    all_stats: dict = {}
    all_dloops: dict = {}
    results: List[Tuple[str, bool, Optional[str]]] = []
    n_ok = 0

    cache_ok = False
    if use_cache:
        cache_ok, all_dlc, all_ecdf, all_stats, all_dloops = try_load_cache(CACHE_DIR, meta_current, what)

    if cache_ok:
        print("[CACHE] Valid cache found, skipping re-load from archives.")
        n_ok = n_total
    else:
        worker = partial(_worker_load_manifest, filament=filament, donors=donors, what=what, strict=strict)
        tasks = [(uid, src[uid]) for uid in sim_ids]

        with ProcessPoolExecutor(max_workers=workers) as executor:
            iterator = executor.map(worker, tasks, chunksize=_map_chunksize(n_total))
            if show_progress:
                iterator = tqdm(iterator, total=n_total, desc="[LOADING SIMS]".ljust(20),
                                unit="sim", colour="cyan", ncols=120)
            for ok, uid, dlc, ecdf, stats, dloops, err in iterator:
                results.append((uid, ok, err))
                if ok:
                    n_ok += 1
                    if dlc is not None:    all_dlc[uid] = dlc
                    if ecdf is not None:   all_ecdf[uid] = ecdf
                    if stats is not None:  all_stats[uid] = stats
                    if dloops is not None: all_dloops[uid] = dloops
                else:
                    print(f"[WARN] UID {uid}: {err}")

        if use_cache:
            print("[CACHE] Saving cache to disk…")
            save_cache(CACHE_DIR, meta_current, all_dlc, all_ecdf, all_stats, all_dloops)

    print(f"\n[SUMMARY] {n_ok}/{n_total} simulations loaded successfully.")

    meta = {
        "batch_dir"    : merged_dir,
        "params_path"  : str(params_path),
        "yaml_path"    : str(config_path),
        "filament"     : filament,
        "donors"       : donors,
        "n_cells"      : n_cells,
        "n_timepoints" : n_timepoints,
        "sim_ids"      : sim_ids,
        "what"         : list(what),
        "strict"       : strict,
    }
    return meta, all_dlc, all_ecdf, all_stats, all_dloops, results


if __name__ == "__main__":

    BATCH_DIR = "/home/nicolas/Documents/projects-data/sherpa/HPC/2026-01-05-Nano"
    WHAT: List[ResourceKind] = [
        "dlc",
        "ecdf",
        "stats",
        "dloops"
    ]
    STRICT = True             # False = allow partial loading
    WORKERS: Optional[int] = 10
    LIMIT: Optional[int] = None
    USE_CACHE: bool = True
    # --------------------------------------------------

    meta, res_all_dlc, res_all_ecdf, res_all_stats, res_all_dloops, results_all = load(
        batch_dir=BATCH_DIR,
        what=WHAT,
        strict=STRICT,
        workers=WORKERS,
        limit=LIMIT,
        use_cache=USE_CACHE,
        show_progress=True,
    )
