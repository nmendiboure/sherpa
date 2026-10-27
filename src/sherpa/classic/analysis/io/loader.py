from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Literal

import numpy as np
import pandas as pd

ResourceKind = Literal["dlc", "dlc_raw", "ecdf", "stats", "dloops", "4c", "bins", "mi"]

_AGGR = "records/aggregated"


@dataclass
class SimulationData:
    uid: str
    dlc: Optional[Dict[str, Dict[int, np.ndarray]]] = None
    dlc_raw: Optional[Dict[str, np.ndarray]] = None   # donor -> [n_cells x timepoints] per-cell DLC
    ecdf: Optional[Dict[str, np.ndarray]] = None
    stats: Optional[pd.DataFrame] = None
    dloops: Optional[pd.DataFrame] = None
    fourc: Optional[np.ndarray] = None                # [n_4c_steps x n_bins] population 4C profiles
    bins: Optional[np.ndarray] = None                 # [n_steps x n_bins] raw contact counts (noisefloor)
    mi: Optional[Dict[str, np.ndarray]] = None        # multi-invasions (aggregate.multi_invasions)
    missing: Tuple[str, ...] = ()
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and not self.missing


def _resource_suffix_map(filament: str, donors, requested: set) -> Dict[str, str]:
    """Resource key -> member path under <uid>/records/aggregated/ (per-donor for dlc)."""
    smap: Dict[str, str] = {}
    if "stats" in requested:
        smap["stats"] = f"{_AGGR}/{filament}_summary_stats.tsv.gz"
    if "dloops" in requested:
        smap["dloops"] = f"{_AGGR}/{filament}_dloops.tsv.gz"
    if "ecdf" in requested:
        smap["ecdf"] = f"{_AGGR}/{filament}_ecdf_aggr.npz"
    if "4c" in requested:
        smap["4c"] = f"{_AGGR}/{filament}_4c_profiles_aggr.npz"
    if "mi" in requested:
        smap["mi"] = f"{_AGGR}/{filament}_mi_aggr.npz"
    if "bins" in requested:
        smap["bins"] = f"{_AGGR}/{filament}_bins_aggr.npz"
    if "dlc" in requested:
        for d in (donors or []):
            smap[f"dlc:{d}"] = f"{_AGGR}/{filament}_{d}_dlc_crosslinked_aggr.npz"
    if "dlc_raw" in requested:
        for d in (donors or []):
            smap[f"dlc_raw:{d}"] = f"{_AGGR}/{filament}_{d}_dlc_raw.npz"
    return smap


def _blobs_from_dir(sim_dir: str, suffixes: Sequence[str]) -> Dict[str, bytes]:
    """Read each requested member as bytes, keyed by its *requested* suffix.

    stats/dloops are requested as ``*.tsv.gz`` (current default); sims aggregated
    before the gzip switch only have the plain ``*.tsv`` on disk, so we fall back
    to that legacy name and still store the bytes under the ``.tsv.gz`` key --
    `_parse_blobs` sniffs the gzip magic number rather than trusting the name.
    """
    blobs: Dict[str, bytes] = {}
    for suf in suffixes:
        candidates = [suf, suf[:-3]] if suf.endswith(".gz") else [suf]
        for cand in candidates:
            path = os.path.join(sim_dir, cand)
            if os.path.isfile(path):
                with open(path, "rb") as fh:
                    blobs[suf] = fh.read()
                break
    return blobs


def _read_tsv(b: bytes, **kwargs) -> pd.DataFrame:
    """`read_csv` over in-memory bytes, transparently handling gzip (sniffed from
    the magic number, since a BytesIO buffer has no filename to infer from)."""
    compression = "gzip" if b[:2] == b"\x1f\x8b" else None
    return pd.read_csv(io.BytesIO(b), sep="\t", compression=compression, **kwargs)


def _parse_blobs(uid, blobs, smap, requested, donors, strict) -> SimulationData:
    data = SimulationData(uid=uid)
    if ({"dlc", "dlc_raw"} & requested) and donors is None:
        data.error = "dlc/dlc_raw requested but 'donors' is None"
        return data

    missing: List[str] = []
    try:
        if "stats" in requested:
            b = blobs.get(smap["stats"])
            if b is None:
                missing.append(smap["stats"])
            else:
                data.stats = _read_tsv(b, index_col=0)

        if "dloops" in requested:
            b = blobs.get(smap["dloops"])
            if b is None:
                missing.append(smap["dloops"])
            else:
                data.dloops = _read_tsv(b)

        if "ecdf" in requested:
            b = blobs.get(smap["ecdf"])
            if b is None:
                missing.append(smap["ecdf"])
            else:
                with np.load(io.BytesIO(b)) as npz:
                    data.ecdf = {k: npz[k] for k in npz.files}

        if "mi" in requested:
            b = blobs.get(smap["mi"])
            if b is None:
                missing.append(smap["mi"])
            else:
                with np.load(io.BytesIO(b)) as npz:
                    data.mi = {k: npz[k] for k in npz.files}

        if "4c" in requested:
            b = blobs.get(smap["4c"])
            if b is None:
                missing.append(smap["4c"])
            else:
                with np.load(io.BytesIO(b)) as npz:
                    data.fourc = np.asarray(npz["profiles_4c"], dtype=float)

        if "bins" in requested:
            b = blobs.get(smap["bins"])
            if b is None:
                missing.append(smap["bins"])
            else:
                with np.load(io.BytesIO(b)) as npz:
                    data.bins = np.asarray(npz["contacts"])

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

        if "dlc_raw" in requested:
            raw: Dict[str, np.ndarray] = {}
            for d in (donors or []):
                suf = smap.get(f"dlc_raw:{d}", "")
                b = blobs.get(suf)
                if b is None:
                    missing.append(suf or f"dlc_raw:{d}")
                    continue
                with np.load(io.BytesIO(b)) as npz:
                    raw[d] = npz["arr"]   # [n_cells x timepoints], per-cell DLC counts
            data.dlc_raw = raw

        data.missing = tuple(missing)
        if strict and missing:
            data.error = f"missing required file(s): {missing}"
        return data
    except Exception as e:  # noqa: BLE001
        data.error = f"{type(e).__name__}: {e}"
        return data


def load_simulation(uid, batch_dir, filament, donors=None, what=None, strict=True) -> SimulationData:
    """Load one sim's `what` (subset of {dlc,ecdf,stats,dloops}; all four if None)
    from its <uid>/ dir under batch_dir."""
    requested = set(what) if what is not None else {"dlc", "ecdf", "stats", "dloops"}
    sim_dir = os.path.join(str(batch_dir), str(uid))
    smap = _resource_suffix_map(filament, donors, requested)
    try:
        blobs = _blobs_from_dir(sim_dir, list(smap.values()))
    except Exception as e:  # noqa: BLE001
        d = SimulationData(uid=uid)
        d.error = f"{type(e).__name__}: {e}"
        return d
    return _parse_blobs(uid, blobs, smap, requested, donors, strict)


def scan_batch_dir(batch_dir) -> Tuple[str, str, List[str]]:
    """Single (non-merged) extracted batch: locate parameters_space.tsv, the yaml
    config, and the <uid>/ sim dirs."""
    params_path = yaml_path = None
    avail: List[str] = []
    with os.scandir(batch_dir) as it:
        for e in it:
            if e.is_file():
                if e.name == "parameters_space.tsv":
                    params_path = e.path
                elif e.name.endswith(".yaml") and yaml_path is None:
                    yaml_path = e.path
            elif e.is_dir() and re.fullmatch(r"[0-9a-f]+", e.name):
                avail.append(e.name)
    if not params_path:
        raise FileNotFoundError(f"No parameters_space.tsv in {batch_dir}")
    if not yaml_path:
        raise FileNotFoundError(f"No .yaml config in {batch_dir}")
    return params_path, yaml_path, avail
