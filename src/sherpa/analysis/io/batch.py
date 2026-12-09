from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yaml

import sherpa.analysis.io.loader as loader
import sherpa.utils as utils
from sherpa.utils import rename_legacy_params


def param_grids(df_params: pd.DataFrame) -> Dict[str, List[float]]:
    """{param: sorted distinct levels} for the parameters that ACTUALLY vary.

    The single source of truth for "what varies", delegating to
    utils.detect_changing_params -- which excludes uid / n_cells / capture_every
    AND the RNG seed (seed_zero). Use this everywhere instead of an inline
    ``ignore = {...}`` comprehension, so no sensitivity / ABC / Pareto step can
    ever mistake the seed for a tunable parameter.
    """
    return utils.detect_changing_params(df_params)


def changing_params(df_params: pd.DataFrame) -> List[str]:
    """Ordered names of the parameters that actually vary (see :func:`param_grids`)."""
    return list(param_grids(df_params))


def _relocate_sim_dirs(sim_dirs: Dict[str, str], batch_dir: Path) -> Dict[str, str]:
    """Follow a merged batch that was moved after `merge`.

    manifest.tsv stores absolute sim paths. When the merged dir and its source batches are moved
    together (e.g. into a parent folder), those paths die, and a non-strict load of a missing sim
    reads as an empty one -- no crash, just empty curves. So when the stored paths are gone, each
    is re-anchored on batch_dir through its path relative to the merged dir as it was at merge
    time (merge_report.json's output_dir). Raises if the sims are found neither way."""
    if not sim_dirs:
        return sim_dirs
    first = next(iter(sim_dirs.values()))
    if Path(first).is_dir():
        return sim_dirs
    report = batch_dir / "merge_report.json"
    old_out = None
    if report.is_file():
        with open(report, encoding="utf-8") as f:
            old_out = json.load(f).get("output_dir")
    if old_out and Path(old_out).resolve() != batch_dir:
        moved = {u: os.path.normpath(batch_dir / os.path.relpath(p, old_out))
                 for u, p in sim_dirs.items()}
        if Path(next(iter(moved.values()))).is_dir():
            missing = [u for u, p in moved.items() if not Path(p).is_dir()]
            if missing:
                raise FileNotFoundError(
                    f"{batch_dir}: the batch was moved from {old_out}; {len(missing)} of "
                    f"{len(moved)} sims are missing at the new place (first: {moved[missing[0]]})")
            print(f"[ANA] :: [INFO ] : batch moved from {old_out}; sim paths re-anchored on {batch_dir}")
            return moved
    raise FileNotFoundError(
        f"{batch_dir}/manifest.tsv points at {first}, which does not exist, and the sims are not "
        f"found relative to the merged dir either. Move the source batches back, or re-run merge.")


def resolve_sim_dirs(batch_dir) -> Tuple[Dict[str, str], pd.DataFrame, str, List[str], int, int]:
    """Return (sim_dirs{uid->dir}, df_params, filament, donors, n_cells, n_timepoints)."""
    batch_dir = Path(batch_dir).expanduser().resolve()
    manifest = batch_dir / "manifest.tsv"
    if manifest.is_file():
        man = rename_legacy_params(pd.read_csv(manifest, sep="\t", dtype={"uid": str}))
        sim_dirs = {r.uid: str(r.sim_path) for r in man.itertuples(index=False)
                    if isinstance(r.sim_path, str)}
        sim_dirs = _relocate_sim_dirs(sim_dirs, batch_dir)
        df_params = rename_legacy_params(pd.read_csv(batch_dir / "completed_datasets.tsv", sep="\t", dtype={"uid": str}))
        cfg_path = batch_dir / "config.yaml"
    else:
        params_path, yaml_path, avail = loader.scan_batch_dir(batch_dir)
        sim_dirs = {u: str(batch_dir / u) for u in avail}
        df_params = rename_legacy_params(pd.read_csv(params_path, sep="\t", dtype={"uid": str}))
        cfg_path = Path(yaml_path)

    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    filament = cfg["filament"]["name"]
    donors = [d["name"] for d in cfg.get("donors", [])]
    n_cells = int(df_params["n_cells"].iloc[0]) if ("n_cells" in df_params.columns and len(df_params)) else 0
    n_tp = int(df_params["n_timepoints"].iloc[0]) if ("n_timepoints" in df_params.columns and len(df_params)) else 0
    return sim_dirs, df_params, filament, donors, n_cells, n_tp
