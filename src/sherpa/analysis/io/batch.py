"""Read a batch: its parameter table, its yaml, and where each simulation is."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yaml

import sherpa.analysis.io.loader as loader
import sherpa.design as design
from sherpa.design import code_categories


def param_grids(df_params: pd.DataFrame) -> Dict[str, List[float]]:
    """{param: sorted distinct levels} for the parameters that ACTUALLY vary.

    The single source of truth for "what varies", delegating to
    design.detect_changing_params -- which excludes uid / n_cells / capture_every
    AND the RNG seed (seed_zero). Use this everywhere instead of an inline
    ``ignore = {...}`` comprehension, so no sensitivity / ABC / Pareto step can
    ever mistake the seed for a tunable parameter.
    """
    return design.detect_changing_params(df_params)


def changing_params(df_params: pd.DataFrame) -> List[str]:
    """Ordered names of the parameters that actually vary (see :func:`param_grids`)."""
    return list(param_grids(df_params))


def _merged_sim_dirs(batch_dir: Path) -> Dict[str, str]:
    """{uid: its folder} of a merged batch. manifest.tsv gives each one relative to it, so the
    merged batch and its sources can move together."""
    manifest = pd.read_csv(batch_dir / "manifest.tsv", sep="\t", dtype={"uid": str})
    sim_dirs = {uid: os.path.normpath(batch_dir / path)
                for uid, path in zip(manifest["uid"], manifest["sim_path"])}
    missing = [path for path in sim_dirs.values() if not os.path.isdir(path)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of the {len(sim_dirs)} simulations of {batch_dir} are not where "
            f"manifest.tsv says (first: {missing[0]}). Still archived? `sherpa extract`. "
            f"Moved? `sherpa merge` again.")
    return sim_dirs


def resolve_sim_dirs(batch_dir) -> Tuple[Dict[str, str], pd.DataFrame, str, List[str], int, int]:
    """Return (sim_dirs{uid->dir}, df_params, filament, donors, n_cells, n_timepoints)."""
    batch_dir = Path(batch_dir).expanduser().resolve()
    if (batch_dir / "manifest.tsv").is_file():
        sim_dirs = _merged_sim_dirs(batch_dir)
        df_params = code_categories(pd.read_csv(batch_dir / "completed_datasets.tsv", sep="\t", dtype={"uid": str}))
        cfg_path = batch_dir / "config.yaml"
    else:
        params_path, yaml_path, avail = loader.scan_batch_dir(batch_dir)
        sim_dirs = {u: str(batch_dir / u) for u in avail}
        df_params = code_categories(pd.read_csv(params_path, sep="\t", dtype={"uid": str}))
        cfg_path = Path(yaml_path)

    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    filament = cfg["filament"]["name"]
    donors = [d["name"] for d in cfg.get("donors", [])]
    n_cells = int(df_params["n_cells"].iloc[0]) if ("n_cells" in df_params.columns and len(df_params)) else 0
    n_tp = int(df_params["n_timepoints"].iloc[0]) if ("n_timepoints" in df_params.columns and len(df_params)) else 0
    return sim_dirs, df_params, filament, donors, n_cells, n_tp
