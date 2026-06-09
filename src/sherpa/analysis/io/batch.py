"""Resolve a batch (merged dir with manifest.tsv, or a single extracted batch) to
per-sim dirs + the metadata every reduce needs. One place so stats/ecdf/distances
stop duplicating the manifest-vs-scan branch."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yaml

import sherpa.analysis.io.loader as loader
import sherpa.utils as utils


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


def resolve_sim_dirs(batch_dir) -> Tuple[Dict[str, str], pd.DataFrame, str, List[str], int, int]:
    """Return (sim_dirs{uid->dir}, df_params, filament, donors, n_cells, n_timepoints)."""
    batch_dir = Path(batch_dir).expanduser().resolve()
    manifest = batch_dir / "manifest.tsv"
    if manifest.is_file():
        man = pd.read_csv(manifest, sep="\t", dtype={"uid": str})
        sim_dirs = {r.uid: str(r.sim_path) for r in man.itertuples(index=False)
                    if isinstance(r.sim_path, str)}
        df_params = pd.read_csv(batch_dir / "completed_datasets.tsv", sep="\t", dtype={"uid": str})
        cfg_path = batch_dir / "config.yaml"
    else:
        params_path, yaml_path, avail = loader.scan_batch_dir(batch_dir)
        sim_dirs = {u: str(batch_dir / u) for u in avail}
        df_params = pd.read_csv(params_path, sep="\t", dtype={"uid": str})
        cfg_path = Path(yaml_path)

    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    filament = cfg["filament"]["name"]
    donors = [d["name"] for d in cfg.get("donors", [])]
    n_cells = int(df_params["n_cells"].iloc[0]) if ("n_cells" in df_params.columns and len(df_params)) else 0
    n_tp = int(df_params["n_timepoints"].iloc[0]) if ("n_timepoints" in df_params.columns and len(df_params)) else 0
    return sim_dirs, df_params, filament, donors, n_cells, n_tp
