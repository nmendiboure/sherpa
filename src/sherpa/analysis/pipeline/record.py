"""calibration.yaml: the experiments and the settings of a calibration. A folder calib-<name> holds the
results of those only: working on it again with others is refused, unless --recompute."""

import dataclasses
import hashlib
from pathlib import Path

import yaml

from sherpa.analysis.observables import log
from sherpa.analysis.pipeline.config import AnalysisConfig

RECORD = "calibration.yaml"


def read_record(folder: Path) -> dict:
    """{} for a new calibration."""
    path = folder / RECORD
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}


def make_record(cfg: AnalysisConfig) -> dict:
    return {"name": cfg.calib_name, "batch_dir": str(Path(cfg.batch_dir).resolve()),
            "experiments": {o: {"path": str(Path(path).resolve()), "sha256": _sha256(path)}
                            for o, path in cfg.experiments.items()},
            "settings": cfg.scoring_settings()}


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def complete(cfg: AnalysisConfig, record: dict) -> AnalysisConfig:
    """Take from the record what the command line does not give: the experiments (with --sem), and
    --smoothing-dlc."""
    settings = record.get("settings", {})
    if cfg.smoothing_dlc is None:
        cfg = dataclasses.replace(cfg, smoothing_dlc=float(settings.get("smoothing_dlc", 0)))
    if not cfg.experiments:
        if not record:
            raise ValueError(f"new calibration '{cfg.calib_name}': give --dlc, --dle, --4c2h or --4c4h")
        paths = {o: e["path"] for o, e in record["experiments"].items()}
        cfg = dataclasses.replace(cfg, experiments=paths, use_sem=cfg.use_sem or settings["use_sem"])
        log("INFO", cfg.calib_name, f"experiments of {cfg.output / RECORD}: {', '.join(paths)}")
    for path in cfg.experiments.values():
        if not Path(path).is_file():
            raise FileNotFoundError(f"calibration '{cfg.calib_name}': {path} not found")
    return cfg


def changes(old: dict, new: dict) -> list[str]:
    """What differs. An experiment is compared by its content: its file may have moved."""
    before, now = old["experiments"], new["experiments"]
    out = [f"{o}: {before[o]['path'] if o in before else 'none'} -> {now[o]['path'] if o in now else 'none'}"
           for o in dict.fromkeys([*before, *now])
           if before.get(o, {}).get("sha256") != now.get(o, {}).get("sha256")]
    before, now = old["settings"], new["settings"]
    return out + [f"{k}: {before.get(k)} -> {now.get(k)}" for k in dict.fromkeys([*before, *now])
                  if before.get(k) != now.get(k)]
