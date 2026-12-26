"""Read back what `sherpa calibrate` wrote, for compare and combine. Nothing is scored again."""

import dataclasses
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Sequence

import pandas as pd

from sherpa.analysis.io.batch import read_design
from sherpa.analysis.observables import OBSERVABLES
from sherpa.analysis.pipeline.orchestrator import MANIFEST
from sherpa.analysis.pipeline.record import RECORD, read_record
from sherpa.parameters import changing_params
from sherpa.records.config import read_config


@dataclass(frozen=True)
class Calibration:
    folder: Path                        # <batch>/calib-<name>
    label: str                          # its name in the figures
    batch: Path
    donor: str
    observables: list[str]
    scores: pd.DataFrame                # uid, d_<observable>
    thresholds: dict[str, float]        # per observable
    n_measures: dict[str, int]          # per observable
    design: pd.DataFrame                # the parameters of the simulations scored
    config: dict                        # config.yaml of the batch
    record: dict                        # calibration.yaml

    @property
    def settings(self) -> dict:
        return self.record["settings"]

    @cached_property
    def changing(self) -> list[str]:
        return changing_params(self.design)


def read_calibration(folder, donor: str | None = None) -> Calibration:
    """donor: the first one of the batch by default."""
    folder = Path(folder).expanduser().resolve()
    record = read_record(folder)
    manifest = folder / MANIFEST
    stages = json.loads(manifest.read_text(encoding="utf-8"))["stages"] if manifest.is_file() else []
    jointfit = next((s for s in stages if s["name"] == "jointfit"), None)
    if not record or jointfit is None:
        raise FileNotFoundError(f"{folder}: not a complete calibration ({RECORD}, or the stage jointfit, is "
                                f"missing): run `sherpa calibrate` first")
    if "crosslinker" not in record["settings"]:
        raise ValueError(f"{folder} was made by an older sherpa: run `sherpa calibrate` again")
    batch = Path(record["batch_dir"])
    if not batch.is_dir():              # the batch was moved, with its calibrations
        batch = folder.parent
    config = read_config(batch)
    donor = donor or config["donors"][0]["name"]
    table = folder / "jointfit" / f"pareto_{donor}.tsv"
    if not table.is_file():
        raise FileNotFoundError(f"{table}: not found. Donors of this batch: "
                                f"{', '.join(d['name'] for d in config['donors'])}")
    observables = [o for o in OBSERVABLES if f"accept_{o}" in jointfit]
    scores = pd.read_csv(table, sep="\t", dtype={"uid": str})[["uid", *(f"d_{o}" for o in observables)]]
    design = read_design(batch)
    return Calibration(folder=folder, label="", batch=batch, donor=donor, observables=observables, scores=scores,
                       thresholds={o: jointfit[f"accept_{o}"] for o in observables},
                       n_measures={o: jointfit[f"dof_{o}"] for o in observables},
                       design=design[design["uid"].isin(scores["uid"])].reset_index(drop=True),
                       config=config, record=record)


def with_labels(calibrations: Sequence[Calibration], labels: Sequence[str]) -> list[Calibration]:
    if len(labels) != len(calibrations):
        raise ValueError(f"--labels: {len(labels)} names for {len(calibrations)} calibrations")
    if len(set(labels)) != len(labels):
        raise ValueError(f"the calibrations need different names, not {', '.join(labels)}: give --labels")
    return [dataclasses.replace(c, label=label) for c, label in zip(calibrations, labels)]
