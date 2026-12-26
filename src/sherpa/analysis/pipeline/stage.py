"""What a stage is, and what every stage is given."""

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import pandas as pd

from sherpa.analysis.io.batch import Batch
from sherpa.analysis.io.loader import SimulationData, load_simulation
from sherpa.analysis.pipeline.config import AnalysisConfig
from sherpa.analysis.pipeline.scorer import Scorer
from sherpa.analysis.scale import UnitScale


@dataclass
class Context:
    """The batch and the measured data, read once by the orchestrator."""
    cfg: AnalysisConfig
    batch: Batch
    donors: list[str]
    out: Path                           # folder of the analysis
    recompute: bool = False
    scorer: Scorer | None = None      # calibration only

    @property
    def params(self) -> pd.DataFrame:
        return self.batch.params

    @cached_property
    def changing(self) -> list[str]:
        return self.batch.changing

    @cached_property
    def scale(self) -> UnitScale:
        return UnitScale(self.changing, self.params)

    def stage_dir(self, name: str) -> Path:
        folder = self.out / name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def read_table(self, path: str) -> pd.DataFrame:
        """A table written by a former stage."""
        return pd.read_csv(self.out / path, sep="\t", dtype={"uid": str})

    def load(self, uid: str, what: list[str]) -> SimulationData:
        return load_simulation(self.batch.folders[uid], self.batch.filament, self.donors, what)


@dataclass
class StageResult:
    summary: str                                    # printed
    metrics: dict = field(default_factory=dict)     # written in run_manifest.json


class Stage:
    """A stage reads what the former ones wrote and writes its own files. It is skipped when a file of
    `requires` is missing, or when all those of `produces` exist."""
    name: str

    def requires(self, ctx: Context) -> list[str]:
        return []

    def produces(self, ctx: Context) -> list[str]:
        return []

    def run(self, ctx: Context) -> StageResult:
        raise NotImplementedError
