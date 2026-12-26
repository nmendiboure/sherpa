"""The settings of `sherpa combine`."""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

COMBINE_PREFIX = "combine-"


@dataclass(frozen=True)
class CombineConfig:
    calib_dirs: Sequence[Path]              # <batch>/calib-<name>, one per construct
    name: str
    output_root: Path
    labels: Sequence[str] | None = None  # default: the filament of each batch
    min_common: int = 30                    # fewer parameter sets in common: refused
    top_n: int = 10                         # best sets of each construct drawn on all the others
    same_y: bool = False                    # there, one y scale per curve
    seed: int = 42

    @property
    def output(self) -> Path:
        return Path(self.output_root) / f"{COMBINE_PREFIX}{self.name}"
