"""The settings of `sherpa combine`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

COMBINE_PREFIX = "combine-"


@dataclass(frozen=True)
class CombineConfig:
    """One frozen config, built once from the CLI, threaded through load / report / figures."""
    calib_dirs: Sequence[Path]              # calibration folders <batch>/calib-<name>, one per construct
    name: str                               # -> <output_root>/combine-<name>/
    output_root: Path
    labels: Optional[Sequence[str]] = None  # construct labels; default: each batch's filament name

    min_common: int = 30
    # ^ Below this many theta simulated in EVERY batch, the combination is refused. The joint
    #   acceptance and the posterior are read on the common theta only, and under ~30 there is no
    #   posterior to read (the same floor as AnalysisConfig.min_accept_entropy). Few common theta
    #   almost always means the batches were not drawn from one design (another seed_zero, other
    #   grids or fixed values): the fix is to run them from one `parameters` block, not to lower this.

    top_n: int = 10       # per construct, its best theta drawn on every construct (top_by_construct/)
    same_y: bool = False  # top_by_construct/: one y scale per observable across constructs
    seed: int = 42        # entropy nulls; reproducible

    def output(self) -> Path:
        return Path(self.output_root) / f"{COMBINE_PREFIX}{self.name}"
