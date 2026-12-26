"""The settings of `sherpa compare`."""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class CompareConfig:
    calib_dirs: Sequence[Path]              # <batch>/calib-<name>, the first scan first
    output: Path
    labels: Sequence[str] | None = None  # default: B1, B2...
    donor: str | None = None             # default: the first one
    p_point: float = 5.0                    # best fits: this % of each batch
    posterior_set: str = "all"              # accepted sets to follow

    n_bins: int = 12                        # of an entropy, over the values tested by all the batches
    n_null: int = 400                       # random draws an entropy or a variance is compared to
    n_boot: int = 300                       # bootstraps of the principal directions
    min_accept: int = 30                    # fewer accepted sets: no entropy
    seed: int = 42
    swarm_max_points: int = 350             # points drawn per column; the statistics use them all
