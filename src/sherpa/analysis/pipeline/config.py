"""The settings of `sherpa importance` and `sherpa calibrate`."""

import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

CALIB_PREFIX = "calib-"
IMPORTANCE_DIR = "importance"


@dataclass(frozen=True)
class RFConfig:
    """The random forests."""
    n_estimators: int = 300
    min_samples_leaf: int = 5
    max_features: str = "log2"


@dataclass(frozen=True)
class AnalysisConfig:
    """An importance analysis (calib_name is None), or a calibration on some experiments."""
    batch_dir: Path
    calib_name: str | None = None
    experiments: Mapping[str, str] = field(default_factory=dict)    # observable -> measured data
    output_root: Path | None = None      # default: the batch
    n_workers: int = 1
    seed: int = 42

    # --- importance ---
    rf: RFConfig = field(default_factory=RFConfig)
    trust_cv_r2: float = 0.5                # below, a forest is not trusted to rank the parameters

    # --- score of a curve (score.py) ---
    use_sem: bool = False                   # standard error instead of the standard deviation
    smoothing_dlc: float | None = None   # s on each side. None: what the calibration recorded, else 0
    crosslinker: int = 500                  # bp per crosslink, which sets the DLC detected
    max_weight_ratio: float = 4.0           # no point of a curve weighs more than 4 times another

    # --- score of a 4C profile (fourc.py) ---
    fourc_cv: float = 0.25                  # relative error assumed on the share of a chromosome
    fourc_floor_frac: float = 0.05          # smallest error, as a fraction of the median share
    fourc_donor_neighbours: int = 3         # bins on each side that replace those of a donor

    # --- acceptance ---
    accept_quantile: float = 0.95

    # --- noisefloor ---
    nf_top_k: int = 20                      # best fits whose cells are drawn again...
    nf_n_boot: int = 500                    # ...this many times
    reroll_quantile: float = 0.95

    # --- which values of each parameter to keep (screen.py) ---
    screen_keep_frac: float = 0.75          # a value is kept above this fraction of the best acceptance rate
    screen_smoothing: int = 1               # of the rates, in values on each side
    screen_min_per_level: int = 30          # fewer simulations per value: no verdict
    screen_flat_p: float = 0.05             # a parameter is flat when no test falls below
    screen_cond_top_k: int = 5              # a 2nd pass reads each parameter among the values kept of these

    # --- posterior ---
    min_accept_entropy: int = 30            # fewer accepted sets: no posterior
    n_entropy_null: int = 400               # random draws an entropy is compared to

    # --- figures ---
    top_n: int = 20                         # best fits drawn

    @property
    def is_calibration(self) -> bool:
        return self.calib_name is not None

    @property
    def root(self) -> Path:
        return Path(self.output_root or self.batch_dir)

    @property
    def output(self) -> Path:
        return self.root / (f"{CALIB_PREFIX}{self.calib_name}" if self.is_calibration else IMPORTANCE_DIR)

    def scoring_settings(self) -> dict:
        """Every setting that changes a score or an acceptance: calibration.yaml records them."""
        return {"use_sem": self.use_sem, "smoothing_dlc": self.smoothing_dlc,
                "crosslinker": self.crosslinker, "max_weight_ratio": self.max_weight_ratio,
                "fourc_cv": self.fourc_cv, "fourc_floor_frac": self.fourc_floor_frac,
                "fourc_donor_neighbours": self.fourc_donor_neighbours,
                "accept_quantile": self.accept_quantile}

    def stage_seed(self, stage: str) -> int:
        """The same for a stage run alone or with the others."""
        return self.seed + zlib.crc32(stage.encode()) % 100_000
