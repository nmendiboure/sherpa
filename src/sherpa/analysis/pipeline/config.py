"""The single home for every analysis knob -- the analogue of the run/ dataset dict.

If a number or a choice exists anywhere in the analysis pipeline, it lives HERE, with the
one-line reason it has that value. Nothing downstream reads a magic constant from anywhere
else. No analysis knob is exposed on the CLI (only -b / -s / --dlc / --dle / -t), so a
published result can never be silently changed by a flag. This is what makes the pipeline
defensible: there is exactly one place to point at when someone asks "why this value?".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence


@dataclass(frozen=True)
class RFConfig:
    """The ONE random-forest recipe, shared by every stage that fits a forest (the
    per-observable importance in S1, the dose-response emulator in S5). One recipe ->
    no silently-diverging copies (the bug the old per-module forests kept re-introducing)."""
    n_estimators: int = 300        # enough trees for stable permutation importance; cost is fine offline
    min_samples_leaf: int = 5      # mild smoothing; avoids leaves of 1 sim on a 10k design
    max_features: str = "log2"     # decorrelates trees on ~10-15 parameters
    random_state: int = 42         # reproducible forests everywhere


@dataclass(frozen=True)
class AnalysisConfig:
    """One frozen config object, built once from the CLI, threaded through every stage."""
    batch_dir: Path
    exp_dlc: Optional[Path] = None          # WT DLC curve (cols: time_hour/time_frac/mean/sd)
    exp_dle: Optional[Path] = None          # WT DLE curve (same cols)
    output_root: Optional[Path] = None      # default: <batch_dir>/analysis
    donors: Optional[Sequence[str]] = None  # default: all donors in the batch config (LYS2 today)

    # --- reproducibility ---
    seed: int = 42                          # master seed; each stage uses seed + its index
    n_threads: int = 8                      # worker processes; <=1 => fully serial & PyCharm-debuggable
    explain: bool = False                   # behaviour stage: also write SHAP + 2-way PDP deep-dives (slower)

    # --- the few surviving numbers, each justified in one sentence ---
    sd_floor_frac: float = 0.4
    # ^ DLC chi^2 only: the experimental sd is never allowed below 5% of that curve's own peak,
    #   so a near-zero reported sd cannot make chi^2 explode. Data-adaptive (scales with the curve)
    #   and batch-independent (depends only on the fixed WT curve, not on the sampled sims).

    noise_quantile: float = 0.95
    # ^ The noise floor is the 95th percentile of the replicate distance distribution:
    #   "a distance indistinguishable from replicate stochastic noise". 95% is the standard
    #   one-sided convention; it replaces the arbitrary top-5% acceptance, tied to the simulator.

    trust_cv_r2: float = 0.5
    # ^ In per-observable sensitivity (S1): a forest that explains < 50% of a metric's variance
    #   (cross-validated R^2 < 0.5) cannot be trusted to rank that metric's drivers, so its
    #   importances are greyed out rather than reported. Half-the-variance is the honest line.

    # --- calibrate stage: DLC scoring (DLE is intentionally knob-free -> Wasserstein only) ---
    allowed_xc: Optional[Sequence[int]] = (250, 500,)
    # ^ restrict which crosslinker densities the DLC argmin may pick, intersected with whatever
    #   the aggregation baked into the npz (can only SUBSET, never add -> re-aggregate to add one).
    #   None => use every stored xc. e.g. (400, 500, 600) pins the density to the literature band
    #   (~1 crosslink / 500 bp; Oh 2009, Piazza 2019) without re-aggregating the batch.

    k_smoothing: int = 20
    # ^ DLC chi^2 only: moving-average half-width applied to the SIMULATED curve before scoring
    #   (each point = mean of itself and its k neighbours per side; the window shrinks at the ends).
    #   Denoises the stochastic sim curve so per-timepoint noise doesn't inflate chi^2. k=0 = off.
    #   Fixed & batch-independent (depends only on the curve). The noise floor uses the SAME k, so
    #   the scores and the floor stay on one scale.

    # --- presentation (cosmetic: moves figures, never a score) ---
    top_n: int = 20
    # ^ number of best fits drawn in the calibrate overlay + per-sim grid (DLC and DLE both).

    # --- noise floor sampling (the floor VALUE is set by noise_quantile above) ---
    nf_top_k: int = 100 # best fits per objective that are bootstrapped to estimate the floor
    nf_n_boot: int = 500   # replicate re-rolls per fit; higher = smoother floor at linear cost

    # --- 'good simulations' region (presentation: a ball around a perfect joint fit) ---
    good_radius: float = 1.44
    # ^ a sim is "good" if its Euclidean distance to a perfect joint fit, in noise-floor units
    #   (sqrt((d_dlc/floor_dlc)^2 + (d_dle/floor_dle)^2)), is <= this. Good on BOTH without needing
    #   to be within the noise; illustrative only -- the noise-floor box stays the acceptance. r=2
    #   admits ~2x the noise on one experiment if perfect on the other; r >= sqrt(2) keeps the box inside.

    rf: RFConfig = field(default_factory=RFConfig)

    # --- derived helpers (no new knobs) ---
    def output(self) -> Path:
        return Path(self.output_root) if self.output_root else (Path(self.batch_dir) / "analysis")

    def stage_seed(self, stage_index: int) -> int:
        """Per-stage seed derived from the master seed, so stages are independent yet reproducible."""
        return int(self.seed) + int(stage_index)

    def rf_n_jobs(self) -> int:
        """Force single-process forests when the run is serial, so `-t 1` is genuinely
        steppable in PyCharm/pydev (sklearn's n_jobs is a second parallel axis that would
        otherwise fork-join under the debugger). Mirrors how KFold(shuffle=True) is baked in."""
        return 1 if int(self.n_threads) <= 1 else int(self.n_threads)
