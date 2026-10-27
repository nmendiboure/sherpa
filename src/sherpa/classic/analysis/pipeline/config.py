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


CALIB_PREFIX = "calib-"
IMPORTANCE_DIR = "importance"
DLC_SMOOTHING_K = 20     # default half-width of the DLC smoothing (calibrate --dlc-smoothing-k)


@dataclass(frozen=True)
class AnalysisConfig:
    """One frozen config object, built once from the CLI, threaded through every stage.

    Two kinds of analysis share it, told apart by `calib_name`:
      - None   -> the IMPORTANCE analysis: what the parameters do to the model's own outputs, no
                  experiment involved. One per batch, in <root>/importance/.
      - a name -> one CALIBRATION against one set of experiments, in <root>/calib-<name>/. A batch
                  carries as many as there are data sets to fit (DLC_JS, DLC_DLE_AP-4C_AD404...).
    """
    batch_dir: Path
    calib_name: Optional[str] = None        # None = importance; else the calibration's name
    exp_dlc: Optional[Path] = None          # WT DLC curve (cols: time_hour/time_frac/mean/sd)
    exp_dle: Optional[Path] = None          # WT DLE curve (same cols)
    use_sem: bool = False                   # score/plot WT curves with sd/sqrt(n) where the file has n > 1
    exp_4c_2h: Optional[Path] = None        # donorless 4C profile at 2 h (cols: chr/chr_bins/genome_bins/<freq>)
    exp_4c_4h: Optional[Path] = None        # donorless 4C profile at 4 h (same cols)
    output_root: Optional[Path] = None      # default: <batch_dir>; holds importance/ and calib-*/
    donors: Optional[Sequence[str]] = None  # default: all donors in the batch config (LYS2 today)

    # --- reproducibility ---
    seed: int = 42                          # master seed; each stage uses seed + its index
    n_threads: int = 8                      # worker processes; <=1 => fully serial & PyCharm-debuggable
    explain: bool = False                   # importance stage: also write SHAP + 2-way PDP deep-dives (slower)

    # --- scoring ---
    max_weight_ratio: float = 4.0
    # ^ The one scoring knob: no timepoint may weigh more than 4x another in its curve's chi^2
    #   (score.sigma clips sigma to [median/4^0.25, median*4^0.25]). Unbanded, the tiny error bar
    #   on the WT DLE 2h point would swamp the whole curve fit -- the replicate counts (n=2..17)
    #   just don't support that. 1 = plain Euclidean (all timepoints equal); higher = closer to
    #   raw 1/sd^2. Also subsumes the old sd floor: a reported zero lands on median/4^0.25, not 0.

    accept_quantile: float = 0.95
    # ^ A sim is accepted below the q95 of chi2_{n_timepoints}: what a correct model would score.
    #   Analytic, so the threshold depends on the experiment alone, never on the batch.

    allowed_xc: Optional[Sequence[int]] = (500,)
    # ^ Crosslinker densities the DLC argmin may pick. Can only SUBSET what aggregation stored
    #   (250/500/1000/2000 since detection is Poisson, 1 - exp(-bp/xc)). One value by default:
    #   the density is a property of the protocol, so it is shared by every theta and construct,
    #   not fitted per sim. (~1 crosslink / 500 bp; Oh 2009, Piazza 2019.)

    k_smoothing: Optional[int] = None
    # ^ DLC only: moving-average half-width on the SIMULATED curve before scoring (score._smooth;
    #   0 = the raw curve). Denoises the stochastic curve; depends only on the curve, so the score
    #   stays batch-independent. None = the value the calibration folder recorded, else
    #   DLC_SMOOTHING_K: orchestrator.resolve_calibration settles it before any stage reads it.

    # --- 4c scoring (per-chromosome contact split at 2 h / 4 h) ---
    fourc_cv: float = 0.25
    # ^ Assumed relative error on the experimental per-chromosome fractions (no replicate SD ships
    #   with the pooled 4C profile). sigma scales with each chromosome's own magnitude, so a
    #   chromosome the model can't reach (e.g. the strain-specific chr15 hotspot) contributes a
    #   bounded residual instead of swamping the chi^2. Swap for a per-bin SEM if one ever ships.

    fourc_floor_frac: float = 0.05
    # ^ Absolute floor (frac of the median non-zero exp fraction) so a near-empty chromosome can't
    #   blow up the ratio -- a no-op on every real chromosome. 4C needs no max_weight_ratio since
    #   its sigma is already self-scaling per chromosome.

    fourc_donor_neighbours: int = 3
    # ^ Donor bin -> mean of this many neighbours each side (same chromosome), so the sim's
    #   ectopic donor peak and the experiment's masked-out donor region cancel the same way and
    #   the comparison stays donorless-vs-donorless.

    trust_cv_r2: float = 0.5
    # ^ Sensitivity: a forest explaining < 50% of a target's variance cannot rank its drivers, so
    #   its importances are hatched rather than reported.

    # --- level screen (jointfit): which LEVELS to keep, which parameter to fix ---
    screen_keep_frac: float = 0.75
    # ^ A level is kept when its acceptance rate is >= this fraction of the best level's rate.
    #   The posterior's constrained/rf_importance say a parameter matters but not WHERE to cut --
    #   on X1300M r_off1's posterior interval was 0.95x the prior's width ("no information") while
    #   its best level still accepted 2.3x more often than its worst. Per-level rate catches that.
    #   0.75 keeps the shoulder of a peak and drops the tail; 1.0 keeps only the argmax (follows
    #   binomial noise), 0.5 keeps nearly everything on a shallow profile.

    screen_smooth_levels: int = 3
    # ^ Centred rolling window (in levels) applied to the rate before the keep rule. A rate read
    #   on ~750 sims has a binomial SE of ~0.017, so an unsmoothed argmax is decided by whichever
    #   level happened to win. 3 is the smallest window that survives one noisy level.

    screen_min_per_level: int = 30
    # ^ Below this many sims at a level the rate is still written, but the parameter's flag
    #   becomes 'too_thin' instead of a verdict. Same spirit as min_accept_entropy.

    screen_flat_p: float = 0.05
    # ^ 'flat' (candidate for being fixed) requires BOTH tests to fail to reject homogeneity:
    #   chi^2 on (level x accepted) AND Kruskal-Wallis on the composite rank -- they ask different
    #   questions. On X1300M r_jump2 was flat on the acceptance test alone (p=0.34) yet carried 37%
    #   of the 4C-4h score variance; fixing it on that one test would have been the expensive
    #   mistake of that campaign.

    screen_passes: int = 2
    # ^ Pass 1 reads each parameter over the whole design; pass 2 re-reads it inside the box pass 1
    #   kept. A marginal profile averages over every other parameter and smears a ridge -- on
    #   X1300M the r_dext optimum shifts with joint_l_min, and only pass 2 shows it. 1 disables it.

    screen_cond_top_k: int = 5
    # ^ Pass 2 conditions on this many parameters -- the ones with the most contrast in pass 1,
    #   never the parameter being read (leave-one-out). Conditioning on all of them looks right and
    #   isn't: on X1300M the full 13-parameter box keeps ~1% of the design (24 sims/level), so the
    #   profile measures the draw, not the model. 5 keeps ~800 sims, about what 18k sims can afford.

    # --- identifiability (posterior) ---
    min_accept_entropy: int = 30
    # ^ Below this, no entropy is written: with under ~2 draws per prior level the statistic
    #   reflects which levels happened to be drawn, not the posterior's shape.

    n_entropy_null: int = 400   # re-draws building the finite-sample null each entropy is read against

    # --- noisefloor (diagnostic: gates nothing) ---
    reroll_quantile: float = 0.95   # Delta = the q05..q95 span of a fixed theta's re-scores
    nf_top_k: int = 20              # the fits asked "are you tied?"; Delta is their median width
    nf_n_boot: int = 500            # re-scores per fit

    # --- presentation ---
    top_n: int = 20   # best fits drawn in the fit overlay + per-sim grid

    # The joint-fit "compatible with both" region is the CALIBRATED joint chi^2 threshold
    # (score.accept_joint at accept_quantile), not a tunable ball: no knob to set here.

    rf: RFConfig = field(default_factory=RFConfig)

    # --- derived helpers (no new knobs) ---
    def root(self) -> Path:
        """Where the analyses of this batch live: the batch dir itself unless -o says otherwise."""
        return Path(self.output_root) if self.output_root else Path(self.batch_dir)

    def output(self) -> Path:
        """This analysis' own folder: <root>/importance or <root>/calib-<name>."""
        if self.calib_name is None:
            return self.root() / IMPORTANCE_DIR
        return self.root() / f"{CALIB_PREFIX}{self.calib_name}"

    def is_calibration(self) -> bool:
        return self.calib_name is not None

    def experiments(self) -> dict:
        """tag -> path of every experiment given, in the fixed order dlc, dle, 4c2h, 4c4h."""
        return {t: p for t, p in (("dlc", self.exp_dlc), ("dle", self.exp_dle),
                                  ("4c2h", self.exp_4c_2h), ("4c4h", self.exp_4c_4h)) if p}

    def scoring_settings(self) -> dict:
        """Every setting that changes a score or an acceptance. Together with the experiments' own
        content this IS a calibration: two runs that agree on both produce the same numbers, so a
        calibration folder records them (calibration.yaml) and refuses to be reused for others."""
        return {"use_sem": bool(self.use_sem), "max_weight_ratio": float(self.max_weight_ratio),
                "accept_quantile": float(self.accept_quantile),
                "allowed_xc": [int(x) for x in self.allowed_xc] if self.allowed_xc else None,
                "k_smoothing": int(self.k_smoothing), "fourc_cv": float(self.fourc_cv),
                "fourc_floor_frac": float(self.fourc_floor_frac),
                "fourc_donor_neighbours": int(self.fourc_donor_neighbours),
                "donors": list(self.donors) if self.donors else None}

    def stage_seed(self, stage_name: str) -> int:
        """Per-stage seed, keyed on the stage NAME and not its position in the run: with an index,
        `--stages noisefloor` and `--stages all` gave the same stage two different seeds."""
        import zlib
        return int(self.seed) + int(zlib.crc32(str(stage_name).encode()) % 100_000)

    def rf_n_jobs(self) -> int:
        """Force single-process forests when the run is serial, so `-t 1` is genuinely
        steppable in PyCharm/pydev (sklearn's n_jobs is a second parallel axis that would
        otherwise fork-join under the debugger). Mirrors how KFold(shuffle=True) is baked in."""
        return 1 if int(self.n_threads) <= 1 else int(self.n_threads)
