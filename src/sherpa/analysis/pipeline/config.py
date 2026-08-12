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
    exp_4c_2h: Optional[Path] = None        # donorless 4C profile at 2 h (cols: chr/chr_bins/genome_bins/<freq>)
    exp_4c_4h: Optional[Path] = None        # donorless 4C profile at 4 h (same cols)
    output_root: Optional[Path] = None      # default: <batch_dir>/analysis
    donors: Optional[Sequence[str]] = None  # default: all donors in the batch config (LYS2 today)

    # --- reproducibility ---
    seed: int = 42                          # master seed; each stage uses seed + its index
    n_threads: int = 8                      # worker processes; <=1 => fully serial & PyCharm-debuggable
    explain: bool = False                   # behaviour stage: also write SHAP + 2-way PDP deep-dives (slower)

    # --- scoring ---
    max_weight_ratio: float = 4.0
    # ^ The one scoring knob: no timepoint may weigh more than 4x another in its curve's chi^2
    #   (score.sigma clips sigma to [median/4^0.25, median*4^0.25]). Unbanded, the WT DLE read
    #   with SEM gives 2 h 96.6% of the weight and 8 h 0.5% -- a 200:1 ratio that fits the first
    #   point, not the curve -- while on DLC the 4 h peak, the widest error bar and the point the
    #   biology is about, owns the least. The reported spread cannot support such ratios: it rests
    #   on a handful of replicates, and a different handful per timepoint (n = 2..17 along the WT
    #   DLC curve, read off the sd/sem ratio of the two files shipped in test_data/).
    #   4 keeps the differences the replicates can support and drops the rest; 1 would weigh every
    #   timepoint equally (plain Euclidean), a large value restores the raw 1/sd^2 weighting.
    #   It also subsumes the old sd floor -- a reported zero lands on median/4^0.25, not on 0.

    accept_quantile: float = 0.95
    # ^ A sim is accepted below the q95 of chi2_{n_timepoints}: what a correct model would score.
    #   Analytic, so the threshold depends on the experiment alone, never on the batch.

    allowed_xc: Optional[Sequence[int]] = (250, 500,)
    # ^ Crosslinker densities the DLC argmin may pick. Can only SUBSET what aggregation stored.
    #   (~1 crosslink / 500 bp; Oh 2009, Piazza 2019.)

    k_smoothing: int = 20
    # ^ DLC only: moving-average half-width on the SIMULATED curve before scoring. Denoises the
    #   stochastic curve; depends only on the curve, so the score stays batch-independent.

    # --- 4c scoring (per-chromosome contact split at 2 h / 4 h) ---
    fourc_cv: float = 0.25
    # ^ Assumed relative (inter-oligo) error on the experimental per-chromosome fractions -- no
    #   replicate SD is provided with the pooled 4C profile. sigma scales with each chromosome's
    #   own magnitude, so a chromosome the model empties (the strain-specific chr15 trans hotspot,
    #   which the model cannot produce) contributes a bounded ~ (1/cv)^2 residual instead of
    #   swamping the chi^2. If a per-bin SEM ever ships with the curves, this is what it replaces.

    fourc_floor_frac: float = 0.05
    # ^ Small absolute guard (frac of the median non-zero exp fraction) so a near-empty chromosome
    #   cannot blow up the ratio. A no-op on every real chromosome. 4C needs no max_weight_ratio:
    #   its sigma already scales with each chromosome's own magnitude, so the weights are bounded
    #   by construction -- max_weight_ratio is the curve-channel version of the same guarantee.

    fourc_donor_neighbours: int = 3
    # ^ Donor bin -> mean of this many neighbours each side (same chromosome). Neutralises the
    #   ectopic donor peak (sim) and the masked-to-zero donor region (experiment) identically, so
    #   the comparison is genuinely donorless-vs-donorless.

    trust_cv_r2: float = 0.5
    # ^ Sensitivity: a forest explaining < 50% of a target's variance cannot rank its drivers, so
    #   its importances are hatched rather than reported.

    # --- level screen (jointfit): which LEVELS to keep, which parameter to fix ---
    screen_keep_frac: float = 0.75
    # ^ A level is kept when its acceptance rate is >= this fraction of the best level's rate.
    #   This is the question the posterior cannot answer: `constrained` says whether a parameter
    #   is pinned and rf_importance says whether it moves the score, but neither says WHERE to
    #   cut. The posterior's post_q10..post_q90 looks like it does and does not: at a 24%
    #   acceptance rate the accepted sample resembles the prior, so on X1300M r_off1's posterior
    #   interval was 0.95x the prior's width -- "no information" -- while its best level accepted
    #   2.3x more often than its worst. The per-level rate normalises inside each level and is
    #   not diluted by how permissive the threshold is.
    #   0.75 keeps the shoulder of a peak and drops the tail. 1.0 would keep the argmax alone
    #   (i.e. follow the binomial noise); 0.5 keeps nearly everything on a shallow profile.

    screen_smooth_levels: int = 3
    # ^ Centred rolling window (in levels) applied to the rate before the keep rule. A rate read
    #   on ~750 sims has a binomial SE of ~0.017, so an unsmoothed argmax is decided by whichever
    #   level happened to win. 3 is the smallest window that survives one noisy level.

    screen_min_per_level: int = 30
    # ^ Below this many sims at a level the rate is still written, but the parameter's flag
    #   becomes 'too_thin' instead of a verdict. Same spirit as min_accept_entropy.

    screen_flat_p: float = 0.05
    # ^ 'flat' (i.e. a candidate for being fixed) requires BOTH tests to fail to reject
    #   homogeneity: chi^2 on (level x accepted) AND Kruskal-Wallis on the composite rank. Two
    #   tests because they ask different questions. On X1300M r_jump2 was flat in acceptance
    #   (p = 0.34, its channel accepts 93% of everything so the flag barely moves) while carrying
    #   37% of the 4C-4h score variance -- fixing it on the acceptance test alone would have been
    #   the one expensive mistake of that campaign.

    screen_passes: int = 2
    # ^ Pass 1 reads each parameter over the whole design. Pass 2 re-reads it inside the box that
    #   pass 1 kept. A marginal profile averages over every other parameter, which smears a ridge:
    #   on X1300M the r_dext optimum shifts with joint_l_min (~100 + 150*log10(r_dext/0.24)) and
    #   only the second pass shows it. 1 disables the conditional pass.

    screen_cond_top_k: int = 5
    # ^ Pass 2 conditions on this many parameters only -- the ones carrying the most contrast in
    #   pass 1 -- and never on the parameter being read (leave-one-out, so all of its own levels
    #   stay represented). Conditioning on ALL of them is the obvious thing and it is wrong: on
    #   X1300M the full 13-parameter box keeps ~1% of the design, i.e. 24 sims per level, and the
    #   profile then measures the draw rather than the model. 5 keeps ~800 sims, which is the most
    #   conditioning the design can pay for at 18k sims. Raise it only with a bigger batch.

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
    top_n: int = 20   # best fits drawn in the calibrate overlay + per-sim grid

    # The joint-fit "compatible with both" region is the CALIBRATED joint chi^2 threshold
    # (score.accept_joint at accept_quantile), not a tunable ball: no knob to set here.

    rf: RFConfig = field(default_factory=RFConfig)

    # --- derived helpers (no new knobs) ---
    def output(self) -> Path:
        return Path(self.output_root) if self.output_root else (Path(self.batch_dir) / "analysis")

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
