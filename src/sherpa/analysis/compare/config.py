"""Every knob of the batch comparison, in one place -- the analogue of
analysis/pipeline/config.py for the cross-batch module.

Only ONE number is exposed on the CLI, `p_point`, because it is a genuine question and not a
knob: "how deep into the ranking do we look?". Everything else has a defensible value written
down here with the reason it has it, so a published comparison cannot be silently changed by a
flag. The p-sweep supplementary exists precisely so the reader can see the conclusion does not
hang on the value chosen.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence


@dataclass(frozen=True)
class CompareConfig:
    """One frozen config, built once from the CLI, threaded through load / metrics / figures."""
    batch_dirs: Sequence[Path]              # analysed batches, IN CHAIN ORDER (batch 1, 2, 3, ...)
    output: Path                            # where the tables and figures land
    labels: Optional[Sequence[str]] = None  # display names; default: B1, B2, ... in chain order
    donor: Optional[str] = None             # default: the first donor of each batch's config.yaml

    p_point: float = 5.0
    # ^ THE question of this module, in percent: the top p% of each batch's own ranking, per
    #   observable. A percentage and not a count, because the batches do not have the same size
    #   (9 600 / 10 000 / 6 286 here): a fixed top-500 would compare the top 5.2% of one design
    #   with the top 8.0% of another and call the difference convergence.

    posterior_set: str = "all"
    # ^ Which acceptance set the entropy chain reads (posterior/accepted_<set>_<donor>.tsv).
    #   `all` is the conjunction of every observable -- the strictest set the pipeline writes,
    #   and the one whose shrinkage is the actual claim. Any tag the posterior stage wrote works.

    # --- the common entropy frame -------------------------------------------------
    n_bins: int = 12
    # ^ The parameter grids CHANGE from batch to batch (21 levels of r_on in X1, 15 in X2, 14 in
    #   X3), so an entropy normalised by each batch's own level count is not comparable across
    #   batches -- which is exactly what posterior/*.tsv's `norm_entropy` is. Everything here is
    #   re-measured on ONE fixed frame instead: n_bins equal-width bins over the union of every
    #   batch's support for that parameter (log10 first for the rate parameters, the scale they
    #   are sampled on). 12 is a compromise: enough resolution that a two-fold narrowing shows,
    #   coarse enough that the finest grid (21 levels) does not put most bins at one level.

    n_entropy_null: int = 400
    # ^ Re-draws building the finite-sample null each entropy is read against. The plug-in
    #   entropy is biased DOWN by ~(k-1)/2n, so a posterior of 107 sims scores lower than one of
    #   1 986 even when neither is constrained: without the null, this module would report the
    #   sample size as convergence. Every entropy here is divided by what the SAME n drawn from
    #   the reference design scores.

    n_pca_boot: int = 300
    # ^ Resamples behind the cross-batch PCA's EIGENVECTOR stability (metrics._vector_stability).
    #   Separate from n_entropy_null above, which the PCA reuses for its eigenVALUE null, because
    #   the two answer different questions: the null asks what an unconstrained ensemble of this
    #   size scores, the bootstrap asks whether a direction's loadings are determined at all.
    #   Matches sensitivity.sloppy_spectrum's default so the cross-batch spectrum and the
    #   single-batch one are not stabilised to different standards.

    min_accept: int = 30
    # ^ Below this many accepted sims no entropy is reported for that set (the same rule, and the
    #   same reason, as AnalysisConfig.min_accept_entropy): under ~2 draws per bin the statistic
    #   reflects which bins happened to be drawn, not the posterior's shape.

    seed: int = 42                          # nulls and swarm sub-sampling; reproducible

    # --- presentation --------------------------------------------------------------
    swarm_max_points: int = 350
    # ^ Points drawn per (observable, batch) column of a swarm. The top 5% of 10 000 sims is 500
    #   dots in a 1 cm column: past ~350 the extra ink adds no shape and only weight to the PDF.
    #   Sub-sampling is uniform, seeded, and recorded in compare_manifest.json -- every statistic
    #   drawn (median, quantile block) is computed on the FULL top-p%, never on the sample.

    def output_dir(self) -> Path:
        return Path(self.output)
