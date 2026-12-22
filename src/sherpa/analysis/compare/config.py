"""The settings of `sherpa compare`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence


@dataclass(frozen=True)
class CompareConfig:
    """One frozen config, built once from the CLI, threaded through load / metrics / figures."""
    calib_dirs: Sequence[Path]              # calibration folders <batch>/calib-<name>, IN CHAIN ORDER
    output: Path                            # where the tables and figures land
    labels: Optional[Sequence[str]] = None  # display names; default: B1, B2, ... in chain order
    donor: Optional[str] = None             # default: the first donor of each batch's config.yaml
    pca_space: str = "auto"
    # ^ Which parameter space the joint figures (PCA / sloppy spectrum, loadings, stiff plane) are
    #   read on. A covariance cannot be read across batches on a parameter one of them froze, so
    #   something has to give, and which is right depends on HOW the chain froze:
    #     shared    one space for the whole chain: the parameters varying in every batch. Correct
    #               and lossless when every link after the reference explores the same set, since
    #               that set already is each link's own space.
    #     per-link  each link measured on the parameters IT varies, against the reference design
    #               restricted to the same ones. What a chain that froze gradually needs: its
    #               middle links explored more than its last one, and the shared space would draw
    #               them as if they had not. `d` then differs between links, so the figures drop
    #               the direction index for normalised rank and the direction COUNT for its share.
    #     auto      (default) `shared` unless metrics.frozen_mode reads the chain as a staircase.

    p_point: float = 5.0
    # ^ THE question of this module, in percent: the top p% of each batch's own ranking, per
    #   observable. A percentage and not a count, because the batches do not have the same size
    #   (9 600 / 10 000 / 6 286 here): a fixed top-500 would compare the top 5.2% of one design
    #   with the top 8.0% of another and call the difference convergence.

    posterior_set: str = "all"
    # ^ Which acceptance set the entropy chain reads (the in_* columns of jointfit/pareto_<donor>.tsv).
    #   `all` is the conjunction of every observable -- the strictest set the pipeline writes,
    #   and the one whose shrinkage is the actual claim. Any tag the posterior stage wrote works.

    # --- the common entropy frame -------------------------------------------------
    n_bins: int = 12
    # ^ Each batch's parameter grid has a different number of levels, so an entropy normalised by
    #   the batch's own level count (posterior/*.tsv's `norm_entropy`) isn't comparable across
    #   batches. Instead everything here is re-measured on ONE fixed frame: n_bins equal-width
    #   bins over the union of every batch's support (log10 first for rate parameters). 12 is a
    #   compromise -- enough resolution to show a two-fold narrowing, coarse enough that the
    #   finest grid doesn't put most bins at one level.

    n_entropy_null: int = 400
    # ^ Re-draws building the finite-sample null each entropy is read against. The plug-in entropy
    #   is biased down by ~(k-1)/2n, so a smaller posterior scores lower than a bigger one even when
    #   neither is constrained -- without the null this module would report sample size as
    #   convergence. Every entropy is divided by what the same n drawn from the reference design
    #   scores.

    n_pca_boot: int = 300
    # ^ Resamples behind the cross-batch PCA's eigenvector stability (metrics._vector_stability).
    #   Separate from n_entropy_null, which the PCA reuses for its eigenvalue null -- the null asks
    #   what an unconstrained ensemble scores, the bootstrap asks whether a direction's loadings are
    #   determined at all. Matches sensitivity.sloppy_spectrum's default so both spectra are
    #   stabilised to the same standard.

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
