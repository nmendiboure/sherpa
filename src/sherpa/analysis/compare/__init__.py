"""Cross-batch calibration comparison -- an INDEPENDENT sub-module of the analysis package.

It answers one question the single-batch pipeline cannot ask: a calibration campaign is a chain
of batches, each one's design drawn inside what the previous one taught us (X1 -> X2 -> X3 in
yaml/X/), and the claim being made is that the chain CONVERGES. Every batch's own analysis folder
shows how good that batch is; none of them shows that the campaign is going anywhere.

Independent means exactly that: it never re-streams a simulation and never re-scores anything. It
reads what `sherpa analyse` already wrote for each batch -- the per-observable chi^2 tables, the
accepted samples, the acceptance thresholds -- so it runs in seconds over three 10 000-sim
batches, and a batch it cannot read is refused rather than half-drawn.

    sherpa compare -o out/ -b .../X1100_merged -b .../X2100_merged -b .../X3100_merged --p_point 5

Four questions, four tables, thirteen standalone figures in one flat folder (see figures.py):

  PRECISION    the top p% of each batch's own ranking, per observable: centre and dispersion of
               its chi^2, in units of that observable's acceptance threshold so the four share
               one axis.
               -> chi2_top_p_swarm, joint_chi2_top_p, chi2_distribution_full_design
  YIELD        the share of each design that is acceptable -- the same convergence counted, and
               the part a shrinking best-of cannot show.
               -> acceptance_yield
  CONSTRAINT   what is left of the ORIGINAL uncertainty -- the REFERENCE DESIGN, i.e. the very
               first batch's prior, before anything had been learned -- per parameter at each
               link, splitting what the modeller narrowed in the YAML from what the data pinned
               inside a batch. constraint_chain reads that second stage off the chi2_95%
               acceptance cut; constraint_chain_top_p reads the SAME thing off each batch's own
               top p% instead, because the acceptance cut's selectivity drifts as the campaign
               narrows (1% of a wide first batch, 30%+ once later ones are already centred) and
               can stop discriminating late in the chain -- see metrics.top_p_sample.
               -> constraint_chain, constraint_chain_top_p, prior_narrowing,
                  constraint_by_acceptance_set
  GEOMETRY     the SAME constraint, read jointly instead of parameter by parameter. Everything
               above projects the ensemble onto one parameter AXIS at a time, and a posterior
               shaped like a thin TILTED sheet -- every parameter still spread over most of its
               range, only one COMBINATION of them allowed -- scores as unconstrained on every one
               of those axes at once. That is not a corner case; it is the shape a sloppy model's
               posterior takes. The PCA of each link against the reference design says how much of
               the original spread survives along each principal direction, how many directions'
               worth of freedom is left, which combination each link pinned, and where in that
               plane each link sat -- narrowing and RE-CENTRING told apart.
               -> pca_spectrum_chain, pca_spectrum_chain_prior, pca_free_directions,
                  pca_loadings_chain, pca_stiff_plane_chain

Layout, mirroring analysis/pipeline:
  config.py    every knob, with the reason it has its value; only --p_point reaches the CLI
  load.py      N analysed batches -> N uniform views, and the comparability guards
  metrics.py   the maths: top-p statistics, acceptance shares, the shared-frame entropy chain and
               the shared-frame PCA chain
  figures.py   the drawing: one figure, one file, in the same palette as the single-batch figures
  report.py    the runner: tables first, figures from them, then compare_manifest.json
"""
from __future__ import annotations

from sherpa.analysis.compare.config import CompareConfig
from sherpa.analysis.compare.report import run

__all__ = ["CompareConfig", "run"]
