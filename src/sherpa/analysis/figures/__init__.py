"""The presentation layer. NO analysis maths: every drawer receives already-computed tidy data
(the TSVs the stages wrote) and just draws it.

One figure = one file = one function, and the FILE NAME SAYS WHAT IS IN IT. There are no composed
sheets and no fig1/figS2/panel-k naming: the arrangement is done by hand afterwards, so a name
that encodes a position in a layout is a name that goes stale the first time the layout changes.
`importance_matrix.pdf` and `constraint_map.pdf` still mean something in a year.

Each figure lands in the folder of the STAGE it is drawn from, next to that stage's tables:

    behaviour/   importance_matrix, direction_matrix, importance_composition,
                 parameter_influence, forest_trust, design_convergence, dose/<param>__<obs>
    calibrate/   dlc_best_fits, dle_best_fits, fourc_agreement_*, fourc_profile_*,
                 fourc_intra_distribution_*, fit_sensitivity
    noisefloor/  ranking_resolution, reroll_*
    jointfit/    acceptance_dlc_dle, pareto_front_dlc_dle, acceptance_cascade
    posterior/   parameter_shrinkage, constraint_map, pinned_*, sloppy_spectrum,
                 eigenvector_loadings, accepted_stiff_plane, preference_dlc_vs_dle

Every function has the same shape, `fn(bundle, out_dir) -> list[Path]`: it owns its own size,
writes its own file(s), and returns [] when the data it needs is not in the bundle. That is the
whole contract -- no registry of sizes, no availability predicates, no index to keep in sync.

    from sherpa.analysis import figures
    figures.render_all(bundle, analysis_dir)                    # everything the bundle supports
    figures.posterior.constraint_map(bundle, some_dir)          # or just one

Layout:
  style.py        page geometry, palette, font floor, new_figure/save helpers
  behaviour.py    the sensitivity figures (+ the shared row/column ordering)
  calibration.py  the calibrate/, noisefloor/ and jointfit/ figures
  posterior.py    the posterior figures

Observable naming, shared with stages.py: the four observables are dlc, dle, 4c2h, 4c4h. Any
combination is named by its members (dlc+dle, 4c2h+4c4h); `all` means all four and nothing else.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

from sherpa.analysis.figures import behaviour, calibration, posterior
from sherpa.analysis.figures.style import PARAM_LABELS, TEXT_WIDTH, apply_style, save

__all__ = ["behaviour", "calibration", "posterior", "BY_STAGE", "render_all",
           "TEXT_WIDTH", "PARAM_LABELS", "apply_style", "save"]

# Which figures go in which stage folder. The only mapping in the package.
BY_STAGE = {
    "behaviour": behaviour.FIGURES,
    "calibrate": calibration.CALIBRATE_FIGURES,
    "noisefloor": calibration.NOISEFLOOR_FIGURES,
    "jointfit": calibration.JOINTFIT_FIGURES,
    "posterior": posterior.FIGURES,
}


def render_all(bundle: Mapping, analysis_dir, *, stages=None) -> list[str]:
    """Draw everything the bundle supports, into <analysis_dir>/<stage>/. Returns the paths
    written, relative to analysis_dir. A figure whose data is absent returns nothing and is simply
    not written, so a partially-run pipeline still produces every figure it legitimately can."""
    root = Path(analysis_dir)
    made = []
    for stage, fns in BY_STAGE.items():
        if stages is not None and stage not in stages:
            continue
        out = root / stage
        for fn in fns:
            for p in fn(bundle, out):
                made.append(str(Path(p).relative_to(root)))
    return sorted(made)
