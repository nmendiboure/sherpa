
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
