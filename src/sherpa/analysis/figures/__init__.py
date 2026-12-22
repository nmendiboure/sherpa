"""The figures of `sherpa importance` and `sherpa calibrate`. render_all draws them; the list of
those that go in each folder is here, the drawing in behaviour, calibration and posterior.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Mapping

from sherpa.analysis.figures import behaviour, calibration, posterior
from sherpa.analysis.figures.style import PARAM_LABELS, TEXT_WIDTH, apply_style, save
from sherpa.plots.parallel import Figures

__all__ = ["behaviour", "calibration", "posterior", "IMPORTANCE_LAYOUT", "CALIBRATION_LAYOUT",
           "render_all", "TEXT_WIDTH", "PARAM_LABELS", "apply_style", "save"]

# Which figures go in which folder, per analysis. The only mapping in the package.
# The importance figures sit next to their tables, in importance/ itself.
IMPORTANCE_LAYOUT = {".": behaviour.FIGURES}
CALIBRATION_LAYOUT = {
    "fit": calibration.FIT_FIGURES,
    "noisefloor": calibration.NOISEFLOOR_FIGURES,
    "jointfit": calibration.JOINTFIT_FIGURES,
    "posterior": posterior.FIGURES,
}


def render_all(bundle: Mapping, analysis_dir, layout: Mapping, n_workers: int = 1) -> list[str]:
    """Draw everything the bundle supports, into <analysis_dir>/<folder>/ for each folder of
    `layout` (IMPORTANCE_LAYOUT or CALIBRATION_LAYOUT). Returns the paths written, relative to
    analysis_dir. A figure whose data is absent returns nothing and is simply not written, so a
    partially-run pipeline still produces every figure it legitimately can."""
    root = Path(analysis_dir)
    figures = Figures()
    for folder, functions in layout.items():
        for function in functions:
            figures.add(partial(function, bundle, root / folder))
    return sorted(str(Path(p).relative_to(root)) for made in figures.draw(n_workers) for p in made)
