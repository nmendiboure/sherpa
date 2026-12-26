"""The figures of `sherpa importance` and `sherpa calibrate`: which ones go in which folder. They are
drawn in behaviour, calibration and posterior."""

from functools import partial
from pathlib import Path
from typing import Mapping

from sherpa.analysis.figures import behaviour, calibration, posterior
from sherpa.plots.parallel import Figures

IMPORTANCE_LAYOUT = {".": behaviour.FIGURES}
CALIBRATION_LAYOUT = {
    "fit": calibration.FIT_FIGURES,
    "noisefloor": calibration.NOISEFLOOR_FIGURES,
    "jointfit": calibration.JOINTFIT_FIGURES,
    "posterior": posterior.FIGURES,
}


def render_all(bundle: Mapping, analysis_dir, layout: Mapping, n_workers: int = 1) -> list[str]:
    """Draw the figures of a layout, but those whose data is not in the bundle. Returns their paths,
    relative to analysis_dir."""
    root = Path(analysis_dir)
    figures = Figures()
    for folder, functions in layout.items():
        for function in functions:
            figures.add(partial(function, bundle, root / folder))
    return sorted(str(Path(p).relative_to(root)) for made in figures.draw(n_workers) for p in made)
