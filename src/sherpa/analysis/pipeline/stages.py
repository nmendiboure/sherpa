"""The stages of each analysis, in the order they run."""

from sherpa.analysis.pipeline.calibration_figures import CalibrationFiguresStage
from sherpa.analysis.pipeline.fit import FitStage
from sherpa.analysis.pipeline.importance import ExplainStage, ImportanceFiguresStage, ImportanceStage
from sherpa.analysis.pipeline.jointfit import JointFitStage
from sherpa.analysis.pipeline.noisefloor import NoiseFloorStage
from sherpa.analysis.pipeline.posterior import PosteriorStage

IMPORTANCE_STAGES = (ImportanceStage, ImportanceFiguresStage, ExplainStage)
CALIBRATION_STAGES = (FitStage, NoiseFloorStage, JointFitStage, PosteriorStage, CalibrationFiguresStage)
