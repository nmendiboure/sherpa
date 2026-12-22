"""Commands that analyse a batch: importance, calibrate, compare, combine.

What each one computes and writes is told in its module: analysis/pipeline/stages.py (importance,
calibrate), analysis/compare/report.py, analysis/combine/report.py.
"""

import os
import re

from sherpa.cli.base import AbstractCommand, require, workers
from sherpa.run.executor import default_workers


# ----------------------------------------------------------------------
# Options and steps shared by several commands
# ----------------------------------------------------------------------
def _add_batch(p) -> None:
    """The batch and where to write, shared by importance and calibrate."""
    p.add_argument("-b", "--batch", required=True,
                   help="batch to analyse: a folder made by `sherpa merge`, or an extracted batch")
    p.add_argument("-o", "--output", help="where to write (default: in the batch)")


def _add_execution(p) -> None:
    """Shared by importance and calibrate."""
    p.add_argument("-w", "--workers", type=workers, metavar="N",
                   help="number of worker processes (default: one per physical core; "
                        "1 runs everything in this process: breakpoints work)")
    p.add_argument("--recompute", action="store_true",
                   help="redo the stages whose results already exist")


def _add_calibrations(p) -> None:
    """The calibrations to put together, shared by compare and combine."""
    p.add_argument("-c", "--calib", required=True, nargs="+", action="extend",
                   metavar="CALIB_DIR",
                   help="two calibration folders or more, <batch>/calib-<NAME> (-c A B or -c A -c B)")
    p.add_argument("--labels", help="their names in the figures, separated by commas")


def _calibrations(args) -> tuple[list[str], list[str] | None]:
    """(calibration folders, labels) of compare and combine."""
    if len(args.calib) < 2:
        raise ValueError("at least two calibrations are needed: "
                         "-c <batch>/calib-<NAME> -c <batch>/calib-<NAME>")
    for path in args.calib:
        require(path)
    labels = [x.strip() for x in args.labels.split(",")] if args.labels else None
    return [os.path.abspath(c) for c in args.calib], labels


def _folder_name(name: str, prefix: str) -> str:
    """The value of -N, which names the folder <prefix><name>. The prefix may be typed or not."""
    name = name.strip().removeprefix(prefix)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", name):
        raise ValueError(f"-N '{name}': use letters, digits and _ . + - only "
                         f"(it becomes the folder {prefix}{name})")
    return name


def _run_stages(cfg, stages, chosen: str, recompute: bool) -> None:
    """Run the stages named in `chosen` ("all", or a comma list) on one analysis."""
    from sherpa.analysis.pipeline.orchestrator import AnalysisOrchestrator

    by_name = {stage.name: stage for stage in stages}
    names = [x.strip() for x in chosen.lower().split(",") if x.strip()]
    if names in ([], ["all"]):
        names = list(by_name)
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise ValueError(f"Unknown stage(s) {unknown}. Choose from {list(by_name)} or 'all'.")
    AnalysisOrchestrator(cfg, [by_name[n]() for n in names], recompute=recompute).run()


# ----------------------------------------------------------------------
# The commands
# ----------------------------------------------------------------------
class Importance(AbstractCommand):
    """
    Which parameters matter: a random forest learns each result of the simulations from the
    parameters, then tells which ones it relies on. No experiment is used, so a batch has one
    importance analysis, in <batch>/importance/.

    Results already computed are kept, unless --recompute.
    """

    summary = "which parameters matter: sensitivity of each result, no experiment"

    @staticmethod
    def add_arguments(p):
        _add_batch(p)
        p.add_argument("--explain", action="store_true",
                       help="also draw how the parameters act together (SHAP, partial dependence)")
        _add_execution(p)

    def execute(self):
        from sherpa.analysis.pipeline.config import AnalysisConfig
        from sherpa.analysis.pipeline.stages import IMPORTANCE_STAGES, ExplainStage

        args = self.args
        require(args.batch)
        cfg = AnalysisConfig(batch_dir=args.batch, output_root=args.output,
                             n_workers=args.workers or default_workers())
        stages = [*IMPORTANCE_STAGES, ExplainStage] if args.explain else IMPORTANCE_STAGES
        _run_stages(cfg, stages, "all", args.recompute)


class Calibrate(AbstractCommand):
    """
    Which parameter sets reproduce the experiments. Give one curve or several: each is scored on
    its own. The results go to <batch>/calib-<NAME>/, one folder per stage:

      fit          distance of each set to each curve
      noisefloor   difference expected between two identical simulations
      jointfit     accepted sets, per curve and for all of them together
      posterior    for each parameter, the values the data accept
      figures      the figures, each in the folder of its stage

    A batch can hold several calibrations, one NAME each. The folder remembers its curves and
    settings (calibration.yaml): leave them out to work on it again, e.g. to redraw the figures
    with `--stages figures --recompute`. Other curves under the same NAME are refused, unless
    --recompute, which starts the folder again.
    """

    summary = "which parameter sets reproduce the experiments, into <batch>/calib-NAME/"

    @staticmethod
    def add_arguments(p):
        _add_batch(p)
        p.add_argument("-N", "--name", required=True,
                       help="name of the calibration, written in calib-NAME (e.g. DLC_JS)")
        p.add_argument("--stages", default="all",
                       help="'all', or a comma list of {fit,noisefloor,jointfit,posterior,figures}")
        exp = p.add_argument_group("experiments")
        exp.add_argument("--dlc", metavar="TSV", help="measured DLC")
        exp.add_argument("--dle", metavar="TSV", help="measured DLE")
        exp.add_argument("--4c2h", dest="exp_4c_2h", metavar="TSV",
                         help="measured 4C at 2 h, without donor")
        exp.add_argument("--4c4h", dest="exp_4c_4h", metavar="TSV",
                         help="measured 4C at 4 h, without donor")
        exp.add_argument("--sem", action="store_true",
                         help="use the standard error of the DLC and DLE instead of the standard "
                              "deviation")
        exp.add_argument("--smoothing-dlc", type=float, metavar="S",
                         help="moving average on each simulated DLC, S seconds on each side; "
                              "0 = none (default: the value of calib-NAME, else 0)")
        _add_execution(p)

    def execute(self):
        from sherpa.analysis.pipeline.config import CALIB_PREFIX, AnalysisConfig
        from sherpa.analysis.pipeline.stages import CALIBRATION_STAGES

        args = self.args
        for path in (args.batch, args.dlc, args.dle, args.exp_4c_2h, args.exp_4c_4h):
            if path:
                require(path)
        cfg = AnalysisConfig(batch_dir=args.batch, calib_name=_folder_name(args.name, CALIB_PREFIX),
                             exp_dlc=args.dlc, exp_dle=args.dle,
                             exp_4c_2h=args.exp_4c_2h, exp_4c_4h=args.exp_4c_4h,
                             use_sem=args.sem, smoothing_dlc=args.smoothing_dlc,
                             output_root=args.output, n_workers=args.workers or default_workers())
        _run_stages(cfg, CALIBRATION_STAGES, args.stages, args.recompute)


class Compare(AbstractCommand):
    """
    Do successive scans converge. Each scan is drawn inside what the previous one accepted: this
    shows, per parameter, how much the accepted range shrinks from one to the next.

    Give the calibrations IN ORDER, the first scan first: everything is measured against it. All
    must be calibrated on the same curves. Nothing is simulated nor scored again.
    """

    summary = "do successive scans converge: their calibrations side by side"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-o", "--output", required=True, help="folder of the tables and figures")
        _add_calibrations(p)
        p.add_argument("--p-point", type=float, default=5.0, metavar="PCT",
                       help="share of each scan kept as its best fits, in %%")
        p.add_argument("--set", default="all",
                       help="which accepted sets to follow: 'all' = those that fit every curve, or one "
                            "experiment ('dlc', 'dle', '4c2h'...) or combination ('dlc+dle')")
        p.add_argument("--donor", help="donor to compare (default: the first one)")

    def execute(self):
        from sherpa.analysis.compare import report
        from sherpa.analysis.compare.config import CompareConfig

        args = self.args
        calibs, labels = _calibrations(args)
        if not 0.0 < args.p_point <= 100.0:
            raise ValueError(f"--p-point must lie in (0, 100] (got {args.p_point})")
        report.run(CompareConfig(calib_dirs=calibs, output=args.output, labels=labels,
                                 donor=args.donor, p_point=args.p_point, posterior_set=args.set))


class Combine(AbstractCommand):
    """
    Which parameter sets fit several constructs at once (L, LY, L500...). Calibrate each
    construct first, in its own batch; the scans must draw the same sets, as those of
    config/scan/ do. The results go to OUTPUT/combine-<NAME>/.

    Nothing is simulated nor scored again.
    """

    summary = "which parameter sets fit several constructs at once (L, LY, L500...)"

    @staticmethod
    def add_arguments(p):
        p.add_argument("-o", "--output", required=True,
                       help="folder of the combinations; writes OUTPUT/combine-NAME/")
        p.add_argument("-N", "--name", required=True,
                       help="name of the combination (e.g. L_LY_L500_JS)")
        _add_calibrations(p)
        p.add_argument("--min-common", type=int, default=30, metavar="N",
                       help="refuse to combine batches with fewer sets in common")
        p.add_argument("--top", type=int, default=10, metavar="K",
                       help="best sets of each construct drawn on all the others")
        p.add_argument("--same-y", action="store_true",
                       help="same y scale for a curve on every construct")

    def execute(self):
        from sherpa.analysis.combine import CombineConfig, run

        args = self.args
        calibs, labels = _calibrations(args)
        run(CombineConfig(calib_dirs=calibs, name=_folder_name(args.name, "combine-"),
                          output_root=os.path.abspath(args.output), labels=labels,
                          min_common=args.min_common, top_n=args.top, same_y=args.same_y))
