"""`sherpa importance` and `sherpa calibrate`: read the batch and the measured data once, then run the
stages in order."""

import json
import shutil
import time
from typing import Sequence

import yaml

from sherpa.analysis.io.batch import read_batch
from sherpa.analysis.observables import log
from sherpa.analysis.pipeline import record
from sherpa.analysis.pipeline.config import AnalysisConfig
from sherpa.analysis.pipeline.scorer import make_scorer
from sherpa.analysis.pipeline.stage import Context, Stage

MANIFEST = "run_manifest.json"      # what each stage did; compare and combine read the thresholds there


def run_analysis(cfg: AnalysisConfig, stages: Sequence[Stage], *, recompute: bool = False) -> None:
    ctx = _prepare_calibration(cfg, stages, recompute) if cfg.is_calibration else _prepare(cfg, recompute)
    n_sims, n_missing = len(ctx.batch.folders), len(set(ctx.params["uid"]) - set(ctx.batch.folders))
    if n_missing:
        log("WARN", ctx.out.name, f"{n_missing} simulation(s) of the parameter table have no folder: left out")
    log("INFO", ctx.out.name, f"{n_sims} simulations · donors {', '.join(ctx.donors)} · "
                              f"{ctx.cfg.n_workers} workers · {ctx.out}")
    done = _recorded_stages(ctx)
    for stage in stages:
        entry = _run_stage(stage, ctx, done.get(stage.name))
        if entry is not None:
            done[stage.name] = {"name": stage.name, "n_sims": n_sims, **entry}
            _write_manifest(ctx, done)


# ---------------------------------------------------------------------
# Before the stages
# ---------------------------------------------------------------------
def _prepare(cfg: AnalysisConfig, recompute: bool) -> Context:
    batch = read_batch(cfg.batch_dir)
    cfg.output.mkdir(parents=True, exist_ok=True)
    return Context(cfg=cfg, batch=batch, donors=batch.donors, out=cfg.output, recompute=recompute)


def _prepare_calibration(cfg: AnalysisConfig, stages: Sequence[Stage], recompute: bool) -> Context:
    """The folder is emptied only once the batch and the experiments are known to be readable."""
    old = record.read_record(cfg.output)
    cfg = record.complete(cfg, old)
    new = record.make_record(cfg)
    changed = record.changes(old, new) if old else []
    if changed and not recompute:
        raise ValueError(f"{cfg.output} is a calibration on other experiments or settings:\n  "
                         + "\n  ".join(changed) + "\nChoose another -N NAME, or --recompute to redo this one")
    if changed and stages[0].name != "fit":
        raise ValueError(f"{cfg.output}: the experiments or settings changed, every stage must be redone: "
                         "leave --stages out")
    batch = read_batch(cfg.batch_dir)
    scorer = make_scorer(cfg, batch, batch.donors)
    if changed:
        log("WARN", cfg.output.name, "redone from the start:\n  " + "\n  ".join(changed))
        shutil.rmtree(cfg.output)
    cfg.output.mkdir(parents=True, exist_ok=True)
    (cfg.output / record.RECORD).write_text(yaml.safe_dump(new, sort_keys=False), encoding="utf-8")
    for o, curve in scorer.curves.items():
        log("INFO", cfg.output.name, f"{o}: error bars = {curve.attrs['error_bar']}")
    for o, profile in scorer.profiles.items():
        log("INFO", cfg.output.name, f"{o}: {100 * profile.dropped:.1f} % of its signal is on sequences "
                                     f"that the model does not have")
    return Context(cfg=cfg, batch=batch, donors=batch.donors, out=cfg.output, recompute=recompute, scorer=scorer)


# ---------------------------------------------------------------------
# One stage, and what is remembered of it
# ---------------------------------------------------------------------
def _run_stage(stage: Stage, ctx: Context, last: dict | None) -> dict | None:
    """What to write of it in run_manifest.json; None if it was skipped, which keeps what is there."""
    missing = [f for f in stage.requires(ctx) if not (ctx.out / f).exists()]
    if missing:
        log("WARN", stage.name, f"skipped: {', '.join(missing)} missing, run the stage that writes it first")
        return None
    produced = stage.produces(ctx)
    if produced and all((ctx.out / f).exists() for f in produced) and not ctx.recompute:
        log("INFO", stage.name, "already done (--recompute to redo it)")
        if last and last["n_sims"] != len(ctx.batch.folders):
            log("WARN", stage.name, f"its results come from {last['n_sims']} sims, the batch now has "
                                    f"{len(ctx.batch.folders)}: --recompute to read them all")
        return None
    start = time.time()
    result = stage.run(ctx)
    seconds = round(time.time() - start, 1)
    log("DONE", stage.name, f"{result.summary} [{seconds} s]")
    return {"seconds": seconds, **result.metrics}


def _recorded_stages(ctx: Context) -> dict[str, dict]:
    path = ctx.out / MANIFEST
    stages: list[dict] = json.loads(path.read_text())["stages"] if path.exists() else []
    return {s["name"]: s for s in stages}


def _write_manifest(ctx: Context, stages: dict[str, dict]) -> None:
    content = {"name": ctx.cfg.calib_name, "seed": ctx.cfg.seed, "donors": ctx.donors,
               "stages": list(stages.values())}
    (ctx.out / MANIFEST).write_text(json.dumps(content, indent=2))
