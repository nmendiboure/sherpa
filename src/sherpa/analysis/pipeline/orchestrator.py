"""AnalysisOrchestrator -- the run/ SimulationsOrchestrator analogue for the analysis side.

SEQUENTIAL: no MPI, no thread pool. It resolves the batch ONCE into an AnalysisContext, then
runs an ordered list of Stage objects in a plain for-loop (the _run_sequential analogue). The
only parallelism is the process pool inside io.mapreduce.imap, used by the stages that stream
raw sims; with cfg.n_threads <= 1 everything runs in-process and is PyCharm/pydev debuggable.

It owns: [ANA] logging, a real requires/produces dependency check (fail loud, not prose),
idempotency (skip a stage whose outputs already exist unless recompute), per-stage seeds, and
run_manifest.json (config + seed + per-stage status/timing/trust number -> every figure traceable).
"""
from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import sherpa.analysis.io.batch as io_batch
from sherpa.analysis.pipeline.config import AnalysisConfig


def log(level: str, tag: str, msg: str) -> None:
    print(f"[ANA] :: [{level:<5}] :: [{tag}] : {msg}", flush=True)


def _validate_exp_curve(df: pd.DataFrame, path, *, kind: str) -> pd.DataFrame:
    """Fail loudly if a WT curve is malformed. This single curve is the highest-leverage
    input in the pipeline (one curve drives every distance, the floor and the posterior),
    so a renamed column or wrong scale must error HERE, not propagate as silent NaN."""
    missing = {"time_frac", "mean", "sd"} - set(df.columns)
    if missing:
        raise ValueError(f"{kind} curve {path}: missing column(s) {sorted(missing)}")
    tf = df["time_frac"].to_numpy(dtype=float)
    mean = df["mean"].to_numpy(dtype=float)
    if not (np.all(tf >= 0) and np.all(tf <= 1)):
        raise ValueError(f"{kind} curve {path}: time_frac must lie in [0, 1]")
    if np.any(np.diff(tf) <= 0):
        raise ValueError(f"{kind} curve {path}: time_frac must be strictly increasing")
    if np.any(mean < 0):
        raise ValueError(f"{kind} curve {path}: mean must be >= 0")
    if kind == "DLE" and np.any(np.diff(mean) < -1e-9):
        raise ValueError(f"DLE curve {path}: mean is a CDF and must be non-decreasing")
    return df


@dataclass
class AnalysisContext:
    """Resolved-once batch state, threaded read-only through every stage (the analogue of
    run/'s prepared simulation inputs)."""
    cfg: AnalysisConfig
    sim_dirs: Dict[str, str]
    df_params: pd.DataFrame
    changing: List[str]
    filament: str
    donors: List[str]
    n_cells: int
    n_timepoints: int              # length of the simulated curves; the grid the DLE null lives on
    out: Path
    exp_dlc: Optional[pd.DataFrame] = None
    exp_dle: Optional[pd.DataFrame] = None
    recompute: bool = False        # honoured by within-stage caches (e.g. the metric table)

    def stage_dir(self, name: str) -> Path:
        d = self.out / name
        d.mkdir(parents=True, exist_ok=True)
        return d


class AnalysisOrchestrator:
    def __init__(self, cfg: AnalysisConfig, stages, *, recompute: bool = False):
        self.cfg = cfg
        self.stages = list(stages)
        self.recompute = recompute

    def _build_context(self) -> AnalysisContext:
        cfg = self.cfg
        sim_dirs, dfp, fil, donors, nc, ntp = io_batch.resolve_sim_dirs(cfg.batch_dir)
        return AnalysisContext(
            cfg=cfg, sim_dirs=sim_dirs, df_params=dfp,
            changing=io_batch.changing_params(dfp), filament=fil,
            donors=list(cfg.donors) if cfg.donors else list(donors),
            n_cells=int(nc), n_timepoints=int(ntp), out=cfg.output(),
            exp_dlc=_validate_exp_curve(pd.read_csv(cfg.exp_dlc, sep="\t"), cfg.exp_dlc, kind="DLC")
            if cfg.exp_dlc else None,
            exp_dle=_validate_exp_curve(pd.read_csv(cfg.exp_dle, sep="\t"), cfg.exp_dle, kind="DLE")
            if cfg.exp_dle else None,
            recompute=self.recompute,
        )

    def run(self) -> AnalysisContext:
        t0 = time.time()
        ctx = self._build_context()
        ctx.out.mkdir(parents=True, exist_ok=True)
        orphans = sorted(set(ctx.df_params["uid"].astype(str)) - set(ctx.sim_dirs))
        if orphans:
            log("WARN", "ORC", f"{len(orphans)} sim(s) in params but missing on disk -> dropped")
        log("INFO", "ORC", f"{len(ctx.sim_dirs)} sims · donors={ctx.donors} · "
                           f"{len(self.stages)} stages · threads={self.cfg.n_threads} · out={ctx.out}")
        manifest = {"seed": self.cfg.seed, "n_threads": self.cfg.n_threads,
                    "n_sims": len(ctx.sim_dirs), "n_orphan_sims": len(orphans),
                    "donors": ctx.donors, "stages": []}

        for i, stage in enumerate(self.stages):
            stage.index = i
            missing = [r for r in stage.requires(ctx) if not (ctx.out / r).exists()]
            if missing:
                log("WARN", stage.name, f"skip: needs {missing} (run the earlier stage first)")
                manifest["stages"].append({"name": stage.name, "status": "skipped", "missing": missing})
                continue
            produced = [ctx.out / p for p in stage.produces(ctx)]
            if produced and all(p.exists() for p in produced) and not self.recompute:
                log("INFO", stage.name, "up-to-date -> skip (recompute=True to force)")
                manifest["stages"].append({"name": stage.name, "status": "cached"})
                continue
            ts = time.time()
            try:
                res = stage.run(ctx)
            except Exception as e:  # noqa: BLE001
                log("ERROR", stage.name, f"{type(e).__name__}: {e}")
                traceback.print_exc()
                manifest["stages"].append({"name": stage.name, "status": "error",
                                           "error": f"{type(e).__name__}: {e}"})
                (ctx.out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
                raise
            dt = time.time() - ts
            log("DONE", stage.name, f"{res.summary}  [{dt:.1f}s]")
            manifest["stages"].append({"name": stage.name, "status": "ok",
                                       "seconds": round(dt, 1), **res.metrics})

        (ctx.out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
        log("DONE", "ORC", f"pipeline complete in {time.time() - t0:.1f}s -> run_manifest.json")
        return ctx
