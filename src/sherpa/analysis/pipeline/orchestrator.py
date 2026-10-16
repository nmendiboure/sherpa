from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

import sherpa.analysis.io.batch as io_batch
from sherpa.analysis.io.experiment import read_exp_curve
from sherpa.analysis.pipeline import fourc as FC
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
    sd = df["sd"].to_numpy(dtype=float)
    if not np.any(np.isfinite(sd)):
        raise ValueError(f"{kind} curve {path}: no finite sd at all, nothing to weight the fit by")
    if np.any(sd[np.isfinite(sd)] < 0):
        raise ValueError(f"{kind} curve {path}: sd must be >= 0")
    if not (np.all(tf >= 0) and np.all(tf <= 1)):
        raise ValueError(f"{kind} curve {path}: time_frac must lie in [0, 1]")
    if np.any(np.diff(tf) <= 0):
        raise ValueError(f"{kind} curve {path}: time_frac must be strictly increasing")
    if "time_hour" in df.columns:
        # time_frac is what the sim is read at (fraction of the SIMULATED duration); time_hour is
        # only for display. They must describe the same clock, or a curve stopping at 6 h with
        # time_frac 1.0 would be scored against the sim's last hour without a word.
        th = df["time_hour"].to_numpy(dtype=float)
        ok = tf > 0
        full = th[ok] / tf[ok]
        if ok.any() and not np.allclose(full, full[0], rtol=1e-3):
            raise ValueError(f"{kind} curve {path}: time_hour / time_frac is not constant "
                             f"({np.round(full, 3).tolist()} h): time_frac must be time_hour over "
                             f"the full simulated duration")
    if np.any(mean < 0):
        raise ValueError(f"{kind} curve {path}: mean must be >= 0")
    if kind == "DLE" and np.any(np.diff(mean) < -1e-9):
        raise ValueError(f"DLE curve {path}: mean is a CDF and must be non-decreasing")
    return df


def _validate_exp_4c(df: pd.DataFrame, path) -> pd.DataFrame:
    """A 4C profile must have chr / chr_bins and a trailing value column. Fail HERE, not as a
    silent all-zero comparison downstream."""
    if not {"chr", "chr_bins"} <= set(df.columns) or df.shape[1] < 3:
        raise ValueError(f"4C profile {path}: expected columns chr, chr_bins, ..., <freq>")
    if df[df.columns[-1]].to_numpy(dtype=float).sum() <= 0:
        raise ValueError(f"4C profile {path}: value column sums to <= 0")
    return df


def _prepare_fourc(cfg: AnalysisConfig, sim_dirs: Dict[str, str], donors: List[str]
                   ) -> tuple[Optional["FC.Grid4C"], List[Dict[str, Any]]]:
    """Resolve the 4C geometry ONCE (batch-invariant) and prepare every provided experimental
    timepoint. Returns (grid, channels); channels is empty when no --4c* file is given, so the
    calibrate/jointfit/posterior stages simply skip 4C.

    The grid and the step->row map are read from a representative sim (bins_meta.yaml + its
    <uid>.yaml plots.aggr.step_4c_hour), so nothing here assumes a particular batch layout."""
    wanted = [("4c2h", 2, cfg.exp_4c_2h), ("4c4h", 4, cfg.exp_4c_4h)]
    wanted = [(t, h, p) for (t, h, p) in wanted if p]
    if not wanted:
        return None, []
    if not sim_dirs:
        raise ValueError("4C requested but the batch has no sims on disk")

    rep = sim_dirs[sorted(sim_dirs)[0]]
    uid = os.path.basename(rep.rstrip("/"))
    with open(os.path.join(rep, "bins_meta.yaml"), encoding="utf-8") as f:
        bm = yaml.safe_load(f)
    with open(os.path.join(rep, f"{uid}.yaml"), encoding="utf-8") as f:
        step_4c = yaml.safe_load(f)["plots"]["aggr"].get("step_4c_hour", [2, 4, 6, 8])

    donor_bins = [b for d in donors for b in bm.get(f"donor_{d}_bins", [])]
    grid = FC.build_grid(bm["bins_names"], bm["bin_size"], bm["dsb_bin_id"], donor_bins,
                         donor_neighbours=cfg.fourc_donor_neighbours)

    channels: List[Dict[str, Any]] = []
    for tag, hour, path in wanted:
        if hour not in step_4c:
            raise ValueError(f"{tag}: hour {hour} not in this batch's step_4c_hour={step_4c}; "
                             f"the {hour} h profile was never stored")
        exp_df = _validate_exp_4c(pd.read_csv(path, sep="\t"), path)
        exp = FC.prepare_exp(exp_df, grid, donor_neighbours=cfg.fourc_donor_neighbours)
        channels.append({"tag": tag, "hour": hour, "row": int(list(step_4c).index(hour)),
                         "exp": exp, "path": str(path)})
    return grid, channels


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
    grid4c: Optional[FC.Grid4C] = None                     # batch-invariant 4C geometry (or None)
    fourc_channels: List[Dict[str, Any]] = field(default_factory=list)  # provided 4C timepoints
    recompute: bool = False        # honoured by within-stage caches (e.g. the metric table)

    @property
    def curves(self) -> Dict[str, pd.DataFrame]:
        """The WT curves actually provided, tag -> table, in the fixed order dlc, dle. Either may
        be absent: a stage scores the curves it is given and never assumes the pair."""
        return {t: e for t, e in (("dlc", self.exp_dlc), ("dle", self.exp_dle)) if e is not None}

    def stage_dir(self, name: str) -> Path:
        d = self.out / name
        d.mkdir(parents=True, exist_ok=True)
        return d


class AnalysisOrchestrator:
    """Runs the stage list sequentially -- the analysis-side analogue of run/'s
    SimulationsOrchestrator. Resolves the batch once into an AnalysisContext, then loops over
    Stage objects: no MPI, no thread pool. The only parallelism is the process pool inside
    io.mapreduce.imap, so cfg.n_threads <= 1 keeps everything single-process and debuggable.
    Also handles [ANA] logging, requires/produces checks, skip-if-cached, per-stage seeds, and
    run_manifest.json."""

    def __init__(self, cfg: AnalysisConfig, stages, *, recompute: bool = False):
        self.cfg = cfg
        self.stages = list(stages)
        self.recompute = recompute

    def _build_context(self) -> AnalysisContext:
        cfg = self.cfg
        sim_dirs, dfp, fil, donors, nc, ntp = io_batch.resolve_sim_dirs(cfg.batch_dir)
        donor_list = list(cfg.donors) if cfg.donors else list(donors)
        grid4c, fourc_channels = _prepare_fourc(cfg, sim_dirs, donor_list)
        return AnalysisContext(
            cfg=cfg, sim_dirs=sim_dirs, df_params=dfp,
            changing=io_batch.changing_params(dfp), filament=fil,
            donors=donor_list,
            n_cells=int(nc), n_timepoints=int(ntp), out=cfg.output(),
            exp_dlc=_validate_exp_curve(read_exp_curve(cfg.exp_dlc, sem=cfg.use_sem), cfg.exp_dlc,
                                        kind="DLC") if cfg.exp_dlc else None,
            exp_dle=_validate_exp_curve(read_exp_curve(cfg.exp_dle, sem=cfg.use_sem), cfg.exp_dle,
                                        kind="DLE") if cfg.exp_dle else None,
            grid4c=grid4c, fourc_channels=fourc_channels,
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
        error_bar = {}
        for kind, exp in (("DLC", ctx.exp_dlc), ("DLE", ctx.exp_dle)):
            if exp is None:
                continue
            error_bar[kind.lower()] = exp.attrs["error_bar"]
            if self.cfg.use_sem and exp.attrs["error_bar"] != "sem":
                log("WARN", "ORC", f"{kind}: SEM on {exp.attrs['n_sem_rows']}/{len(exp)} rows only; "
                                   f"rows without n > 1 keep their SD")
            log("INFO", "ORC", f"{kind} error bar: {exp.attrs['error_bar']}")
        prev = ctx.out / "run_manifest.json"
        if error_bar and prev.exists() and not self.recompute:
            try:
                before = json.loads(prev.read_text()).get("error_bar") or {}
            except (OSError, ValueError):
                before = {}
            changed = {k: (before[k], v) for k, v in error_bar.items() if k in before and before[k] != v}
            if changed:
                raise ValueError(f"error bar changed since the last run in {ctx.out} "
                                 f"({changed}): the cached stages hold scores made with "
                                 f"the old one. Pass --recompute, or write to another -o OUTDIR")
        if ctx.fourc_channels:
            for ch in ctx.fourc_channels:
                log("INFO", "ORC", f"4C {ch['tag']}: exp intra={ch['exp'].intra:.3f} · "
                                   f"dropped {ch['exp'].dropped_mass * 100:.1f}% (non-model seqs) · row {ch['row']}")
        manifest = {"seed": self.cfg.seed, "n_threads": self.cfg.n_threads,
                    "n_sims": len(ctx.sim_dirs), "n_orphan_sims": len(orphans),
                    "donors": ctx.donors, "error_bar": error_bar, "stages": []}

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
