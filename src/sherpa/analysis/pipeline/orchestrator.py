"""`sherpa importance` and `sherpa calibrate`: read the batch and the measured data once, then run
the stages of stages.py in order. A calibration folder remembers its data and settings.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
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
from sherpa.smoothing import points_each_side

CALIB_FILE = "calibration.yaml"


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
    return df


def _check_duration(df: pd.DataFrame, path, n_hours: float) -> pd.DataFrame:
    """A curve is read at time_frac of the simulation: both must last as long, or the 6 h of the
    experiment would be compared to another hour of the simulation."""
    if "time_hour" in df.columns:
        last = df.loc[df["time_frac"].idxmax()]
        lasts = float(last["time_hour"]) / float(last["time_frac"]) if last["time_frac"] > 0 else n_hours
        if not np.isclose(lasts, n_hours, rtol=1e-3):
            raise ValueError(f"{path}: its time_frac are fractions of {lasts:g} h, and the simulations last "
                             f"{n_hours:g} h. Set time_frac to time_hour / {n_hours:g}")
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
    fit/jointfit/posterior stages simply skip 4C.

    The grid and the hour->row map are read from a representative sim (bins_meta.yaml + its
    <uid>.yaml plots.aggr.hours_4c), so nothing here assumes a particular batch layout."""
    wanted = [("4c2h", 2, cfg.exp_4c_2h), ("4c4h", 4, cfg.exp_4c_4h)]
    wanted = [(t, h, p) for (t, h, p) in wanted if p]
    if not wanted:
        return None, []

    rep = sim_dirs[sorted(sim_dirs)[0]]
    uid = os.path.basename(rep.rstrip("/"))
    with open(os.path.join(rep, "bins_meta.yaml"), encoding="utf-8") as f:
        bm = yaml.safe_load(f)
    with open(os.path.join(rep, f"{uid}.yaml"), encoding="utf-8") as f:
        hours = yaml.safe_load(f)["plots"]["aggr"]["hours_4c"]

    donor_bins = [b for d in donors for b in bm.get(f"donor_{d}_bins", [])]
    grid = FC.build_grid(bm["bins_names"], bm["bin_size"], bm["dsb_bin_id"], donor_bins)

    channels: List[Dict[str, Any]] = []
    for tag, hour, path in wanted:
        if hour not in hours:
            raise ValueError(f"{tag}: hour {hour} not in this batch's hours_4c={hours}; "
                             f"the {hour} h profile was never stored")
        exp_df = _validate_exp_4c(pd.read_csv(path, sep="\t"), path)
        exp = FC.prepare_exp(exp_df, grid, donor_neighbours=cfg.fourc_donor_neighbours)
        channels.append({"tag": tag, "hour": hour, "row": int(hours.index(hour)),
                         "exp": exp, "path": str(path)})
    return grid, channels


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_EXP_FIELD = {"dlc": "exp_dlc", "dle": "exp_dle", "4c2h": "exp_4c_2h", "4c4h": "exp_4c_4h"}


def _identity_diff(prev: dict, cur: dict) -> List[str]:
    """What differs between a calibration folder's recorded identity and this run's. Experiments
    are compared on CONTENT (sha256), not path: a moved file is the same calibration, an edited one
    is not. A setting absent from one side (added to the code later) is not a difference."""
    out = []
    pe, ce = prev.get("experiments") or {}, cur["experiments"]
    for t in sorted(set(pe) | set(ce), key=list(_EXP_FIELD).index):
        if t not in pe:
            out.append(f"{t}: not in the recorded calibration")
        elif t not in ce:
            out.append(f"{t}: recorded ({pe[t].get('path')}) but not given")
        elif pe[t].get("sha256") != ce[t]["sha256"]:
            out.append(f"{t}: content differs ({pe[t].get('path')} vs {ce[t]['path']})")
    ps, cs = prev.get("settings") or {}, cur["settings"]
    out += [f"{k}: {ps[k]!r} -> {cs[k]!r}" for k in cs if k in ps and ps[k] != cs[k]]
    return out


def resolve_calibration(cfg: AnalysisConfig, *, recompute: bool = False
                        ) -> tuple[AnalysisConfig, Optional[dict], List[str]]:
    """A calibration folder IS one set of experiments under one set of scoring settings, written
    down in its calibration.yaml. This reads that record back and holds the run to it.

      - no experiment on the command line: the recorded ones are used (and the recorded --sem),
        so `calibrate -N NAME --stages figures` redraws a calibration without retyping its files;
      - no --smoothing-dlc: the recorded one is used, else 0;
      - experiments or settings that differ from the record: the folder would end up holding fit/
        from one data set and posterior/ from another, so without --recompute the run is refused.
        With --recompute the old calibration is STALE: the orchestrator wipes the folder and
        redoes it from fit/ on (refused there when the stages asked for do not start at fit).

    Returns (cfg with its experiments and smoothing resolved, the identity to record, what differs
    from the record -- non-empty only under --recompute); identity is None for the importance
    analysis, which depends on no experiment."""
    if not cfg.is_calibration():
        cfg = dataclasses.replace(cfg, smoothing_dlc=0.0)
        return cfg, None, []
    out = cfg.output()
    p = out / CALIB_FILE
    prev = yaml.safe_load(p.read_text(encoding="utf-8")) if p.is_file() else None
    if cfg.smoothing_dlc is None:
        recorded = ((prev or {}).get("settings") or {}).get("smoothing_dlc", 0)
        cfg = dataclasses.replace(cfg, smoothing_dlc=float(recorded))
    if not cfg.experiments():
        if prev is None or not prev.get("experiments"):
            raise ValueError(f"calibration '{cfg.calib_name}': no experiment given and no {p} to "
                             f"read them from -- pass --dlc / --dle / --4c2h / --4c4h")
        rec = prev["experiments"]
        # an explicit --sem is kept (and then checked against the record); otherwise the record's
        cfg = dataclasses.replace(
            cfg, use_sem=cfg.use_sem or bool((prev.get("settings") or {}).get("use_sem", False)),
            **{_EXP_FIELD[t]: e["path"] for t, e in rec.items()})
        log("INFO", "ORC", f"calibration '{cfg.calib_name}': experiments read from {p} "
                           f"({', '.join(rec)})")
    for t, path in cfg.experiments().items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"calibration '{cfg.calib_name}': {t} file {path} not found")
    ident = {"name": cfg.calib_name, "batch_dir": str(Path(cfg.batch_dir).resolve()),
             "experiments": {t: {"path": str(Path(path).resolve()), "sha256": _sha256(path)}
                             for t, path in cfg.experiments().items()},
             "settings": cfg.scoring_settings()}
    diff = _identity_diff(prev, ident) if prev is not None else []
    if diff and not recompute:
        raise ValueError(f"{out} is a calibration on other experiments or settings:\n  - "
                         + "\n  - ".join(diff)
                         + f"\nOne folder is one calibration: pick another -N NAME, or pass "
                           f"--recompute to overwrite this one")
    return cfg, ident, diff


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
    dlc_each_side: int             # cfg.smoothing_dlc, in points of the simulated curves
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


def _merge_stages(prev: List[dict], cur: List[dict]) -> List[dict]:
    """The stage entries of run_manifest.json after this run. A run with --stages writes only the stages
    it ran, and a cached stage only says "cached": overwriting the file with that alone would lose
    what the earlier run measured (jointfit's acceptance thresholds, which `compare` reads back).
    So an entry is replaced only by a stage that actually ran (ok / error / skipped); a stage this
    run did not touch, or found cached, keeps its last recorded entry."""
    out = {e.get("name"): e for e in prev}
    for e in cur:
        if e.get("status") == "cached" and e.get("name") in out:
            continue
        out[e.get("name")] = e
    return list(out.values())


class AnalysisOrchestrator:
    """Runs the stages one after the other: loads the batch once (AnalysisContext), skips the
    stages whose results exist, writes run_manifest.json. Only the reading of the simulations
    is parallel (io/mapreduce.py)."""

    def __init__(self, cfg: AnalysisConfig, stages, *, recompute: bool = False):
        self.cfg, self.identity, self.stale = resolve_calibration(cfg, recompute=recompute)
        self.stages = list(stages)
        self.recompute = recompute
        if self.stale and self.stages and self.stages[0].name != "fit":
            # checked before anything is deleted: a wiped folder leaves these stages nothing to read
            raise ValueError(f"{self.cfg.output()}: the experiments or settings changed, so the "
                             f"calibration is redone from scratch -- run it from fit "
                             f"(--stages all), not --stages {','.join(s.name for s in self.stages)}")

    def _read_curve(self, path, kind: str, n_hours: float) -> Optional[pd.DataFrame]:
        if not path:
            return None
        curve = _validate_exp_curve(read_exp_curve(path, sem=self.cfg.use_sem), path, kind=kind)
        return _check_duration(curve, path, n_hours)

    def _build_context(self) -> AnalysisContext:
        cfg = self.cfg
        sim_dirs, dfp, fil, donors, nc = io_batch.resolve_sim_dirs(cfg.batch_dir)
        donor_list = list(cfg.donors) if cfg.donors else list(donors)
        n_hours = float(dfp["n_hours"].iloc[0])
        grid4c, fourc_channels = _prepare_fourc(cfg, sim_dirs, donor_list)
        return AnalysisContext(
            cfg=cfg, sim_dirs=sim_dirs, df_params=dfp,
            changing=io_batch.changing_params(dfp), filament=fil,
            donors=donor_list,
            n_cells=int(nc), out=cfg.output(),
            dlc_each_side=points_each_side(cfg.smoothing_dlc, dfp["dump_every"].iloc[0],
                                           "--smoothing-dlc (s), in dumps"),
            exp_dlc=self._read_curve(cfg.exp_dlc, "DLC", n_hours),
            exp_dle=self._read_curve(cfg.exp_dle, "DLE", n_hours),
            grid4c=grid4c, fourc_channels=fourc_channels,
            recompute=self.recompute,
        )

    @staticmethod
    def _recorded_stages(ctx) -> List[dict]:
        """The stages of the last run_manifest.json, [] if there is none."""
        p = ctx.out / "run_manifest.json"
        try:
            return json.loads(p.read_text()).get("stages") or [] if p.exists() else []
        except (OSError, ValueError):
            return []

    @classmethod
    def _write_manifest(cls, ctx, manifest: dict) -> None:
        stages = _merge_stages(cls._recorded_stages(ctx), manifest["stages"])
        (ctx.out / "run_manifest.json").write_text(json.dumps({**manifest, "stages": stages}, indent=2))

    def run(self) -> AnalysisContext:
        t0 = time.time()
        ctx = self._build_context()
        if self.stale and (ctx.out / CALIB_FILE).is_file():
            # wiped only once the batch and experiments have loaded, so a bad path keeps the old one
            log("WARN", "ORC", f"--recompute: {ctx.out} differs from its record, wiped and redone:"
                               "\n  - " + "\n  - ".join(self.stale))
            shutil.rmtree(ctx.out)
        ctx.out.mkdir(parents=True, exist_ok=True)
        orphans = sorted(set(ctx.df_params["uid"].astype(str)) - set(ctx.sim_dirs))
        if orphans:
            log("WARN", "ORC", f"{len(orphans)} sim(s) in params but missing on disk -> dropped")
        log("INFO", "ORC", f"{len(ctx.sim_dirs)} sims · donors={ctx.donors} · "
                           f"{len(self.stages)} stages · workers={self.cfg.n_workers} · out={ctx.out}")
        error_bar = {}
        for kind, exp in (("DLC", ctx.exp_dlc), ("DLE", ctx.exp_dle)):
            if exp is None:
                continue
            error_bar[kind.lower()] = exp.attrs["error_bar"]
            if self.cfg.use_sem and exp.attrs["error_bar"] != "sem":
                log("WARN", "ORC", f"{kind}: SEM on {exp.attrs['n_sem_rows']}/{len(exp)} rows only; "
                                   f"rows without n > 1 keep their SD")
            log("INFO", "ORC", f"{kind} error bar: {exp.attrs['error_bar']}")
        if self.identity is not None:     # written before any stage, so a crash still leaves it
            (ctx.out / CALIB_FILE).write_text(yaml.safe_dump(self.identity, sort_keys=False),
                                              encoding="utf-8")
        if ctx.fourc_channels:
            for ch in ctx.fourc_channels:
                log("INFO", "ORC", f"4C {ch['tag']}: exp intra={ch['exp'].intra:.3f} · "
                                   f"dropped {ch['exp'].dropped_mass * 100:.1f}% (non-model seqs) · row {ch['row']}")
        manifest = {"analysis": "calibration" if self.cfg.is_calibration() else "importance",
                    "name": self.cfg.calib_name, "seed": self.cfg.seed, "n_workers": self.cfg.n_workers,
                    "n_sims": len(ctx.sim_dirs), "n_orphan_sims": len(orphans),
                    "donors": ctx.donors, "error_bar": error_bar, "stages": []}

        n_sims = len(ctx.sim_dirs)
        recorded = {s["name"]: s["n_sims"] for s in self._recorded_stages(ctx) if "n_sims" in s}
        for i, stage in enumerate(self.stages):
            stage.index = i
            missing = [r for r in stage.requires(ctx) if not (ctx.out / r).exists()]
            if missing:
                log("WARN", stage.name, f"skip: needs {missing} (run the earlier stage first)")
                manifest["stages"].append({"name": stage.name, "status": "skipped", "missing": missing})
                continue
            produced = [ctx.out / p for p in stage.produces(ctx)]
            if produced and all(p.exists() for p in produced) and not self.recompute:
                log("INFO", stage.name, "already done -> skip (--recompute to redo it)")
                if recorded.get(stage.name, n_sims) != n_sims:
                    log("WARN", stage.name, f"its results come from {recorded[stage.name]} sims, the batch now "
                                            f"has {n_sims}: --recompute to read them all")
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
                self._write_manifest(ctx, manifest)
                raise
            dt = time.time() - ts
            log("DONE", stage.name, f"{res.summary}  [{dt:.1f}s]")
            manifest["stages"].append({"name": stage.name, "status": "ok",
                                       "seconds": round(dt, 1), "n_sims": n_sims, **res.metrics})

        self._write_manifest(ctx, manifest)
        log("DONE", "ORC", f"pipeline complete in {time.time() - t0:.1f}s -> run_manifest.json")
        return ctx
