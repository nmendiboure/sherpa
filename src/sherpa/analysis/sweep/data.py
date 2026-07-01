"""Load a parameter-sweep batch into ONE tidy table (params x metrics), reusing the
analysis pipeline's own reducers so a sweep can never drift from the calibration run.

A "sweep" here is any batch where a handful of design parameters vary on a grid --
kon/koff1 today, r_dext/r_off2 or r_recomb/... tomorrow. This module answers exactly
one question: "give me a DataFrame with one row per sim, columns = the varying params +
every scalar metric (+ the DLC/DLE fit distances if calibrate has run)". Nothing else --
all drawing lives in sweep.plots, every named study in sweep.recipes.

The metric math is NOT re-implemented here: we call the same M.reduce_metrics the
behaviour stage streams, and if that stage already ran we just read its cached
metrics_table.tsv. So a sweep figure and a calibration figure are always the same numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

import sherpa.utils as utils
import sherpa.analysis.io.batch as io_batch
from sherpa.analysis.io.mapreduce import stream_map_reduce
from sherpa.analysis.pipeline import metrics as M

# columns that are never metrics (design params + bookkeeping)
_META = {"uid", "n_cells", "n_timepoints", "capture_every", "seed_zero", "donor",
         "crosslinker", "value"}


def _metrics_table(batch_dir, sim_dirs, df_params, changing, filament, donors,
                   n_cells, n_threads, recompute) -> pd.DataFrame:
    """Read the behaviour stage's cached table if present, else stream it fresh.

    Same call the behaviour stage makes -- one row per sim, ~130 metric columns."""
    cache = Path(batch_dir) / "analysis" / "behaviour" / "metrics_table.tsv"
    if cache.is_file() and not recompute:
        return pd.read_csv(cache, sep="\t", dtype={"uid": str})
    uids = sorted(set(df_params["uid"]) & set(sim_dirs))
    dfp_i = df_params.set_index("uid", drop=False)
    return stream_map_reduce(
        sim_dirs={u: sim_dirs[u] for u in uids}, filament=filament, donors=donors,
        what=["stats", "dloops"], reduce_fn=M.reduce_metrics,
        items={u: dfp_i.loc[u].to_dict() for u in uids},
        ctx={"changing": changing, "donors": donors, "n_cells": n_cells},
        n_threads=n_threads, desc="[sweep]")


def _read_scores(analysis_dir, donor) -> Optional[pd.DataFrame]:
    """calibrate's per-uid distances to WT for one donor (d_dlc and/or d_dle), whichever ran.
    Tolerant: DLC-only or DLE-only calibrate runs still return their column."""
    cal = Path(analysis_dir) / "calibrate"
    frames = []
    p_dlc = cal / f"dlc_scores_{donor}.tsv"
    if p_dlc.is_file():
        a = pd.read_csv(p_dlc, sep="\t", dtype={"uid": str})
        frames.append(a[["uid", "d_dlc"] + (["crosslinker"] if "crosslinker" in a.columns else [])])
    p_dle = cal / f"dle_scores_{donor}.tsv"
    if p_dle.is_file():
        b = pd.read_csv(p_dle, sep="\t", dtype={"uid": str})
        frames.append(b[["uid", "d_dle"]])
    if not frames:
        return None
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on="uid", how="outer")
    return out


@dataclass
class SweepData:
    """One resolved sweep: the tidy table + the batch metadata every drawer needs.

    df          one row per sim: changing params + metrics (+ d_dlc/d_dle if scored).
    changing    names of the parameters that actually vary in this batch.
    """
    df: pd.DataFrame
    changing: List[str]
    filament: str
    donors: List[str]
    n_cells: int
    batch_dir: Path
    analysis_dir: Path
    scored: bool = False
    derived: List[str] = field(default_factory=list)
    dt_seconds: Optional[float] = None   # integration step (s); event times are in STEPS

    # ---- construction -----------------------------------------------------
    @classmethod
    def load(cls, batch_dir, *, donors: Optional[Sequence[str]] = None,
             n_threads: int = 8, recompute: bool = False,
             with_scores: bool = True) -> "SweepData":
        sim_dirs, dfp, fil, batch_donors, n_cells, _ntp = io_batch.resolve_sim_dirs(batch_dir)
        dt_seconds = float(dfp["dt"].iloc[0]) if ("dt" in dfp.columns and len(dfp)) else None
        donors = list(donors) if donors else list(batch_donors)
        changing = io_batch.changing_params(dfp)
        df = _metrics_table(batch_dir, sim_dirs, dfp, changing, fil, donors,
                            n_cells, n_threads, recompute)
        # the streamed table may not carry the design params -- attach them
        if not all(p in df.columns for p in changing):
            df = df.merge(dfp[["uid"] + changing], on="uid", how="left")
        analysis_dir = Path(batch_dir) / "analysis"
        scored = False
        if with_scores:
            s = _read_scores(analysis_dir, donors[0])
            if s is not None:
                df = df.merge(s, on="uid", how="left")
                scored = True
        return cls(df=df, changing=changing, filament=fil, donors=donors,
                   n_cells=int(n_cells), batch_dir=Path(batch_dir),
                   analysis_dir=analysis_dir, scored=scored, dt_seconds=dt_seconds)

    # ---- derived columns (return the column name, chainable) --------------
    def ratio(self, num: str, den: str, name: Optional[str] = None) -> str:
        """num/den (e.g. kon/koff1). The iso-contours of a rate pair live on this axis."""
        name = name or f"{num}_over_{den}"
        self.df[name] = self.df[num] / self.df[den].replace(0, np.nan)
        self.derived.append(name)
        return name

    def occupancy(self, on: str, off: str, name: str = "occupancy") -> str:
        """Two-state duty cycle theta = on/(on+off): the filament-saturation axis."""
        s = self.df[on] + self.df[off]
        self.df[name] = self.df[on] / s.replace(0, np.nan)
        self.derived.append(name)
        return name

    def turnover(self, on: str, off: str, name: str = "turnover") -> str:
        """on+off = 1/relaxation-time: the absolute-speed axis orthogonal to occupancy.
        Colouring a theta-collapse by this exposes any kinetic (non-equilibrium) control."""
        self.df[name] = self.df[on] + self.df[off]
        self.derived.append(name)
        return name

    def to_minutes(self, metric: str, name: Optional[str] = None) -> Optional[str]:
        """Rescale a STEP-unit time metric to minutes (t_min = t_steps * dt/60) as a derived
        column; returns its name, or None if dt is unknown or the metric is absent (so the
        caller can fall back to plotting the raw-step metric)."""
        if metric not in self.df.columns or self.dt_seconds is None:
            return None
        name = name or f"{metric}__min"
        self.df[name] = self.df[metric] * (self.dt_seconds / 60.0)
        self.derived.append(name)
        return name

    # ---- introspection ----------------------------------------------------
    def is_log(self, param: str) -> bool:
        return param in utils.LOG_PARAMS

    def metrics(self) -> List[str]:
        """Every column that is a metric (not a param, derived axis, or bookkeeping)."""
        skip = _META | set(self.changing) | set(self.derived)
        return [c for c in self.df.columns
                if c not in skip and pd.api.types.is_numeric_dtype(self.df[c])]

    def require(self, cols: Sequence[str]) -> None:
        """Fail loud with candidate suggestions if a requested column is absent."""
        missing = [c for c in cols if c not in self.df.columns]
        if missing:
            import difflib
            hints = {m: difflib.get_close_matches(m, self.df.columns, n=3) for m in missing}
            raise KeyError(f"column(s) not in sweep table: {missing}\n"
                           f"closest matches: {hints}\n"
                           f"(list all with SweepData.metrics())")
