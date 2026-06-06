"""Stream DLC + DLE distance-to-WT scores. Each sim -> one score row per donor;
the per-donor score TSVs are the output (and the cache). Pareto / surrogate / plots
are downstream (inference + figures stages)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch
from sherpa.analysis.engine.mapreduce import stream_map_reduce
from sherpa.analysis.reduce import dlc_kernel, dle_kernel


def _sigmoid_soft_penalty(n_pass, target, alpha=0.5):
    return 1.0 / (1.0 + np.exp(-alpha * (target - float(n_pass))))


def _aggregate_dlc(df: pd.DataFrame) -> pd.DataFrame:
    """p95-normalise components, soft n_pass penalty, weighted total, log1p, rank."""
    df = df.copy()
    to_norm = ["score_pts_sum", "score_peak_time", "score_peak_level", "score_l1_area", "score_shape_crps"]
    for col in to_norm:
        p95 = df[col].quantile(0.95)
        df[col + "_norm"] = df[col] / p95 if (np.isfinite(p95) and p95 > 0) else df[col]
    pass_target = int(df.filter(like="score_calib_").shape[1]) + 2
    df["pen_pass_soft"] = df["n_pass"].apply(lambda v: _sigmoid_soft_penalty(v, pass_target)).clip(0.0, 1.0)
    weights = {"score_pts_sum_norm": 0.15, "score_peak_time_norm": 0.12, "score_peak_level_norm": 0.12,
               "score_l1_area_norm": 0.23, "score_shape_crps_norm": 0.28, "pen_pass_soft": 0.10}
    df["score_total_raw"] = sum(w * df[c] for c, w in weights.items())
    p99 = df["score_total_raw"].quantile(0.99)
    if np.isfinite(p99) and p99 > 0:
        df["score_total_raw"] = np.minimum(df["score_total_raw"], p99)
    df["score_total"] = np.log1p(df["score_total_raw"])
    return df.sort_values("score_total").reset_index(drop=True)


def _aggregate_dle(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["score_pts_sum", "score_wasserstein"]:
        p95 = df[col].quantile(0.95)
        nc = col + "_norm"
        df[nc] = df[col] / p95 if (np.isfinite(p95) and p95 > 0) else df[col]
        q95 = df[nc].quantile(0.95)
        df[nc] = np.where(np.isfinite(df[nc]), df[nc], q95).astype(float)
    weights = {"score_pts_sum_norm": 0.55, "score_wasserstein_norm": 0.45}
    df["score_total_raw"] = sum(w * df[c] for c, w in weights.items())
    p99 = df["score_total_raw"].quantile(0.99)
    if np.isfinite(p99) and p99 > 0:
        df["score_total_raw"] = np.minimum(df["score_total_raw"], p99)
    df["score_total"] = np.log1p(df["score_total_raw"])
    return df.sort_values("score_total").reset_index(drop=True)


def main(batch_dir, *, exp_dlc, exp_dle, output_dir=None, n_threads=8,
         crosslinkers=None, fit_method="pchip", smooth_k=None,
         time_sd=0.05, sd_floor=0.0, recompute=False):
    """exp_dlc / exp_dle: paths to the WT experimental TSVs (time_hour/time_frac/mean/sd).
    Writes dlc_calibration_<donor>_scores.tsv + dle_calibration_<donor>_scores.tsv."""
    batch_dir = Path(batch_dir).expanduser().resolve()
    sim_dirs, df_params, filament, donors, n_cells, n_tp = io_batch.resolve_sim_dirs(batch_dir)
    ignore = {"uid", "n_cells", "capture_every"}
    pcols = [c for c in df_params.columns if c not in ignore and df_params[c].nunique(dropna=True) > 1]

    out = Path(output_dir) if output_dir is not None else (batch_dir / "analysis" / "calibration")
    out.mkdir(parents=True, exist_ok=True)

    exp_dlc_df = pd.read_csv(exp_dlc, sep="\t")
    exp_dle_df = pd.read_csv(exp_dle, sep="\t")

    uids = sorted(set(df_params["uid"]) & set(sim_dirs))
    sd = {u: sim_dirs[u] for u in uids}
    dfp_i = df_params.set_index("uid", drop=False)
    items = {u: dfp_i.loc[u].to_dict() for u in uids}
    print(f"[DIST] {len(uids)} sims  donors={donors}", flush=True)

    if recompute or not (out / f"dlc_calibration_{donors[0]}_scores.tsv").is_file():
        df_dlc = stream_map_reduce(
            sim_dirs=sd, filament=filament, donors=donors, what=["dlc"],
            reduce_fn=dlc_kernel.reduce_dlc, items=items,
            ctx={"exp_dlc": exp_dlc_df, "param_cols": pcols, "donors": donors,
                 "crosslinkers": crosslinkers, "fit_method": fit_method,
                 "smooth_k": smooth_k, "time_sd": time_sd, "sd_floor": sd_floor},
            n_threads=n_threads, desc="[dlc]")
        for donor, g in df_dlc.groupby("donor"):
            p = out / f"dlc_calibration_{donor}_scores.tsv"
            _aggregate_dlc(g).to_csv(p, sep="\t", index=False)
            print(f"[DIST] wrote {p.name} ({len(g)} sims)", flush=True)
    else:
        print("[DIST] DLC up-to-date (recompute=True to force).", flush=True)

    if recompute or not (out / f"dle_calibration_{donors[0]}_scores.tsv").is_file():
        df_dle = stream_map_reduce(
            sim_dirs=sd, filament=filament, donors=donors, what=["ecdf"],
            reduce_fn=dle_kernel.reduce_dle, items=items,
            ctx={"exp_dle": exp_dle_df, "param_cols": pcols, "donors": donors, "sd_floor": sd_floor},
            n_threads=n_threads, desc="[dle]")
        for donor, g in df_dle.groupby("donor"):
            p = out / f"dle_calibration_{donor}_scores.tsv"
            _aggregate_dle(g).to_csv(p, sep="\t", index=False)
            print(f"[DIST] wrote {p.name} ({len(g)} sims)", flush=True)
    else:
        print("[DIST] DLE up-to-date (recompute=True to force).", flush=True)

    print("[DIST] done.", flush=True)
