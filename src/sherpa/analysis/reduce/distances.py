"""Stream DLC + DLE distance-to-WT scores. Each sim -> one score row per donor;
the per-donor score TSVs are the output (and the cache). Pareto / surrogate / plots
are downstream (inference + figures stages).

The combined `score_total` is built on a FIXED, batch-independent scale (no population
quantiles): every component is made dimensionless against an intrinsic reference -- mean
per-point chi^2, L1 area relative to the WT peak, Wasserstein area already in [0,1] -- so
the distance is comparable across batches/merges and does not drift when the sampled
population changes (active learning, re-merges). Lower = better."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch
from sherpa.analysis.engine.mapreduce import stream_map_reduce
from sherpa.analysis.reduce import dlc_kernel, dle_kernel

# A single, batch-independent ceiling so one blown-up component (a catastrophic fit)
# cannot dominate the weighted sum. Each component is ~O(1) for a good fit; this caps
# the tail at "≈50 SD² worth" before weighting.
_COMP_CAP = 50.0


def _sigmoid_soft_penalty(n_pass, target, alpha=0.5):
    return 1.0 / (1.0 + np.exp(-alpha * (target - float(n_pass))))


def _aggregate_dlc(df: pd.DataFrame, *, exp_peak: float) -> pd.DataFrame:
    """Combine the per-sim DLC components into one distance on a fixed scale:
      c_pts        = score_pts_sum / n_calib   -- mean per-point chi^2 (~1 = within 1 SD)
      c_l1         = score_l1_area / WT_peak    -- L1 mismatch relative to the WT peak level
      c_peak_time  = score_peak_time            -- already Huber of a z-score (~O(1))
      c_peak_level = score_peak_level           -- already Huber of a z-score (~O(1))
      c_crps       = score_shape_crps           -- L2 of normalised cumulative curves (~[0,1])
    Each is capped at _COMP_CAP, weighted, plus a soft feasibility penalty, then log1p."""
    df = df.copy()
    n_calib = max(int(df.filter(like="score_calib_").shape[1]), 1)
    peak = max(float(exp_peak), 1e-9)

    df["c_pts"]        = df["score_pts_sum"] / n_calib
    df["c_l1"]         = df["score_l1_area"] / peak
    df["c_peak_time"]  = df["score_peak_time"]
    df["c_peak_level"] = df["score_peak_level"]
    df["c_crps"]       = df["score_shape_crps"]

    pass_target = n_calib + 2
    df["pen_pass_soft"] = df["n_pass"].apply(lambda v: _sigmoid_soft_penalty(v, pass_target)).clip(0.0, 1.0)

    weights = {"c_pts": 0.15, "c_peak_time": 0.12, "c_peak_level": 0.12,
               "c_l1": 0.23, "c_crps": 0.28, "pen_pass_soft": 0.10}
    df["score_total_raw"] = sum(w * df[c].clip(lower=0.0, upper=_COMP_CAP) for c, w in weights.items())
    df["score_total"] = np.log1p(df["score_total_raw"])
    return df.sort_values("score_total").reset_index(drop=True)


def _aggregate_dle(df: pd.DataFrame) -> pd.DataFrame:
    """Same fixed-scale idea as _aggregate_dlc; both DLE components are already
    dimensionless: c_pts = score_pts_sum / n_calib (mean per-point chi^2), and the
    Wasserstein area between the two CDFs is in [0,1]."""
    df = df.copy()
    n_calib = max(int(df.filter(like="score_calib_").shape[1]), 1)

    df["c_pts"]  = df["score_pts_sum"] / n_calib
    df["c_wass"] = df["score_wasserstein"]
    # defensive: a non-finite component becomes a (bad) capped score, not a batch quantile
    for c in ("c_pts", "c_wass"):
        df[c] = np.where(np.isfinite(df[c]), df[c], _COMP_CAP).astype(float)

    weights = {"c_pts": 0.55, "c_wass": 0.45}
    df["score_total_raw"] = sum(w * df[c].clip(lower=0.0, upper=_COMP_CAP) for c, w in weights.items())
    df["score_total"] = np.log1p(df["score_total_raw"])
    return df.sort_values("score_total").reset_index(drop=True)


def main(batch_dir, *, exp_dlc, exp_dle, output_dir=None, n_threads=8,
         crosslinkers=None, fit_method="pchip", smooth_k=None,
         time_sd=0.05, sd_floor=None, recompute=False):
    """exp_dlc / exp_dle: paths to the WT experimental TSVs (time_hour/time_frac/mean/sd).
    Writes dlc_calibration_<donor>_scores.tsv + dle_calibration_<donor>_scores.tsv.

    sd_floor: floor on the experimental SD used in the per-point chi^2. A 0 / tiny SD
    makes chi^2 explode, so the default (None) is data-adaptive -- 5% of each WT curve's
    peak; pass an explicit value to override with an absolute floor."""
    batch_dir = Path(batch_dir).expanduser().resolve()
    sim_dirs, df_params, filament, donors, n_cells, n_tp = io_batch.resolve_sim_dirs(batch_dir)
    ignore = {"uid", "n_cells", "capture_every"}
    pcols = [c for c in df_params.columns if c not in ignore and df_params[c].nunique(dropna=True) > 1]

    out = Path(output_dir) if output_dir is not None else (batch_dir / "analysis" / "calibration")
    out.mkdir(parents=True, exist_ok=True)

    exp_dlc_df = pd.read_csv(exp_dlc, sep="\t")
    exp_dle_df = pd.read_csv(exp_dle, sep="\t")

    # Data-adaptive SD floor (batch-independent: depends only on the fixed WT curves).
    dlc_peak = float(exp_dlc_df["mean"].max())
    dle_peak = float(exp_dle_df["mean"].max())
    dlc_sd_floor = float(sd_floor) if sd_floor is not None else 0.05 * dlc_peak
    dle_sd_floor = float(sd_floor) if sd_floor is not None else 0.05 * dle_peak

    uids = sorted(set(df_params["uid"]) & set(sim_dirs))
    sd = {u: sim_dirs[u] for u in uids}
    dfp_i = df_params.set_index("uid", drop=False)
    items = {u: dfp_i.loc[u].to_dict() for u in uids}
    print(f"[DIST] {len(uids)} sims  donors={donors}  sd_floor(dlc/dle)={dlc_sd_floor:.3g}/{dle_sd_floor:.3g}", flush=True)

    if recompute or not (out / f"dlc_calibration_{donors[0]}_scores.tsv").is_file():
        df_dlc = stream_map_reduce(
            sim_dirs=sd, filament=filament, donors=donors, what=["dlc"],
            reduce_fn=dlc_kernel.reduce_dlc, items=items,
            ctx={"exp_dlc": exp_dlc_df, "param_cols": pcols, "donors": donors,
                 "crosslinkers": crosslinkers, "fit_method": fit_method,
                 "smooth_k": smooth_k, "time_sd": time_sd, "sd_floor": dlc_sd_floor},
            n_threads=n_threads, desc="[dlc]")
        for donor, g in df_dlc.groupby("donor"):
            p = out / f"dlc_calibration_{donor}_scores.tsv"
            _aggregate_dlc(g, exp_peak=dlc_peak).to_csv(p, sep="\t", index=False)
            print(f"[DIST] wrote {p.name} ({len(g)} sims)", flush=True)
    else:
        print("[DIST] DLC up-to-date (recompute=True to force).", flush=True)

    if recompute or not (out / f"dle_calibration_{donors[0]}_scores.tsv").is_file():
        df_dle = stream_map_reduce(
            sim_dirs=sd, filament=filament, donors=donors, what=["ecdf"],
            reduce_fn=dle_kernel.reduce_dle, items=items,
            ctx={"exp_dle": exp_dle_df, "param_cols": pcols, "donors": donors, "sd_floor": dle_sd_floor},
            n_threads=n_threads, desc="[dle]")
        for donor, g in df_dle.groupby("donor"):
            p = out / f"dle_calibration_{donor}_scores.tsv"
            _aggregate_dle(g).to_csv(p, sep="\t", index=False)
            print(f"[DIST] wrote {p.name} ({len(g)} sims)", flush=True)
    else:
        print("[DIST] DLE up-to-date (recompute=True to force).", flush=True)

    print("[DIST] done.", flush=True)
