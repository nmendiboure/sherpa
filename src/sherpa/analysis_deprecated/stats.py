from __future__ import annotations

import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from tqdm import tqdm

import sherpa.analysis.loader as loader
import sherpa.utils as utils

mpl.rcParams.update(utils.MPL_CARLITO_FONT)

# ---------------------------------------------------------------------
# Key metrics (phase-structured, then flattened)
# ---------------------------------------------------------------------

KEY_METRICS_FAMILIES = {
    # -------------------------
    # D-loop load / formation
    # -------------------------

    "DLOOP LOAD EFFICIENCY (HOM)": [
        "hom__dloop__cellpos_rate__raw__logit",
        "hom__dloop__count__per_cell__mean",
        "hom__dloop__count__per_pos_cell__mean",
    ],

    "DLOOP LOAD EFFICIENCY (HET)": [
        "het__dloop__cellpos_rate__raw__logit",
        "het__dloop__count__per_cell__mean",
        "het__dloop__count__per_pos_cell__mean",
    ],

    # -------------------------
    # D-loop speed (timing)
    # -------------------------

    "DLOOP LOAD SPEED (HOM)": [
        "hom__dloop__time_creation__event__median",
        "hom__dloop__time_creation__event__q10",
        "hom__dloop__time_creation__event__q90",
        "hom__time__delta_creation-microhomology__event__median",
    ],

    "DLOOP LOAD SPEED (HET)": [
        "het__dloop__time_creation__event__median",
        "het__dloop__time_creation__event__q10",
        "het__dloop__time_creation__event__q90",
        "het__time__delta_creation-microhomology__event__median",
    ],

    # -------------------------
    # Hom/Het balance (composition)
    # (keep only HOM; HET is redundant)
    # -------------------------

    "DLOOP HOM/HET BALANCE": [
        "global__dloop__cellpos_frac_hom__cond_dloop__rate",
        "global__dloop__event_frac_hom__raw__logit",
    ],

    # -------------------------
    # Size distributions (event-level)
    # -------------------------

    "DLOOP SIZE (HOM)": [
        "hom__dloop__size__event__median",
        "hom__dloop__size__event__q10",
        "hom__dloop__size__event__q90",
        "hom__dloop__size__corr_fp_event__median",
        "hom__dloop__size__excess_min_event__median",
    ],

    "DLOOP SIZE (HET)": [
        "het__dloop__size__event__median",
        "het__dloop__size__event__q10",
        "het__dloop__size__event__q90",
        "het__dloop__size__corr_fp_event__median",
        "het__dloop__size__excess_min_event__median",
    ],

    # -------------------------
    # Stability / occupancy
    # -------------------------

    "DLOOP STABILITY": [
        "global__dloop__stay__event__mean",
        "global__dloop__stay__event__median",
        "global__dloop__stay__event__q10",
        "global__dloop__stay__event__q90",
    ],

    # -------------------------
    # Recomb efficiency
    # -------------------------

    "RECOMB EFFICIENCY (HOM)": [
        "hom__recomb__cellpos_rate__raw__logit",
        "hom__recomb__cellpos_rate__cond_dloop__rate",
    ],

    "RECOMB EFFICIENCY (HET)": [
        "het__recomb__cellpos_rate__raw__logit",
        "het__recomb__cellpos_rate__cond_dloop__rate",
    ],

    # -------------------------
    # Recomb timing
    # -------------------------

    "1st DLOOP TO RECOMB TIME (HOM)": [
        "hom__time__delta_recomb-1st_dloop__cell__median",
        "hom__time__delta_recomb-1st_dloop__cell__q10",
        "hom__time__delta_recomb-1st_dloop__cell__q90",
    ],

    "1st DLOOP TO RECOMB TIME (HET)": [
        "het__time__delta_recomb-1st_dloop__cell__median",
        "het__time__delta_recomb-1st_dloop__cell__q10",
        "het__time__delta_recomb-1st_dloop__cell__q90",
    ],

    "DLOOP TO RECOMB TIME": [
        "global__time__delta_recomb-creation__event__median",
        "global__time__delta_recomb-creation__event__q10",
        "global__time__delta_recomb-creation__event__q90",
    ]
}


# ---------------------------------------------------------------------
# Naming helpers
# ---------------------------------------------------------------------

def _sanitize_token(x: str) -> str:
    x = str(x).replace("/", "_").replace(" ", "_")
    x = re.sub(r"[^A-Za-z0-9_\-]+", "_", x)
    x = re.sub(r"_+", "_", x).strip("_")
    return x


# ---------------------------------------------------------------------
# Small numeric helpers (intentionally minimal)
# ---------------------------------------------------------------------

def to_float_array(x: pd.Series | np.ndarray) -> np.ndarray:
    if isinstance(x, pd.Series):
        arr = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    else:
        arr = np.asarray(x, dtype=float)
    return np.where(np.isfinite(arr), arr, np.nan)


def safe_sum(arr: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    return float(np.nansum(arr))


def safe_mean(arr: np.ndarray) -> float:
    if arr.size == 0 or np.isnan(arr).all():
        return float("nan")
    return float(np.nanmean(arr))


def safe_median(arr: np.ndarray) -> float:
    if arr.size == 0 or np.isnan(arr).all():
        return float("nan")
    return float(np.nanmedian(arr))


def safe_q(arr: np.ndarray, q: float) -> float:
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.quantile(arr, q))


def safe_rate(n: float, d: float) -> float:
    d = float(d)
    if d <= 0:
        return float("nan")
    return float(n) / d


def safe_div(num: float, den: float) -> float:
    try:
        num = float(num)
        den = float(den)
    except Exception:
        return float("nan")
    if not np.isfinite(num) or not np.isfinite(den) or den <= 0.0:
        return float("nan")
    return num / den


def clip01(x: float) -> float:
    if x is None or not np.isfinite(x):
        return float("nan")
    return float(np.clip(float(x), 0.0, 1.0))


def safe_logit(p: float, *, eps: float) -> float:
    if p is None or not np.isfinite(p):
        return float("nan")
    p = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log(p / (1.0 - p)))


def row_or_empty(df: pd.DataFrame, row_name: str) -> np.ndarray:
    if df is None or row_name not in df.index:
        return np.array([], dtype=float)
    return to_float_array(df.loc[row_name, :])

def col_or_empty(df: pd.DataFrame, col_name: str) -> np.ndarray:
    if df is None or col_name not in df.columns:
        return np.array([], dtype=float)
    return to_float_array(df[col_name])


def mask_by_count(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    if values.size == 0 or counts.size == 0:
        return values
    out = np.array(values, dtype=float, copy=True)
    out = np.where(counts > 0, out, np.nan)
    return out


# ---------------------------------------------------------------------
# Per-UID summarization (everything explicit here)
# ---------------------------------------------------------------------

def process_single_uid(
    uid: int,
    df_cell_stats: pd.DataFrame,
    df_dloops_details: pd.DataFrame,
    df_params: pd.DataFrame,
    changing_params: Sequence[str],
    donors: Sequence[str],
    n_cells_meta: int,
) -> Tuple[int, Dict[str, float]]:
    """
    """
    rec: Dict[str, float] = {}

    # =====================================================================
    # PARAMETERS
    # =====================================================================
    p_row = df_params.loc[df_params["uid"].astype(str) == str(uid)]
    if p_row.empty:
        return uid, {}

    for p in changing_params:
        if p in p_row.columns:
            rec[p] = float(p_row[p].iloc[0])

    n_cells = (
        int(df_cell_stats.shape[1])
        if (df_cell_stats is not None and df_cell_stats.shape[1] > 0)
        else int(n_cells_meta)
    )
    rec["n_cells"] = float(n_cells)
    eps_cells = 1.0 / max(2.0 * float(n_cells), 2.0)

    dloop_min_size = (
        float(p_row["dloop_min_size"].iloc[0])
        if "dloop_min_size" in p_row.columns else float("nan")
    )
    mm_gap = float(p_row["mm_gap"].iloc[0]) if "mm_gap" in p_row.columns else float("nan")
    ksize = float(df_params["ksize"].iloc[0]) if "ksize" in df_params.columns else float("nan")
    # Smallest viable D-loop size: a fragment must reach dloop_min_size
    # before kdloop can fire, so D-loops are anchored at >= that bound.
    base_min = max(ksize + mm_gap, dloop_min_size)

    # =====================================================================
    # CELL-LEVEL (df_cell_stats): intensity + cellpos rates (+ conditionals)
    # =====================================================================
    n_dloop_arr = row_or_empty(df_cell_stats, "n_dloops")
    if n_dloop_arr.size == 0:
        return uid, rec

    n_hom_arr           = row_or_empty(df_cell_stats, "n_homologous_dloops")
    n_het_arr           = row_or_empty(df_cell_stats, "n_heterologous_dloops")
    t_1st_dloop_arr     = row_or_empty(df_cell_stats, "t_1st_dloop")
    t_1st_het_dloop_arr = row_or_empty(df_cell_stats, "t_1st_heterologous_dloop")
    t_1st_hom_dloop_arr = row_or_empty(df_cell_stats, "t_1st_homologous_dloop")
    t_rec_arr           = row_or_empty(df_cell_stats, "t_recombination")

    same_len_hom = (n_hom_arr.size == n_dloop_arr.size) and (n_hom_arr.size > 0)
    same_len_het = (n_het_arr.size == n_dloop_arr.size) and (n_het_arr.size > 0)
    same_len_rec = (t_rec_arr.size == n_dloop_arr.size) and (t_rec_arr.size > 0)

    mask_dloop_pos  = np.isfinite(n_dloop_arr) & (n_dloop_arr > 0)
    mask_hom_pos    = (np.isfinite(n_hom_arr) & (n_hom_arr > 0)) if same_len_hom else np.zeros_like(n_dloop_arr, dtype=bool)
    mask_het_pos    = (np.isfinite(n_het_arr) & (n_het_arr > 0)) if same_len_het else np.zeros_like(n_dloop_arr, dtype=bool)
    mask_rec_pos    = (np.isfinite(t_rec_arr) & (t_rec_arr > 0)) if same_len_rec else np.zeros_like(n_dloop_arr, dtype=bool)

    # ---------------- D-loop intensity (cell-level) ----------------
    n_dloop_count = safe_sum(n_dloop_arr)
    n_dloop_pos_cells = int(np.count_nonzero(mask_dloop_pos))

    rec["global__dloop__count__raw__total"] = float(n_dloop_count)
    rec["global__dloop__count__per_cell__mean"] = safe_mean(n_dloop_arr)
    rec["global__dloop__count__per_cell__median"] = safe_median(n_dloop_arr)

    rec["global__dloop__n_pos_cells__raw__count"] = float(n_dloop_pos_cells)
    rec["global__dloop__cellpos_rate__raw__rate"] = safe_rate(n_dloop_pos_cells, n_cells)
    rec["global__dloop__cellpos_rate__raw__logit"] = safe_logit(rec["global__dloop__cellpos_rate__raw__rate"], eps=eps_cells)

    rec["global__dloop__count__per_pos_cell__mean"] = safe_div(n_dloop_count, n_dloop_pos_cells)
    rec["global__dloop__count__per_pos_cell__median"] = safe_median(n_dloop_arr[mask_dloop_pos])

    # ---------------- Hom / Het (cellpos + intensity) ----------------
    n_hom_pos_cells = 0
    n_het_pos_cells = 0

    if same_len_hom:
        n_hom_count = safe_sum(n_hom_arr)
        n_hom_pos_cells = int(np.count_nonzero(mask_hom_pos))

        rec["hom__dloop__count__raw__total"] = float(n_hom_count)
        rec["hom__dloop__count__per_cell__mean"] = safe_mean(n_hom_arr)

        rec["hom__dloop__n_pos_cells__raw__count"] = float(n_hom_pos_cells)
        rec["hom__dloop__cellpos_rate__raw__rate"] = safe_rate(n_hom_pos_cells, n_cells)
        rec["hom__dloop__cellpos_rate__raw__logit"] = safe_logit(rec["hom__dloop__cellpos_rate__raw__rate"], eps=eps_cells)

        rec["hom__dloop__count__per_pos_cell__mean"] = safe_div(n_hom_count, n_hom_pos_cells)
        rec["hom__dloop__count__per_pos_cell__median"] = safe_median(n_hom_arr[mask_hom_pos])

    if same_len_het:
        n_het_count = safe_sum(n_het_arr)
        n_het_pos_cells = int(np.count_nonzero(mask_het_pos))

        rec["het__dloop__count__raw__total"]            = float(n_het_count)
        rec["het__dloop__count__per_cell__mean"]        = safe_mean(n_het_arr)

        rec["het__dloop__n_pos_cells__raw__count"]      = float(n_het_pos_cells)
        rec["het__dloop__cellpos_rate__raw__rate"]      = safe_rate(n_het_pos_cells, n_cells)
        rec["het__dloop__cellpos_rate__raw__logit"]     = safe_logit(rec["het__dloop__cellpos_rate__raw__rate"], eps=eps_cells)

        rec["het__dloop__count__per_pos_cell__mean"]    = safe_div(n_het_count, n_het_pos_cells)
        rec["het__dloop__count__per_pos_cell__median"]  = safe_median(n_het_arr[mask_het_pos])

    # ---------------- Cell-level hom/het fractions among D-loop-positive cells ----------------
    if n_dloop_pos_cells > 0:
        if "hom__dloop__n_pos_cells__raw__count" in rec:
            rec["global__dloop__cellpos_frac_hom__cond_dloop__rate"] = \
        clip01(safe_div(float(n_hom_pos_cells), float(n_dloop_pos_cells)))

        if "het__dloop__n_pos_cells__raw__count" in rec:
            rec["global__dloop__cellpos_frac_het__cond_dloop__rate"] = \
        clip01(safe_div(float(n_het_pos_cells), float(n_dloop_pos_cells)))

    # ---------------- Recombination (cell-level): global + conditional on D-loop ----------------
    n_rec_pos_cells = int(np.count_nonzero(mask_rec_pos))
    rec["global__recomb__cellpos_rate__raw__rate"]              = safe_rate(n_rec_pos_cells, n_cells)
    rec["global__recomb__cellpos_rate__raw__logit"]             = safe_logit(rec["global__recomb__cellpos_rate__raw__rate"], eps=eps_cells)
    rec["global__recomb__cellpos_rate__cond_dloop__rate"]       = clip01(safe_div(float(n_rec_pos_cells), float(n_dloop_pos_cells)))

    delta_t_rec_1dlp = t_rec_arr[mask_rec_pos] - t_1st_dloop_arr[mask_rec_pos]
    rec["global__time__delta_recomb-1st_dloop__cell__median"]  = safe_median(delta_t_rec_1dlp)
    rec["global__time__delta_recomb-1st_dloop__cell__q10"]     = safe_q(delta_t_rec_1dlp, 0.10)
    rec["global__time__delta_recomb-1st_dloop__cell__q90"]     = safe_q(delta_t_rec_1dlp, 0.90)

    # ---------------- Recombination (cell-level): hom/het and per-donor splits ----------------
    recomb_donor_row = (
        df_cell_stats.loc["recomb_donor", :]
        if (df_cell_stats is not None and "recomb_donor" in df_cell_stats.index)
        else None
    )
    if recomb_donor_row is not None and mask_rec_pos.size == n_dloop_arr.size:
        rec_donor_arr = recomb_donor_row.astype(str).to_numpy()

        # Convention: donor == "H" means heterologous recombination
        mask_rec_het = mask_rec_pos & (rec_donor_arr == "H")
        mask_rec_hom = mask_rec_pos & (rec_donor_arr != "H")

        n_rec_het_cells = int(np.count_nonzero(mask_rec_het))
        n_rec_hom_cells = int(np.count_nonzero(mask_rec_hom))

        rec["het__recomb__cellpos_rate__raw__rate"]             = safe_rate(n_rec_het_cells, n_cells)
        rec["het__recomb__cellpos_rate__raw__logit"]            = safe_logit(rec["het__recomb__cellpos_rate__raw__rate"], eps=eps_cells)
        rec["het__recomb__cellpos_rate__cond_dloop__rate"]      = clip01(safe_div(n_rec_het_cells, n_dloop_pos_cells))

        delta_t_het_rec_1dlp = t_rec_arr[mask_rec_het] - t_1st_het_dloop_arr[mask_rec_het]
        rec["het__time__delta_recomb-1st_dloop__cell__median"] = safe_median(delta_t_het_rec_1dlp)
        rec["het__time__delta_recomb-1st_dloop__cell__q10"]    = safe_q(delta_t_het_rec_1dlp, 0.10)
        rec["het__time__delta_recomb-1st_dloop__cell__q90"]    = safe_q(delta_t_het_rec_1dlp, 0.90)

        rec["hom__recomb__cellpos_rate__raw__rate"]             = safe_rate(n_rec_hom_cells, n_cells)
        rec["hom__recomb__cellpos_rate__raw__logit"]            = safe_logit(rec["hom__recomb__cellpos_rate__raw__rate"], eps=eps_cells)
        rec["hom__recomb__cellpos_rate__cond_dloop__rate"]      = clip01(safe_div(n_rec_hom_cells, n_dloop_pos_cells))

        delta_t_hom_rec_1dlp = t_rec_arr[mask_rec_hom] - t_1st_hom_dloop_arr[mask_rec_hom]
        rec["hom__time__delta_recomb-1st_dloop__cell__median"] = safe_median(delta_t_hom_rec_1dlp)
        rec["hom__time__delta_recomb-1st_dloop__cell__q10"]    = safe_q(delta_t_hom_rec_1dlp, 0.10)
        rec["hom__time__delta_recomb-1st_dloop__cell__q90"]    = safe_q(delta_t_hom_rec_1dlp, 0.90)

        # Per-donor recombination rates (+ conditional on donor-specific D-loop-positive cells)
        for d in donors:
            d_str = str(d)
            sc = f"donor__{_sanitize_token(d_str)}"

            mask_rec_d = mask_rec_pos & (rec_donor_arr == d_str)
            n_rec_d_cells = int(np.count_nonzero(mask_rec_d))

            rec[f"{sc}__recomb__cellpos_rate__raw__rate"]  = safe_rate(n_rec_d_cells, n_cells)
            rec[f"{sc}__recomb__cellpos_rate__raw__logit"] = safe_logit(rec[f"{sc}__recomb__cellpos_rate__raw__rate"], eps=eps_cells)

            delta_t_d_rec_1dlp = t_rec_arr[mask_rec_d] - t_1st_dloop_arr[mask_rec_d]
            rec[f"{sc}__time__delta_recomb-1st_dloop__cell__median"] = safe_median(delta_t_d_rec_1dlp)
            rec[f"{sc}__time__delta_recomb-1st_dloop__cell__q10"]    = safe_q(delta_t_d_rec_1dlp, 0.10)
            rec[f"{sc}__time__delta_recomb-1st_dloop__cell__q90"]    = safe_q(delta_t_d_rec_1dlp, 0.90)

            dn_arr = row_or_empty(df_cell_stats, f"{d_str}_n_dloops")
            if dn_arr.size == n_dloop_arr.size:
                # NOTE: currently conditional denominator is global n_dloop_pos_cells (kept as-is to preserve metrics)
                rec[f"{sc}__recomb__cellpos_rate__cond_dloop__rate"] = clip01(safe_div(n_rec_d_cells, n_dloop_pos_cells))

    # =====================================================================
    # EVENT-LEVEL (df_dloops_details): size/stay/time + event composition
    # =====================================================================
    if df_dloops_details is not None and not df_dloops_details.empty:
        dlp = df_dloops_details
        n_events = int(dlp.shape[0])

        # Preload arrays once
        size_evt            = to_float_array(dlp["size"]) if "size" in dlp.columns else None
        stay_evt            = to_float_array(dlp["period"]) if "period" in dlp.columns else None
        t_creation_evt      = to_float_array(dlp["t_creation"]) if "t_creation" in dlp.columns else None
        t_mh_evt            = to_float_array(dlp["t_microhomology"]) if "t_microhomology" in dlp.columns else None
        t_recomb_evt_full        = to_float_array(dlp["t_recombination"]) if "t_recombination" in dlp.columns else None

        # ---------------- Global size distribution + load ----------------
        if size_evt is not None:
            size_mean       = safe_mean(size_evt)
            size_median     = safe_median(size_evt)
            size_q10        = safe_q(size_evt, 0.10)
            size_q90        = safe_q(size_evt, 0.90)

            rec["global__dloop__size__event__mean"]     = size_mean
            rec["global__dloop__size__event__median"]   = size_median
            rec["global__dloop__size__event__q10"]      = size_q10
            rec["global__dloop__size__event__q90"]      = size_q90

            # N bp load per cell / per D-loop+ cell
            size_evt_f = size_evt[np.isfinite(size_evt)]
            bp_total = float(np.nansum(size_evt_f)) if size_evt_f.size > 0 else float("nan")
            rec["global__dloop__n_bp__per_cell__mean"] = safe_div(bp_total, n_cells)
            rec["global__dloop__n_bp__per_pos_cell__mean"] = safe_div(bp_total, n_dloop_pos_cells)

            rec["global__dloop__size__excess_min_event__median"] = max(size_median - base_min, 0.0)

        # ---------------- Global stay distribution + occupancy ----------------
        if stay_evt is not None:
            rec["global__dloop__stay__event__mean"]                 = safe_mean(stay_evt)
            rec["global__dloop__stay__event__median"]               = safe_median(stay_evt)
            rec["global__dloop__stay__event__q10"]                  = safe_q(stay_evt, 0.10)
            rec["global__dloop__stay__event__q90"]                  = safe_q(stay_evt, 0.90)
            rec["global__dloop__n_time__per_cell__mean"]            = safe_mean(stay_evt) * rec["global__dloop__count__per_cell__mean"]

        # ---------------- Global event times ----------------
        if t_creation_evt is not None:
            rec["global__dloop__time_creation__event__median"]      = safe_median(t_creation_evt)
            rec["global__dloop__time_creation__event__q10"]         = safe_q(t_creation_evt, 0.10)
            rec["global__dloop__time_creation__event__q90"]         = safe_q(t_creation_evt, 0.90)

        if t_mh_evt is not None:
            rec["global__dloop__time_microhomology__event__median"] = safe_median(t_mh_evt)
            rec["global__dloop__time_microhomology__event__q10"]    = safe_q(t_mh_evt, 0.10)
            rec["global__dloop__time_microhomology__event__q90"]    = safe_q(t_mh_evt, 0.90)

        if t_recomb_evt_full is not None:
            t_recomb_evt                                            = t_recomb_evt_full[np.isfinite(t_recomb_evt_full)]
            rec["global__recomb__time__event__median"]              = safe_median(t_recomb_evt)
            rec["global__recomb__time__event__q10"]                 = safe_q(t_recomb_evt, 0.10)
            rec["global__recomb__time__event__q90"]                 = safe_q(t_recomb_evt, 0.90)

        # ---------------- Global deltas ----------------
        if (t_creation_evt is not None) and (t_mh_evt is not None):
            delta_cm = t_creation_evt - t_mh_evt
            rec["global__time__delta_creation-microhomology__event__median"]    = safe_median(delta_cm)
            rec["global__time__delta_creation-microhomology__event__q10"]       = safe_q(delta_cm, 0.10)
            rec["global__time__delta_creation-microhomology__event__q90"]       = safe_q(delta_cm, 0.90)

        if (t_recomb_evt_full is not None) and (t_creation_evt is not None):
            delta_rc = t_recomb_evt_full - t_creation_evt
            rec["global__time__delta_recomb-creation__event__median"]           = safe_median(delta_rc)
            rec["global__time__delta_recomb-creation__event__q10"]              = safe_q(delta_rc, 0.10)
            rec["global__time__delta_recomb-creation__event__q90"]              = safe_q(delta_rc, 0.90)

        if (t_recomb_evt_full is not None) and (t_mh_evt is not None):
            delta_rm = t_recomb_evt_full - t_mh_evt
            rec["global__time__delta_recomb-microhomology__event__median"]      = safe_median(delta_rm)
            rec["global__time__delta_recomb-microhomology__event__q10"]         = safe_q(delta_rm, 0.10)
            rec["global__time__delta_recomb-microhomology__event__q90"]         = safe_q(delta_rm, 0.90)

        # ---------------- Event composition + splits (hom/het + per-donor) ----------------
        if "donor" in dlp.columns:
            donor_evt   = dlp["donor"].astype(str)
            n_events    = int(donor_evt.shape[0])
            eps_evt     = 1.0 / max(2.0 * float(max(n_events, 1)), 2.0)

            n_het_evt = int((donor_evt == "H").sum())
            n_hom_evt = n_events - n_het_evt

            p_hom_evt = clip01(safe_div(n_hom_evt, n_events))
            p_het_evt = clip01(safe_div(n_het_evt, n_events))

            rec["global__dloop__event_frac_hom__raw__rate"]  = p_hom_evt
            rec["global__dloop__event_frac_het__raw__rate"]  = p_het_evt
            rec["global__dloop__event_frac_hom__raw__logit"] = safe_logit(p_hom_evt, eps=eps_evt)
            rec["global__dloop__event_frac_het__raw__logit"] = safe_logit(p_het_evt, eps=eps_evt)

            hom_mask_evt = (donor_evt != "H").to_numpy()
            het_mask_evt = (donor_evt == "H").to_numpy()

            # -------- Size split (hom/het) + exact bp load (hom/het) --------
            if size_evt is not None:
                size_hom_evt = size_evt[hom_mask_evt]
                size_het_evt = size_evt[het_mask_evt]

                hom_size_mean   = safe_mean(size_hom_evt)
                hom_size_median = safe_median(size_hom_evt)

                rec["hom__dloop__size__event__mean"]                = hom_size_mean
                rec["hom__dloop__size__event__median"]              = hom_size_median
                rec["hom__dloop__size__event__q10"]                 = safe_q(size_hom_evt, 0.10)
                rec["hom__dloop__size__event__q90"]                 = safe_q(size_hom_evt, 0.90)
                rec["hom__dloop__size__excess_min_event__median"]   = max(hom_size_median - base_min, 0.0)

                size_hom_f = size_hom_evt[np.isfinite(size_hom_evt)]
                bp_hom = float(np.nansum(size_hom_f)) if size_hom_f.size > 0 else float("nan")
                rec["hom__dloop__n_bp__per_cell__mean"]             = safe_div(bp_hom, n_cells)
                rec["hom__dloop__n_bp__per_pos_cell__mean"]         = safe_div(bp_hom, n_hom_pos_cells)

                het_size_mean = safe_mean(size_het_evt)
                het_size_median = safe_median(size_het_evt)

                rec["het__dloop__size__event__mean"]                = het_size_mean
                rec["het__dloop__size__event__median"]              = het_size_median
                rec["het__dloop__size__event__q10"]                 = safe_q(size_het_evt, 0.10)
                rec["het__dloop__size__event__q90"]                 = safe_q(size_het_evt, 0.90)
                rec["het__dloop__size__excess_min_event__median"]   = max(het_size_median - base_min, 0.0)

                size_het_f = size_het_evt[np.isfinite(size_het_evt)]
                bp_het = float(np.nansum(size_het_f)) if size_het_f.size > 0 else float("nan")
                rec["het__dloop__n_bp__per_cell__mean"] = safe_div(bp_het, n_cells)
                rec["het__dloop__n_bp__per_pos_cell__mean"] = safe_div(bp_het, n_het_pos_cells)

            # -------- Timing split (hom/het): creation / microhomology / recomb + key deltas --------
            if t_creation_evt is not None:
                tc_hom = t_creation_evt[hom_mask_evt]
                tc_het = t_creation_evt[het_mask_evt]
                rec["hom__dloop__time_creation__event__median"] = safe_median(tc_hom)
                rec["hom__dloop__time_creation__event__q10"]    = safe_q(tc_hom, 0.10)
                rec["hom__dloop__time_creation__event__q90"]    = safe_q(tc_hom, 0.90)

                rec["het__dloop__time_creation__event__median"] = safe_median(tc_het)
                rec["het__dloop__time_creation__event__q10"]    = safe_q(tc_het, 0.10)
                rec["het__dloop__time_creation__event__q90"]    = safe_q(tc_het, 0.90)

            if t_mh_evt is not None:
                tmh_hom = t_mh_evt[hom_mask_evt]
                tmh_het = t_mh_evt[het_mask_evt]
                rec["hom__dloop__time_microhomology__event__median"]    = safe_median(tmh_hom)
                rec["hom__dloop__time_microhomology__event__q10"]       = safe_q(tmh_hom, 0.10)
                rec["hom__dloop__time_microhomology__event__q90"]       = safe_q(tmh_hom, 0.90)

                rec["het__dloop__time_microhomology__event__median"]    = safe_median(tmh_het)
                rec["het__dloop__time_microhomology__event__q10"]       = safe_q(tmh_het, 0.10)
                rec["het__dloop__time_microhomology__event__q90"]       = safe_q(tmh_het, 0.90)

            if t_recomb_evt_full is not None:
                tr_hom = t_recomb_evt_full[hom_mask_evt]
                tr_het = t_recomb_evt_full[het_mask_evt]
                rec["hom__recomb__time__event__median"] = safe_median(tr_hom)
                rec["hom__recomb__time__event__q10"]    = safe_q(tr_hom, 0.10)
                rec["hom__recomb__time__event__q90"]    = safe_q(tr_hom, 0.90)

                rec["het__recomb__time__event__median"] = safe_median(tr_het)
                rec["het__recomb__time__event__q10"]    = safe_q(tr_het, 0.10)
                rec["het__recomb__time__event__q90"]    = safe_q(tr_het, 0.90)

            if (t_mh_evt is not None) and (t_creation_evt is not None):
                dcm_hom = (t_creation_evt - t_mh_evt)[hom_mask_evt]
                dcm_het = (t_creation_evt - t_mh_evt)[het_mask_evt]
                rec["hom__time__delta_creation-microhomology__event__median"]  = safe_median(dcm_hom)
                rec["hom__time__delta_creation-microhomology__event__q10"]     = safe_q(dcm_hom, 0.10)
                rec["hom__time__delta_creation-microhomology__event__q90"]     = safe_q(dcm_hom, 0.90)

                rec["het__time__delta_creation-microhomology__event__median"]  = safe_median(dcm_het)
                rec["het__time__delta_creation-microhomology__event__q10"]     = safe_q(dcm_het, 0.10)
                rec["het__time__delta_creation-microhomology__event__q90"]     = safe_q(dcm_het, 0.90)


            # -------- Per-donor event fractions + per-donor size + per-donor timing --------
            for d in donors:
                d_str = str(d)
                d_key = f"donor__{_sanitize_token(d_str)}"
                d_mask = (donor_evt == d_str).to_numpy()
                n_d_evt = int(np.count_nonzero(d_mask))

                p_d_evt = clip01(safe_div(n_d_evt, n_events))
                rec[f"{d_key}_global__dloop__event_frac__d_key__raw__rate"] = p_d_evt
                rec[f"{d_key}_global__dloop__event_frac__d_key__raw__logit"] = safe_logit(p_d_evt, eps=eps_evt)

                if size_evt is not None and n_d_evt > 0:
                    size_d_evt = size_evt[d_mask]

                    rec[f"{d_key}__dloop__size__event__mean"] = safe_mean(size_d_evt)
                    rec[f"{d_key}__dloop__size__event__median"] = safe_median(size_d_evt)
                    rec[f"{d_key}__dloop__size__event__q10"] = safe_q(size_d_evt, 0.10)
                    rec[f"{d_key}__dloop__size__event__q90"] = safe_q(size_d_evt, 0.90)
                    rec[f"{d_key}__dloop__size__excess_min_event__median"] = rec[f"{d_key}__dloop__size__event__median"] - base_min

                    size_d_f = size_d_evt[np.isfinite(size_d_evt)]
                    bp_d = float(np.nansum(size_d_f)) if size_d_f.size > 0 else float("nan")
                    rec[f"{d_key}__dloop__n_bp__per_cell__mean"] = safe_div(bp_d, n_cells)
                    # NOTE: we do not have donor-specific dloop-positive cell counts from event table
                    # so we keep only per-cell here to avoid inventing denominators.

                if t_creation_evt is not None and n_d_evt > 0:
                    tc_d = t_creation_evt[d_mask]
                    rec[f"{d_key}__dloop__time_creation__event__median"] = safe_median(tc_d)
                    rec[f"{d_key}__dloop__time_creation__event__q10"] = safe_q(tc_d, 0.10)
                    rec[f"{d_key}__dloop__time_creation__event__q90"] = safe_q(tc_d, 0.90)

                if t_mh_evt is not None and n_d_evt > 0:
                    tmh_d = t_mh_evt[d_mask]
                    rec[f"{d_key}__dloop__time_microhomology__event__median"] = safe_median(tmh_d)
                    rec[f"{d_key}__dloop__time_microhomology__event__q10"] = safe_q(tmh_d, 0.10)
                    rec[f"{d_key}__dloop__time_microhomology__event__q90"] = safe_q(tmh_d, 0.90)

                if t_recomb_evt_full is not None and n_d_evt > 0:
                    tr_d = t_recomb_evt_full[d_mask]
                    rec[f"{d_key}__recomb__time__event__median"] = safe_median(tr_d)
                    rec[f"{d_key}__recomb__time__event__q10"] = safe_q(tr_d, 0.10)
                    rec[f"{d_key}__recomb__time__event__q90"] = safe_q(tr_d, 0.90)


    # =====================================================================
    # ROUNDING (stable TSV diffs)
    # =====================================================================
    for k in list(rec.keys()):
        v = rec[k]
        if isinstance(v, float) and np.isfinite(v):
            rec[k] = float(np.round(v, 6))

    return uid, rec


# ---------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------

def detect_metric_columns(df_summary: pd.DataFrame, df_params: pd.DataFrame) -> List[str]:
    param_cols = set(df_params.columns)
    reserved = {"uid", "Unnamed: 0", "rank", "n_cells"}
    metrics: List[str] = []
    for c in df_summary.columns:
        if c in param_cols or c in reserved:
            continue
        if pd.api.types.is_numeric_dtype(df_summary[c]):
            metrics.append(c)
    return metrics


def make_heatmaps_for_metric(
    df: pd.DataFrame,
    metric: str,
    param_pairs: List[Tuple[str, str]],
    out_dir: str,
    *,
    dpi: int = 180,
    plot_format: str = "png",
    agg: str = "mean",
    clip_quantiles: Optional[Tuple[float, float]] = (0.01, 0.99),
    robust_if_constant: float = 1e-12,
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    if metric not in df.columns:
        raise ValueError(f"Metric '{metric}' not found in dataframe columns.")

    n_pairs = len(param_pairs)
    if n_pairs == 0:
        return

    n_cols = math.ceil(math.sqrt(n_pairs))
    n_rows = math.ceil(n_pairs / n_cols)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
        constrained_layout=True,
    )
    axes = np.array(axes).ravel()

    use_median = (agg.lower() == "median")

    for ax, (px, py) in zip(axes, param_pairs):
        if px not in df.columns or py not in df.columns:
            ax.set_axis_off()
            continue

        # Keep only rows where parameters are present; metric can be NaN and will be dropped later.
        sub = df[[px, py, metric]].dropna(subset=[px, py, metric])
        if sub.empty:
            ax.set_axis_off()
            continue

        if use_median:
            grouped = sub.groupby([px, py], as_index=False)[metric].median()
        else:
            grouped = sub.groupby([px, py], as_index=False)[metric].mean()

        pivot = (
            grouped.pivot(index=py, columns=px, values=metric)
            .sort_index(axis=0)
            .sort_index(axis=1)
        )

        # Compute vmin/vmax per subplot from the actual values shown
        vals = pivot.to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]

        if vals.size == 0:
            ax.set_axis_off()
            continue

        if clip_quantiles is not None:
            q_lo, q_hi = clip_quantiles
            vmin = float(np.nanquantile(vals, q_lo))
            vmax = float(np.nanquantile(vals, q_hi))
        else:
            vmin = float(np.nanmin(vals))
            vmax = float(np.nanmax(vals))

        # Avoid degenerate color scaling when all values are identical
        if not np.isfinite(vmin) or not np.isfinite(vmax):
            ax.set_axis_off()
            continue
        if abs(vmax - vmin) < robust_if_constant:
            vmin -= robust_if_constant
            vmax += robust_if_constant

        sns.heatmap(
            pivot,
            ax=ax,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            cbar=True,
            cbar_kws={"shrink": 0.7},
        )

        ax.set_title(f"{metric}\n{px} vs {py}", fontsize=10)
        ax.set_xlabel(px)
        ax.set_ylabel(py)
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    # Remove unused axes if grid larger than number of pairs
    for k in range(len(param_pairs), len(axes)):
        fig.delaxes(axes[k])

    safe_name = metric.replace("/", "_").replace(" ", "_")
    out_path = os.path.join(out_dir, f"heatmaps_{safe_name}.{plot_format}")
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------
# Batch-level driver
# ---------------------------------------------------------------------

def _summarize_one(
    task: Tuple[str, str, dict],
    filament: str,
    donors: Sequence[str],
    changing_params: Sequence[str],
    n_cells: int,
) -> Tuple[str, Optional[Dict[str, float]], Optional[str]]:
    """Fused load+reduce for ONE simulation: read its stats + dloops from its
    ``<uid>/`` directory and compute the ~138 scalar metrics, returning ONLY that
    small record (never the raw 30x2000 matrix). This keeps each pool task's RAM
    and IPC at O(one sim), so the driver never materialises the whole dataset.
    """
    uid, sim_path, param_row = task
    try:
        data = loader.load_simulation(
            uid=uid, batch_dir=os.path.dirname(sim_path), filament=filament,
            donors=list(donors), what=["stats", "dloops"], strict=True,
        )
        if not data.ok:
            return uid, None, (data.error or "load failed")
        df_one = pd.DataFrame([param_row])
        _, rec = process_single_uid(
            uid, data.stats, data.dloops, df_one,
            list(changing_params), list(donors), int(n_cells),
        )
        return uid, rec, None
    except Exception as e:  # noqa: BLE001
        return uid, None, f"{type(e).__name__}: {e}"


def main(
    batch_dir: str,
    *,
    output_dir: Optional[str] = None,
    n_threads: int = 4,
    figure_format: str = "png",
    do_heatmaps: bool = True,
    pairs_to_plot: Optional[List[Tuple[str, str]]] = None,
    heatmap_dpi: int = 200,
    heatmap_agg: str = "mean",
    recompute: bool = False,
) -> Optional[pd.DataFrame]:
    """Build the sensitivity table by STREAMING: every completed sim is loaded and
    reduced to its ~138 scalar metrics in a single pool task that returns only that
    small record. No raw artifact is held in RAM and no pickle cache is written --
    the small ``stats_summary.tsv`` is the cached output. Works on a merged batch
    (``manifest.tsv`` -> per-sim ``<uid>/`` dirs) or a single extracted batch.
    """
    batch_dir_path = Path(batch_dir).expanduser().resolve()
    if not batch_dir_path.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir_path}")
    print(f"[STATS] Batch dir: {batch_dir_path}", flush=True)

    # ------------------------------------------------------------------
    # Resolve uid -> sim dir, config (filament/donors), params
    # ------------------------------------------------------------------
    if (batch_dir_path / "manifest.tsv").is_file():
        man = pd.read_csv(batch_dir_path / "manifest.tsv", sep="\t", dtype={"uid": str})
        sim_dirs = {r.uid: str(r.sim_path) for r in man.itertuples(index=False)
                    if isinstance(r.sim_path, str)}
        params_path = batch_dir_path / "completed_datasets.tsv"
        cfg_path = batch_dir_path / "config.yaml"
        print(f"[STATS] Merged batch: {len(sim_dirs)} sims in manifest.", flush=True)
    else:
        p, y, avail = loader.scan_batch_dir(batch_dir_path)
        params_path, cfg_path = Path(p), Path(y)
        sim_dirs = {u: str(batch_dir_path / u) for u in avail}
        print(f"[STATS] Single batch: {len(sim_dirs)} extracted sims.", flush=True)

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    filament = cfg["filament"]["name"]
    donors: List[str] = [d["name"] for d in cfg.get("donors", [])]

    df_params = pd.read_csv(params_path, sep="\t", dtype={"uid": str})
    n_cells = int(df_params["n_cells"].iloc[0]) if ("n_cells" in df_params.columns and len(df_params)) else 0
    ignore = {"uid", "n_cells", "capture_every"}
    changing_params = [c for c in df_params.columns
                       if c not in ignore and df_params[c].nunique(dropna=True) > 1]
    print(f"[STATS] donors={donors}  n_cells={n_cells}  changing={changing_params}", flush=True)

    analysis_dir = Path(output_dir) if output_dir is not None else (batch_dir_path / "analysis" / "statistics")
    analysis_dir.mkdir(parents=True, exist_ok=True)
    out_summary = analysis_dir / "stats_summary.tsv"

    uids = sorted(set(df_params["uid"]) & set(sim_dirs))
    if not uids:
        print("[STATS] ERROR: no sims to summarize.", flush=True)
        return None

    # The small tsv IS the cache: skip recompute when it already covers every sim.
    if out_summary.is_file() and not recompute:
        cached = pd.read_csv(out_summary, sep="\t", dtype={"uid": str})
        if set(cached["uid"]) >= set(uids):
            print(f"[STATS] Up-to-date: {out_summary} covers {len(uids)} sims "
                  "(pass recompute=True to force).", flush=True)
            return cached.set_index("uid")

    # ------------------------------------------------------------------
    # Streaming map: fused load + reduce -> only ~138 floats per sim
    # ------------------------------------------------------------------
    dfp_i = df_params.set_index("uid", drop=False)
    tasks = [(u, sim_dirs[u], dfp_i.loc[u].to_dict()) for u in uids]
    worker = partial(_summarize_one, filament=filament, donors=donors,
                     changing_params=changing_params, n_cells=n_cells)
    chunk = max(1, min(16, len(tasks) // 256))
    records: Dict[str, Dict[str, float]] = {}
    n_fail = 0
    with ProcessPoolExecutor(max_workers=int(n_threads)) as ex:
        for uid, rec, err in tqdm(ex.map(worker, tasks, chunksize=chunk),
                                  total=len(tasks), desc="[SA stats]".ljust(18),
                                  unit="sim", ncols=120):
            if rec:
                records[uid] = rec
            else:
                n_fail += 1
                if err and n_fail <= 10:
                    print(f"[STATS] WARN uid {uid}: {err}", flush=True)
    print(f"[STATS] summarized {len(records)}/{len(tasks)} ({n_fail} failed)", flush=True)
    if not records:
        print("[STATS] ERROR: no summary produced.", flush=True)
        return None

    df_summary = pd.DataFrame.from_dict(records, orient="index")
    df_summary.index.name = "uid"
    rank = "global__dloop__count__per_cell__mean"
    if rank in df_summary.columns:
        df_summary = df_summary.sort_values(rank, ascending=False)
    df_summary.to_csv(out_summary, sep="\t", index=True)
    print(f"[STATS] Wrote {out_summary}  ({df_summary.shape[0]} sims x {df_summary.shape[1]} cols)", flush=True)

    # Lite view: changing params + KEY_METRICS_FAMILIES
    keep = [m for fam in KEY_METRICS_FAMILIES.values() for m in fam if m in df_summary.columns]
    lite_cols = [c for c in changing_params if c in df_summary.columns] + keep
    df_lite = df_summary[lite_cols]
    df_lite.to_csv(analysis_dir / "stats_summary_lite.tsv", sep="\t", index=True)
    print(f"[STATS] Wrote {analysis_dir / 'stats_summary_lite.tsv'}", flush=True)

    if do_heatmaps and pairs_to_plot:
        plots_dir = analysis_dir / "plots" / "stats_heatmaps"
        plots_dir.mkdir(parents=True, exist_ok=True)
        metrics = detect_metric_columns(df_summary=df_lite, df_params=df_params)
        print(f"[STATS] Heatmaps: {len(metrics)} metrics x {len(pairs_to_plot)} pairs", flush=True)
        for metric in metrics:
            try:
                make_heatmaps_for_metric(
                    df=df_lite, metric=metric, param_pairs=list(pairs_to_plot),
                    out_dir=str(plots_dir), dpi=int(heatmap_dpi),
                    plot_format=str(figure_format), agg=str(heatmap_agg),
                )
            except Exception as e:
                print(f"[STATS] WARN heatmap {metric}: {e}", flush=True)

    print("[STATS] Done.", flush=True)
    return df_summary


if __name__ == "__main__":
    BATCH_DIR = "/home/adminico/Documents/projects-data/genomatch/HPC/sobol-jan-2026-C/2026-02-04-M"

    OUTPUT_DIR = None

    DO_HEATMAPS = True
    PAIRS_TO_PLOT = [
        ("kon", "koff1"),
        ("kon", "kext"),
        ("kext", "koff1"),
        ("koff2", "krec"),
        ("extend_time_avg", "compact_time_avg"),
        ("mature_time_avg", "kon"),
        ("mm_gap", "dloop_min_size"),
        ("r_dloop", "dloop_mean_spacing"),
        ("r_dloop", "kext"),
    ]

    main(
        batch_dir=BATCH_DIR,
        output_dir=OUTPUT_DIR,
        n_threads=24,
        figure_format="pdf",
        do_heatmaps=DO_HEATMAPS,
        pairs_to_plot=PAIRS_TO_PLOT,
        heatmap_dpi=200,
        heatmap_agg="mean",
    )