from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch
from sherpa.analysis.io.mapreduce import stream_map_reduce

# ---------------------------------------------------------------------
# Key metrics (phase-structured, then flattened)
# ---------------------------------------------------------------------

# The full ~150-column table stays WIDE for browsing; this dict is the curated,
# NON-REDUNDANT subset used as the sensitivity-analysis target set. Three
# de-redundification rules (see also process_single_uid):
#   (a) hom/het/global -- for additive COUNT/RATE quantities global = hom+het,
#       so we keep ONE intensity axis (global) plus the composition split
#       (fraction_hom) rather than hom AND het AND global. For DISTRIBUTION
#       quantities (size, timing) hom-vs-het is a genuine biological contrast
#       (homology specificity of the shape/speed), not pure redundancy -> kept.
#   (b) location vs dispersion -- dispersion of right-skewed positive
#       distributions uses idr_log (fold-spread log10(q90/q10), decoupled from
#       the median) instead of the raw idr, which co-moves with the median.
#       Deltas can be negative, so those keep the raw idr.
#   (c) per_cell = prevalence x per_pos_cell -> dropped as a target (it is the
#       product of the two orthogonal axes we keep).
KEY_METRICS_FAMILIES = {
    # ---- D-loop load: prevalence + conditional intensity (global) ----
    "DLOOP LOAD EFFICIENCY": [
        "global__dloop__cellpos_rate__raw__logit",      # prevalence: any D-loop?
        "global__dloop__count__per_pos_cell__mean",     # intensity | D-loop+
    ],

    # ---- Homology specificity (composition; the headline homology readout) ----
    "DLOOP HOM/HET BALANCE": [
        "global__dloop__cellpos_frac_hom__cond_dloop__rate",  # cell-level
        "global__dloop__event_frac_hom__raw__logit",          # event-level
    ],

    # ---- D-loop speed (timing) -- hom vs het kept (real contrast) ----
    "DLOOP LOAD SPEED (HOM)": [
        "hom__dloop__time_creation__event__median",
        "hom__dloop__time_creation__event__idr_log",
        "hom__time__delta_creation-microhomology__event__median",
    ],
    "DLOOP LOAD SPEED (HET)": [
        "het__dloop__time_creation__event__median",
        "het__dloop__time_creation__event__idr_log",
        "het__time__delta_creation-microhomology__event__median",
    ],

    # ---- Size distributions (event-level) -- hom vs het kept (real contrast) ----
    "DLOOP SIZE (HOM)": [
        "hom__dloop__size__event__median",
        "hom__dloop__size__event__idr_log",
        "hom__dloop__size__over_floor_event__median",
    ],
    "DLOOP SIZE (HET)": [
        "het__dloop__size__event__median",
        "het__dloop__size__event__idr_log",
        "het__dloop__size__over_floor_event__median",
    ],

    # ---- Stability / occupancy ----
    "DLOOP STABILITY": [
        "global__dloop__stay__event__median",
        "global__dloop__stay__event__idr_log",
    ],

    # ---- Recomb efficiency -- hom vs het kept: specificity of the OUTCOME is
    #      central to the homology question and there is no stored recomb
    #      fraction_hom; collapse to global+fraction if such a metric is added.
    "RECOMB EFFICIENCY (HOM)": [
        "hom__recomb__cellpos_rate__raw__logit",
        "hom__recomb__cellpos_rate__cond_dloop__rate",
    ],
    "RECOMB EFFICIENCY (HET)": [
        "het__recomb__cellpos_rate__raw__logit",
        "het__recomb__cellpos_rate__cond_dloop__rate",
    ],

    # ---- Recomb timing (deltas can be negative -> raw idr, not idr_log) ----
    "1st DLOOP TO RECOMB TIME (HOM)": [
        "hom__time__delta_recomb-1st_dloop__cell__median",
        "hom__time__delta_recomb-1st_dloop__cell__idr",
    ],
    "1st DLOOP TO RECOMB TIME (HET)": [
        "het__time__delta_recomb-1st_dloop__cell__median",
        "het__time__delta_recomb-1st_dloop__cell__idr",
    ],
    "DLOOP TO RECOMB TIME": [
        "global__time__delta_recomb-creation__event__median",
        "global__time__delta_recomb-creation__event__idr",
    ],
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


def safe_idr(arr: np.ndarray) -> float:
    """Inter-decile range q90 - q10: a single robust dispersion summary that
    replaces the redundant (q10, q90) pair as a sensitivity target."""
    lo = safe_q(arr, 0.10)
    hi = safe_q(arr, 0.90)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return float("nan")
    return float(hi - lo)


def safe_idr_log(arr: np.ndarray) -> float:
    """Inter-decile range computed on log10 of the strictly-positive values:
    q90 - q10 of log10(x) = log10(q90(x) / q10(x)), i.e. a scale-free
    'fold-spread'. For right-skewed positive distributions (sizes, times) this
    dispersion is decoupled from the median, unlike the raw idr which co-moves
    with it -- so median and idr_log can serve as (near-)orthogonal SA targets."""
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size < 2:
        return float("nan")
    return safe_idr(np.log10(arr))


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


# Minimum denominator (D-loop-positive cells) below which a *conditional* rate is
# left NaN: with too few positive cells the ratio is dominated by sampling noise,
# which would otherwise masquerade as parameter sensitivity downstream.
MIN_COND_DENOM = 30


def cond_rate(num: float, denom: float, min_denom: float = MIN_COND_DENOM) -> float:
    """Conditional rate num/denom in [0,1], NaN when denom < min_denom."""
    if not np.isfinite(denom) or denom < min_denom:
        return float("nan")
    return clip01(safe_div(num, denom))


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
    # Logit clip floor is tied to the DESIGN replicate count (n_cells_meta), so it
    # is identical across every sim in the batch -- otherwise the per-sim floor
    # drifts with realized n_cells and contaminates sensitivity of near-0/1 rates.
    eps_logit = 1.0 / max(2.0 * float(n_cells_meta if n_cells_meta else n_cells), 2.0)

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

    rec["global__dloop__n_pos_cells__raw__count"] = float(n_dloop_pos_cells)
    rec["global__dloop__cellpos_rate__raw__rate"] = safe_rate(n_dloop_pos_cells, n_cells)
    rec["global__dloop__cellpos_rate__raw__logit"] = safe_logit(rec["global__dloop__cellpos_rate__raw__rate"], eps=eps_logit)

    rec["global__dloop__count__per_pos_cell__mean"] = safe_div(n_dloop_count, n_dloop_pos_cells)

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
        rec["hom__dloop__cellpos_rate__raw__logit"] = safe_logit(rec["hom__dloop__cellpos_rate__raw__rate"], eps=eps_logit)

        rec["hom__dloop__count__per_pos_cell__mean"] = safe_div(n_hom_count, n_hom_pos_cells)

    if same_len_het:
        n_het_count = safe_sum(n_het_arr)
        n_het_pos_cells = int(np.count_nonzero(mask_het_pos))

        rec["het__dloop__count__raw__total"]            = float(n_het_count)
        rec["het__dloop__count__per_cell__mean"]        = safe_mean(n_het_arr)

        rec["het__dloop__n_pos_cells__raw__count"]      = float(n_het_pos_cells)
        rec["het__dloop__cellpos_rate__raw__rate"]      = safe_rate(n_het_pos_cells, n_cells)
        rec["het__dloop__cellpos_rate__raw__logit"]     = safe_logit(rec["het__dloop__cellpos_rate__raw__rate"], eps=eps_logit)

        rec["het__dloop__count__per_pos_cell__mean"]    = safe_div(n_het_count, n_het_pos_cells)

    # ---------------- Cell-level hom/het fractions among D-loop-positive cells ----------------
    if "hom__dloop__n_pos_cells__raw__count" in rec:
        rec["global__dloop__cellpos_frac_hom__cond_dloop__rate"] = \
            cond_rate(float(n_hom_pos_cells), float(n_dloop_pos_cells))
    if "het__dloop__n_pos_cells__raw__count" in rec:
        rec["global__dloop__cellpos_frac_het__cond_dloop__rate"] = \
            cond_rate(float(n_het_pos_cells), float(n_dloop_pos_cells))

    # ---------------- Recombination (cell-level): global + conditional on D-loop ----------------
    n_rec_pos_cells = int(np.count_nonzero(mask_rec_pos))
    rec["global__recomb__cellpos_rate__raw__rate"]              = safe_rate(n_rec_pos_cells, n_cells)
    rec["global__recomb__cellpos_rate__raw__logit"]             = safe_logit(rec["global__recomb__cellpos_rate__raw__rate"], eps=eps_logit)
    rec["global__recomb__cellpos_rate__cond_dloop__rate"]       = cond_rate(float(n_rec_pos_cells), float(n_dloop_pos_cells))

    # delta needs t_recombination and t_1st_dloop aligned to the cell axis; if a row is
    # missing/short, leave these absent (-> NaN) rather than crash (and drop) the whole sim.
    if same_len_rec and t_1st_dloop_arr.size == n_dloop_arr.size:
        delta_t_rec_1dlp = t_rec_arr[mask_rec_pos] - t_1st_dloop_arr[mask_rec_pos]
        rec["global__time__delta_recomb-1st_dloop__cell__median"]  = safe_median(delta_t_rec_1dlp)
        rec["global__time__delta_recomb-1st_dloop__cell__idr"]     = safe_idr(delta_t_rec_1dlp)

    # ---------------- Recombination (cell-level): hom/het and per-donor splits ----------------
    recomb_donor_row = (
        df_cell_stats.loc["recomb_donor", :]
        if (df_cell_stats is not None and "recomb_donor" in df_cell_stats.index)
        else None
    )
    if recomb_donor_row is not None and same_len_rec:
        rec_donor_arr = recomb_donor_row.astype(str).to_numpy()

        # Convention: donor == "H" means heterologous recombination
        mask_rec_het = mask_rec_pos & (rec_donor_arr == "H")
        mask_rec_hom = mask_rec_pos & (rec_donor_arr != "H")

        n_rec_het_cells = int(np.count_nonzero(mask_rec_het))
        n_rec_hom_cells = int(np.count_nonzero(mask_rec_hom))

        rec["het__recomb__cellpos_rate__raw__rate"]             = safe_rate(n_rec_het_cells, n_cells)
        rec["het__recomb__cellpos_rate__raw__logit"]            = safe_logit(rec["het__recomb__cellpos_rate__raw__rate"], eps=eps_logit)
        rec["het__recomb__cellpos_rate__cond_dloop__rate"]      = cond_rate(n_rec_het_cells, n_dloop_pos_cells)

        if t_1st_het_dloop_arr.size == n_dloop_arr.size:
            delta_t_het_rec_1dlp = t_rec_arr[mask_rec_het] - t_1st_het_dloop_arr[mask_rec_het]
            rec["het__time__delta_recomb-1st_dloop__cell__median"] = safe_median(delta_t_het_rec_1dlp)
            rec["het__time__delta_recomb-1st_dloop__cell__idr"]    = safe_idr(delta_t_het_rec_1dlp)

        rec["hom__recomb__cellpos_rate__raw__rate"]             = safe_rate(n_rec_hom_cells, n_cells)
        rec["hom__recomb__cellpos_rate__raw__logit"]            = safe_logit(rec["hom__recomb__cellpos_rate__raw__rate"], eps=eps_logit)
        rec["hom__recomb__cellpos_rate__cond_dloop__rate"]      = cond_rate(n_rec_hom_cells, n_dloop_pos_cells)

        if t_1st_hom_dloop_arr.size == n_dloop_arr.size:
            delta_t_hom_rec_1dlp = t_rec_arr[mask_rec_hom] - t_1st_hom_dloop_arr[mask_rec_hom]
            rec["hom__time__delta_recomb-1st_dloop__cell__median"] = safe_median(delta_t_hom_rec_1dlp)
            rec["hom__time__delta_recomb-1st_dloop__cell__idr"]    = safe_idr(delta_t_hom_rec_1dlp)

        # Per-donor recombination rates (+ conditional on donor-specific D-loop-positive cells)
        for d in donors:
            d_str = str(d)
            sc = f"donor__{_sanitize_token(d_str)}"

            mask_rec_d = mask_rec_pos & (rec_donor_arr == d_str)
            n_rec_d_cells = int(np.count_nonzero(mask_rec_d))

            rec[f"{sc}__recomb__cellpos_rate__raw__rate"]  = safe_rate(n_rec_d_cells, n_cells)
            rec[f"{sc}__recomb__cellpos_rate__raw__logit"] = safe_logit(rec[f"{sc}__recomb__cellpos_rate__raw__rate"], eps=eps_logit)

            if t_1st_dloop_arr.size == n_dloop_arr.size:
                delta_t_d_rec_1dlp = t_rec_arr[mask_rec_d] - t_1st_dloop_arr[mask_rec_d]
                rec[f"{sc}__time__delta_recomb-1st_dloop__cell__median"] = safe_median(delta_t_d_rec_1dlp)
                rec[f"{sc}__time__delta_recomb-1st_dloop__cell__idr"]    = safe_idr(delta_t_d_rec_1dlp)

            dn_arr = row_or_empty(df_cell_stats, f"{d_str}_n_dloops")
            if dn_arr.size == n_dloop_arr.size:
                # NOTE: currently conditional denominator is global n_dloop_pos_cells (kept as-is to preserve metrics)
                rec[f"{sc}__recomb__cellpos_rate__cond_dloop__rate"] = cond_rate(n_rec_d_cells, n_dloop_pos_cells)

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
            size_median     = safe_median(size_evt)

            rec["global__dloop__size__event__median"]   = size_median
            rec["global__dloop__size__event__idr"]      = safe_idr(size_evt)
            rec["global__dloop__size__event__idr_log"]  = safe_idr_log(size_evt)

            # N bp load per cell / per D-loop+ cell
            size_evt_f = size_evt[np.isfinite(size_evt)]
            bp_total = float(np.nansum(size_evt_f)) if size_evt_f.size > 0 else float("nan")
            rec["global__dloop__n_bp__per_cell__mean"] = safe_div(bp_total, n_cells)
            rec["global__dloop__n_bp__per_pos_cell__mean"] = safe_div(bp_total, n_dloop_pos_cells)

            # Signed offset from the effective minimum D-loop size (was clipped at 0,
            # which destroyed the variance for the below-floor regime -> not a usable SA target).
            rec["global__dloop__size__over_floor_event__median"] = size_median - base_min

        # ---------------- Global stay distribution + occupancy ----------------
        if stay_evt is not None:
            rec["global__dloop__stay__event__median"]               = safe_median(stay_evt)
            rec["global__dloop__stay__event__idr"]                  = safe_idr(stay_evt)
            rec["global__dloop__stay__event__idr_log"]              = safe_idr_log(stay_evt)
            rec["global__dloop__n_time__per_cell__mean"]            = safe_mean(stay_evt) * rec["global__dloop__count__per_cell__mean"]

        # ---------------- Global event times ----------------
        if t_creation_evt is not None:
            rec["global__dloop__time_creation__event__median"]      = safe_median(t_creation_evt)
            rec["global__dloop__time_creation__event__idr"]         = safe_idr(t_creation_evt)
            rec["global__dloop__time_creation__event__idr_log"]     = safe_idr_log(t_creation_evt)

        if t_mh_evt is not None:
            rec["global__dloop__time_microhomology__event__median"] = safe_median(t_mh_evt)
            rec["global__dloop__time_microhomology__event__idr"]    = safe_idr(t_mh_evt)
            rec["global__dloop__time_microhomology__event__idr_log"] = safe_idr_log(t_mh_evt)

        if t_recomb_evt_full is not None:
            t_recomb_evt                                            = t_recomb_evt_full[np.isfinite(t_recomb_evt_full)]
            rec["global__recomb__time__event__median"]              = safe_median(t_recomb_evt)
            rec["global__recomb__time__event__idr"]                 = safe_idr(t_recomb_evt)
            rec["global__recomb__time__event__idr_log"]             = safe_idr_log(t_recomb_evt)

        # ---------------- Global deltas ----------------
        if (t_creation_evt is not None) and (t_mh_evt is not None):
            delta_cm = t_creation_evt - t_mh_evt
            rec["global__time__delta_creation-microhomology__event__median"]    = safe_median(delta_cm)
            rec["global__time__delta_creation-microhomology__event__idr"]       = safe_idr(delta_cm)

        if (t_recomb_evt_full is not None) and (t_creation_evt is not None):
            delta_rc = t_recomb_evt_full - t_creation_evt
            rec["global__time__delta_recomb-creation__event__median"]           = safe_median(delta_rc)
            rec["global__time__delta_recomb-creation__event__idr"]              = safe_idr(delta_rc)

        if (t_recomb_evt_full is not None) and (t_mh_evt is not None):
            delta_rm = t_recomb_evt_full - t_mh_evt
            rec["global__time__delta_recomb-microhomology__event__median"]      = safe_median(delta_rm)
            rec["global__time__delta_recomb-microhomology__event__idr"]         = safe_idr(delta_rm)

        # ---------------- Event composition + splits (hom/het + per-donor) ----------------
        if "donor" in dlp.columns:
            donor_evt   = dlp["donor"].astype(str)
            n_events    = int(donor_evt.shape[0])

            n_het_evt = int((donor_evt == "H").sum())
            n_hom_evt = n_events - n_het_evt

            p_hom_evt = clip01(safe_div(n_hom_evt, n_events))
            p_het_evt = clip01(safe_div(n_het_evt, n_events))

            rec["global__dloop__event_frac_hom__raw__rate"]  = p_hom_evt
            rec["global__dloop__event_frac_het__raw__rate"]  = p_het_evt
            rec["global__dloop__event_frac_hom__raw__logit"] = safe_logit(p_hom_evt, eps=eps_logit)
            rec["global__dloop__event_frac_het__raw__logit"] = safe_logit(p_het_evt, eps=eps_logit)

            hom_mask_evt = (donor_evt != "H").to_numpy()
            het_mask_evt = (donor_evt == "H").to_numpy()

            # -------- Size split (hom/het) + exact bp load (hom/het) --------
            if size_evt is not None:
                size_hom_evt = size_evt[hom_mask_evt]
                size_het_evt = size_evt[het_mask_evt]

                hom_size_median = safe_median(size_hom_evt)
                rec["hom__dloop__size__event__median"]              = hom_size_median
                rec["hom__dloop__size__event__idr"]                 = safe_idr(size_hom_evt)
                rec["hom__dloop__size__event__idr_log"]             = safe_idr_log(size_hom_evt)
                rec["hom__dloop__size__over_floor_event__median"]   = hom_size_median - base_min

                size_hom_f = size_hom_evt[np.isfinite(size_hom_evt)]
                bp_hom = float(np.nansum(size_hom_f)) if size_hom_f.size > 0 else float("nan")
                rec["hom__dloop__n_bp__per_cell__mean"]             = safe_div(bp_hom, n_cells)
                rec["hom__dloop__n_bp__per_pos_cell__mean"]         = safe_div(bp_hom, n_hom_pos_cells)

                het_size_median = safe_median(size_het_evt)
                rec["het__dloop__size__event__median"]              = het_size_median
                rec["het__dloop__size__event__idr"]                 = safe_idr(size_het_evt)
                rec["het__dloop__size__event__idr_log"]             = safe_idr_log(size_het_evt)
                rec["het__dloop__size__over_floor_event__median"]   = het_size_median - base_min

                size_het_f = size_het_evt[np.isfinite(size_het_evt)]
                bp_het = float(np.nansum(size_het_f)) if size_het_f.size > 0 else float("nan")
                rec["het__dloop__n_bp__per_cell__mean"] = safe_div(bp_het, n_cells)
                rec["het__dloop__n_bp__per_pos_cell__mean"] = safe_div(bp_het, n_het_pos_cells)

            # -------- Timing split (hom/het): creation / microhomology / recomb + key deltas --------
            if t_creation_evt is not None:
                tc_hom = t_creation_evt[hom_mask_evt]
                tc_het = t_creation_evt[het_mask_evt]
                rec["hom__dloop__time_creation__event__median"] = safe_median(tc_hom)
                rec["hom__dloop__time_creation__event__idr"]    = safe_idr(tc_hom)
                rec["hom__dloop__time_creation__event__idr_log"] = safe_idr_log(tc_hom)

                rec["het__dloop__time_creation__event__median"] = safe_median(tc_het)
                rec["het__dloop__time_creation__event__idr"]    = safe_idr(tc_het)
                rec["het__dloop__time_creation__event__idr_log"] = safe_idr_log(tc_het)

            if t_mh_evt is not None:
                tmh_hom = t_mh_evt[hom_mask_evt]
                tmh_het = t_mh_evt[het_mask_evt]
                rec["hom__dloop__time_microhomology__event__median"]    = safe_median(tmh_hom)
                rec["hom__dloop__time_microhomology__event__idr"]       = safe_idr(tmh_hom)
                rec["hom__dloop__time_microhomology__event__idr_log"]   = safe_idr_log(tmh_hom)

                rec["het__dloop__time_microhomology__event__median"]    = safe_median(tmh_het)
                rec["het__dloop__time_microhomology__event__idr"]       = safe_idr(tmh_het)
                rec["het__dloop__time_microhomology__event__idr_log"]   = safe_idr_log(tmh_het)

            if t_recomb_evt_full is not None:
                tr_hom = t_recomb_evt_full[hom_mask_evt]
                tr_het = t_recomb_evt_full[het_mask_evt]
                rec["hom__recomb__time__event__median"] = safe_median(tr_hom)
                rec["hom__recomb__time__event__idr"]    = safe_idr(tr_hom)
                rec["hom__recomb__time__event__idr_log"] = safe_idr_log(tr_hom)

                rec["het__recomb__time__event__median"] = safe_median(tr_het)
                rec["het__recomb__time__event__idr"]    = safe_idr(tr_het)
                rec["het__recomb__time__event__idr_log"] = safe_idr_log(tr_het)

            if (t_mh_evt is not None) and (t_creation_evt is not None):
                dcm_hom = (t_creation_evt - t_mh_evt)[hom_mask_evt]
                dcm_het = (t_creation_evt - t_mh_evt)[het_mask_evt]
                rec["hom__time__delta_creation-microhomology__event__median"]  = safe_median(dcm_hom)
                rec["hom__time__delta_creation-microhomology__event__idr"]     = safe_idr(dcm_hom)

                rec["het__time__delta_creation-microhomology__event__median"]  = safe_median(dcm_het)
                rec["het__time__delta_creation-microhomology__event__idr"]     = safe_idr(dcm_het)


            # -------- Per-donor event fractions + per-donor size + per-donor timing --------
            for d in donors:
                d_str = str(d)
                d_key = f"donor__{_sanitize_token(d_str)}"
                d_mask = (donor_evt == d_str).to_numpy()
                n_d_evt = int(np.count_nonzero(d_mask))

                p_d_evt = clip01(safe_div(n_d_evt, n_events))
                rec[f"{d_key}__dloop__event_frac__raw__rate"] = p_d_evt
                rec[f"{d_key}__dloop__event_frac__raw__logit"] = safe_logit(p_d_evt, eps=eps_logit)

                if size_evt is not None and n_d_evt > 0:
                    size_d_evt = size_evt[d_mask]
                    d_size_median = safe_median(size_d_evt)

                    rec[f"{d_key}__dloop__size__event__median"] = d_size_median
                    rec[f"{d_key}__dloop__size__event__idr"] = safe_idr(size_d_evt)
                    rec[f"{d_key}__dloop__size__event__idr_log"] = safe_idr_log(size_d_evt)
                    rec[f"{d_key}__dloop__size__over_floor_event__median"] = d_size_median - base_min

                    size_d_f = size_d_evt[np.isfinite(size_d_evt)]
                    bp_d = float(np.nansum(size_d_f)) if size_d_f.size > 0 else float("nan")
                    rec[f"{d_key}__dloop__n_bp__per_cell__mean"] = safe_div(bp_d, n_cells)
                    # NOTE: we do not have donor-specific dloop-positive cell counts from event table
                    # so we keep only per-cell here to avoid inventing denominators.

                if t_creation_evt is not None and n_d_evt > 0:
                    tc_d = t_creation_evt[d_mask]
                    rec[f"{d_key}__dloop__time_creation__event__median"] = safe_median(tc_d)
                    rec[f"{d_key}__dloop__time_creation__event__idr"] = safe_idr(tc_d)
                    rec[f"{d_key}__dloop__time_creation__event__idr_log"] = safe_idr_log(tc_d)

                if t_mh_evt is not None and n_d_evt > 0:
                    tmh_d = t_mh_evt[d_mask]
                    rec[f"{d_key}__dloop__time_microhomology__event__median"] = safe_median(tmh_d)
                    rec[f"{d_key}__dloop__time_microhomology__event__idr"] = safe_idr(tmh_d)
                    rec[f"{d_key}__dloop__time_microhomology__event__idr_log"] = safe_idr_log(tmh_d)

                if t_recomb_evt_full is not None and n_d_evt > 0:
                    tr_d = t_recomb_evt_full[d_mask]
                    rec[f"{d_key}__recomb__time__event__median"] = safe_median(tr_d)
                    rec[f"{d_key}__recomb__time__event__idr"] = safe_idr(tr_d)
                    rec[f"{d_key}__recomb__time__event__idr_log"] = safe_idr_log(tr_d)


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
    import matplotlib.pyplot as plt
    import seaborn as sns
    import sherpa.utils as utils
    plt.rcParams.update(utils.MPL_CARLITO_FONT)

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

def _reduce_stats(sim, param_row, ctx):
    """Engine reduce kernel: stats + dloops are already loaded -> the ~138 scalar
    metrics for this sim. Returns the small record only (never the raw matrix)."""
    df_one = pd.DataFrame([param_row])
    _, rec = process_single_uid(sim.uid, sim.stats, sim.dloops, df_one,
                                ctx["changing"], ctx["donors"], ctx["n_cells"])
    return rec


def main(
    batch_dir,
    *,
    output_dir=None,
    n_threads: int = 8,
    figure_format: str = "png",
    do_heatmaps: bool = True,
    pairs_to_plot: Optional[List[Tuple[str, str]]] = None,
    heatmap_dpi: int = 200,
    heatmap_agg: str = "mean",
    recompute: bool = False,
) -> Optional[pd.DataFrame]:
    """Stream every sim through `_reduce_stats` -> the ~138-metric table
    (stats_summary.tsv + _lite). The small tsv is the cache; pass recompute to redo.
    Merged batch (manifest.tsv) or a single extracted batch."""
    batch_dir_path = Path(batch_dir).expanduser().resolve()
    if not batch_dir_path.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir_path}")

    sim_dirs, df_params, filament, donors, n_cells, _ = io_batch.resolve_sim_dirs(batch_dir_path)
    ignore = {"uid", "n_cells", "capture_every"}
    changing = [c for c in df_params.columns
                if c not in ignore and df_params[c].nunique(dropna=True) > 1]
    print(f"[STATS] {len(sim_dirs)} sims  donors={donors}  changing={changing}", flush=True)

    analysis_dir = Path(output_dir) if output_dir is not None else (batch_dir_path / "analysis" / "statistics")
    analysis_dir.mkdir(parents=True, exist_ok=True)
    out_summary = analysis_dir / "stats_summary.tsv"

    uids = sorted(set(df_params["uid"]) & set(sim_dirs))
    if not uids:
        print("[STATS] no sims to summarize.", flush=True)
        return None

    if out_summary.is_file() and not recompute:
        cached = pd.read_csv(out_summary, sep="\t", dtype={"uid": str})
        if set(cached["uid"]) >= set(uids):
            print(f"[STATS] up-to-date ({len(uids)} sims); recompute=True to force.", flush=True)
            return cached.set_index("uid")

    dfp_i = df_params.set_index("uid", drop=False)
    items = {u: dfp_i.loc[u].to_dict() for u in uids}
    df = stream_map_reduce(
        sim_dirs={u: sim_dirs[u] for u in uids},
        filament=filament, donors=donors, what=["stats", "dloops"],
        reduce_fn=_reduce_stats, items=items,
        ctx={"changing": changing, "donors": donors, "n_cells": n_cells},
        n_threads=n_threads, desc="[stats]",
    )
    if df.empty:
        print("[STATS] no summary produced.", flush=True)
        return None

    df = df.set_index("uid")
    rank = "global__dloop__count__per_cell__mean"
    if rank in df.columns:
        df = df.sort_values(rank, ascending=False)
    df.to_csv(out_summary, sep="\t", index=True)
    print(f"[STATS] wrote {out_summary}  ({df.shape[0]} x {df.shape[1]})", flush=True)

    keep = [m for fam in KEY_METRICS_FAMILIES.values() for m in fam if m in df.columns]
    lite_cols = [c for c in changing if c in df.columns] + keep
    df[lite_cols].to_csv(analysis_dir / "stats_summary_lite.tsv", sep="\t", index=True)

    if do_heatmaps and pairs_to_plot:
        plots_dir = analysis_dir / "plots" / "stats_heatmaps"
        plots_dir.mkdir(parents=True, exist_ok=True)
        for metric in detect_metric_columns(df[lite_cols], df_params):
            try:
                make_heatmaps_for_metric(df[lite_cols], metric, list(pairs_to_plot),
                                         str(plots_dir), dpi=int(heatmap_dpi),
                                         plot_format=str(figure_format), agg=str(heatmap_agg))
            except Exception as e:
                print(f"[STATS] WARN heatmap {metric}: {e}", flush=True)

    print("[STATS] done.", flush=True)
    return df