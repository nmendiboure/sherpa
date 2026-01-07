from __future__ import annotations

import math
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

import genomatch.analysis.loader as loader
import genomatch.utils as utils

# ---------------------------------------------------------------------
# Key metrics (phase-structured, then flattened)
# ---------------------------------------------------------------------

KEY_METRICS_BY_PHASE: Dict[str, List[str]] = {
    "initiation": [
        "global__association__time__raw__median",
        "global__association__time__raw__q10",
        "global__dloop__rate__raw__logit",
        "global__dloop__count__per_cell__mean",
        "global__time__time__raw_dloop__median",
        "global__time__time__raw_dloop__q10",
    ],
    "growth": [
        "global__dloop__size__raw__median",
        "global__dloop__size__raw__q90",
        "global__dloop__stay__raw__median",
        "global__dloop__stay__raw__q90",
        "global__dloop__count__per_pos_cell__mean",
        "global__dloop__size__corr_fp__median",
        "global__dloop__size__corr_fp__q90",
        "global__dloop__size__excess_min__median",
    ],
    "resolution": [
        "global__recomb__rate__raw__logit",
        "global__recomb__rate__cond_dloop__rate",
        "global__time__time__raw_recomb__median",
        "global__time__time__raw_recomb__q90",
        "global__time__time__delta_recomb-dloop__median",
        "global__time__time__delta_dloop-association__median",
    ],
    "specificity": [
        "global__dloop__frac_hom__raw__logit",
        "global__dloop__frac_het__raw__logit",
        "hom__dloop__rate__raw__logit",
        "het__dloop__rate__raw__logit",
        "hom__recomb__rate__raw__rate",
        "het__recomb__rate__raw__rate",
    ],
}

KEY_METRICS_FLAT: List[str] = sorted({m for lst in KEY_METRICS_BY_PHASE.values() for m in lst})


# ---------------------------------------------------------------------
# Naming helpers
# ---------------------------------------------------------------------

def _sanitize_token(x: str) -> str:
    x = str(x).replace("/", "_").replace(" ", "_")
    x = re.sub(r"[^A-Za-z0-9_\-]+", "_", x)
    x = re.sub(r"_+", "_", x).strip("_")
    return x


def mkey(*parts: str) -> str:
    return "__".join(_sanitize_token(p) for p in parts if p is not None and str(p) != "")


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
    """Compute one per-UID summary record.

    Conventions:
    - `*__cellpos_rate__raw__rate`  : fraction of cells with >=1 event (cell-level probability).
    - `*__event_frac_*__raw__rate`  : fraction of events among all events (event-level composition).
    - Conditional probabilities use mask intersections (never rate/rate).
    - Times are computed on finite values; event times are typically conditioned on event-positive cells.
    """
    rec: Dict[str, float] = {}

    # ----------------------------- parameters -----------------------------
    p_row = df_params.loc[df_params["uid"].astype(int) == int(uid)]
    if p_row.empty:
        return uid, {}

    for p in changing_params:
        rec[p] = float(p_row[p].iloc[0])

    n_cells                 = int(df_cell_stats.shape[1]) if (df_cell_stats is not None and df_cell_stats.shape[1] > 0) else int(n_cells_meta)
    rec["n_cells"]          = float(n_cells)
    eps_cells               = 1.0 / max(2.0 * n_cells, 2.0)

    rad54_fp                = float(p_row["rad54_footprint"].iloc[0]) if "rad54_footprint" in p_row.columns else float("nan")
    mismatch_gap            = float(p_row["mismatch_gap"].iloc[0]) if "mismatch_gap" in p_row.columns else float("nan")
    ksize                   = float(df_params["ksize"].iloc[0])
    base_min                = ksize + mismatch_gap + rad54_fp

    # ----------------------------- base arrays -----------------------------
    n_dloop                 = row_or_empty(df_cell_stats, "n_dloops")
    if n_dloop.size == 0:
        return uid, rec

    n_hom                   = row_or_empty(df_cell_stats, "n_homologous_dloops")
    n_het                   = row_or_empty(df_cell_stats, "n_heterologous_dloops")

    t_asso                  = row_or_empty(df_cell_stats, "t_1st_association")
    t_dloop                 = row_or_empty(df_cell_stats, "t_1st_dloop")
    t_rec                   = row_or_empty(df_cell_stats, "t_recombination")

    d_size                  = row_or_empty(df_cell_stats, "avg_dloop_size")
    d_stay                  = row_or_empty(df_cell_stats, "avg_dloop_stay")

    # ----------------------------- masks -----------------------------
    mask_dloop_pos          = np.isfinite(n_dloop) & (n_dloop > 0)

    mask_hom_pos            = (
        (n_hom.size == n_dloop.size) & np.isfinite(n_hom) & (n_hom > 0)
        if n_hom.size else np.zeros_like(n_dloop, dtype=bool)
    )
    mask_het_pos            = (
        (n_het.size == n_dloop.size) & np.isfinite(n_het) & (n_het > 0)
        if n_het.size else np.zeros_like(n_dloop, dtype=bool)
    )

    mask_rec_pos            = (t_rec.size == n_dloop.size) & np.isfinite(t_rec) & (t_rec > 0)

    # ======================================================================
    # DLOOP — COUNTS (cell-level intensity) + CELL-POSITIVE RATES
    # ======================================================================

    rec["global__dloop__count__raw__total"]             = safe_sum(n_dloop)
    rec["global__dloop__count__per_cell__mean"]         = safe_mean(n_dloop)
    rec["global__dloop__count__per_cell__median"]       = safe_median(n_dloop)

    rec["global__dloop__n_pos_cells__raw__count"]       = float(int(np.count_nonzero(mask_dloop_pos)))
    rec["global__dloop__cellpos_rate__raw__rate"]       = safe_rate(rec["global__dloop__n_pos_cells__raw__count"], n_cells)
    rec["global__dloop__cellpos_rate__raw__logit"]      = safe_logit(rec["global__dloop__cellpos_rate__raw__rate"], eps=eps_cells)

    rec["global__dloop__count__per_pos_cell__mean"]     = safe_div(
        rec["global__dloop__count__raw__total"],
        rec["global__dloop__n_pos_cells__raw__count"],
    )
    rec["global__dloop__count__per_pos_cell__median"]   = safe_median(n_dloop[mask_dloop_pos])

    if n_hom.size == n_dloop.size:
        rec["hom__dloop__count__raw__total"]            = safe_sum(n_hom)
        rec["hom__dloop__count__per_cell__mean"]        = safe_mean(n_hom)

        rec["hom__dloop__n_pos_cells__raw__count"]      = float(int(np.count_nonzero(mask_hom_pos)))
        rec["hom__dloop__cellpos_rate__raw__rate"]      = safe_rate(rec["hom__dloop__n_pos_cells__raw__count"], n_cells)
        rec["hom__dloop__cellpos_rate__raw__logit"]     = safe_logit(rec["hom__dloop__cellpos_rate__raw__rate"], eps=eps_cells)

        rec["hom__dloop__count__per_pos_cell__mean"]    = safe_div(
            rec["hom__dloop__count__raw__total"],
            rec["hom__dloop__n_pos_cells__raw__count"],
        )
        rec["hom__dloop__count__per_pos_cell__median"]  = safe_median(n_hom[mask_hom_pos])

    if n_het.size == n_dloop.size:
        rec["het__dloop__count__raw__total"]            = safe_sum(n_het)
        rec["het__dloop__count__per_cell__mean"]        = safe_mean(n_het)

        rec["het__dloop__n_pos_cells__raw__count"]      = float(int(np.count_nonzero(mask_het_pos)))
        rec["het__dloop__cellpos_rate__raw__rate"]      = safe_rate(rec["het__dloop__n_pos_cells__raw__count"], n_cells)
        rec["het__dloop__cellpos_rate__raw__logit"]     = safe_logit(rec["het__dloop__cellpos_rate__raw__rate"], eps=eps_cells)

        rec["het__dloop__count__per_pos_cell__mean"]    = safe_div(
            rec["het__dloop__count__raw__total"],
            rec["het__dloop__n_pos_cells__raw__count"],
        )
        rec["het__dloop__count__per_pos_cell__median"]  = safe_median(n_het[mask_het_pos])

    # ======================================================================
    # DLOOP — EVENT COMPOSITION (event-level fractions)
    # ======================================================================

    if (
        ("hom__dloop__count__raw__total" in rec)
        and ("het__dloop__count__raw__total" in rec)
        and (rec["global__dloop__count__raw__total"] > 0)
    ):
        p_hom_evt                                   = safe_div(rec["hom__dloop__count__raw__total"], rec["global__dloop__count__raw__total"])
        p_het_evt                                   = safe_div(rec["het__dloop__count__raw__total"], rec["global__dloop__count__raw__total"])

        rec["global__dloop__event_frac_hom__raw__rate"]   = clip01(p_hom_evt)
        rec["global__dloop__event_frac_het__raw__rate"]   = clip01(p_het_evt)

        eps_evt                                     = 1.0 / max(2.0 * max(rec["global__dloop__count__raw__total"], 1.0), 2.0)
        rec["global__dloop__event_frac_hom__raw__logit"]  = safe_logit(rec["global__dloop__event_frac_hom__raw__rate"], eps=eps_evt)
        rec["global__dloop__event_frac_het__raw__logit"]  = safe_logit(rec["global__dloop__event_frac_het__raw__rate"], eps=eps_evt)

    # Among DLOOP-POSITIVE CELLS: fraction that are hom-positive vs het-positive
    n_pos_any                                      = rec.get("global__dloop__n_pos_cells__raw__count", 0.0)
    if n_pos_any > 0 and ("hom__dloop__n_pos_cells__raw__count" in rec) and ("het__dloop__n_pos_cells__raw__count" in rec):
        rec["global__dloop__cellpos_frac_hom__cond_dloop__rate"] = clip01(
            safe_div(rec["hom__dloop__n_pos_cells__raw__count"], n_pos_any)
        )
        rec["global__dloop__cellpos_frac_het__cond_dloop__rate"] = clip01(
            safe_div(rec["het__dloop__n_pos_cells__raw__count"], n_pos_any)
        )

    # ======================================================================
    # TIMES — association / first dloop / recomb  (robust summaries)
    # ======================================================================

    if t_asso.size == n_dloop.size:
        x                                           = t_asso[np.isfinite(t_asso)]
        rec["global__association__time__raw__median"] = safe_median(x)
        rec["global__association__time__raw__q10"]    = safe_q(x, 0.10)
        rec["global__association__time__raw__q90"]    = safe_q(x, 0.90)

    if t_dloop.size == n_dloop.size:
        x                                           = t_dloop[np.isfinite(t_dloop) & mask_dloop_pos]
        rec["global__dloop__time__raw__median"]       = safe_median(x)
        rec["global__dloop__time__raw__q10"]          = safe_q(x, 0.10)
        rec["global__dloop__time__raw__q90"]          = safe_q(x, 0.90)

    if t_rec.size == n_dloop.size:
        x                                           = t_rec[np.isfinite(t_rec) & mask_rec_pos]
        rec["global__recomb__time__raw__median"]      = safe_median(x)
        rec["global__recomb__time__raw__q10"]         = safe_q(x, 0.10)
        rec["global__recomb__time__raw__q90"]         = safe_q(x, 0.90)

    # ----------------------------- delta times (medians) -----------------------------
    t_dloop_med                                    = rec.get("global__dloop__time__raw__median", float("nan"))
    t_asso_med                                     = rec.get("global__association__time__raw__median", float("nan"))
    t_recomb_med                                   = rec.get("global__recomb__time__raw__median", float("nan"))

    if np.isfinite(t_dloop_med) and np.isfinite(t_asso_med):
        rec["global__time__delta_dloop-association__raw__median"] = t_dloop_med - t_asso_med
    if np.isfinite(t_recomb_med) and np.isfinite(t_dloop_med):
        rec["global__time__delta_recomb-dloop__raw__median"]      = t_recomb_med - t_dloop_med
    if np.isfinite(t_recomb_med) and np.isfinite(t_asso_med):
        rec["global__time__delta_recomb-association__raw__median"] = t_recomb_med - t_asso_med

    # ======================================================================
    # RECOMB — rates + conditionals (mask intersections)
    # ======================================================================

    if t_rec.size == n_dloop.size:
        n_rec_cells                                 = int(np.count_nonzero(mask_rec_pos))
        rec["global__recomb__cellpos_rate__raw__rate"]  = safe_rate(n_rec_cells, n_cells)
        rec["global__recomb__cellpos_rate__raw__logit"] = safe_logit(rec["global__recomb__cellpos_rate__raw__rate"], eps=eps_cells)

        n_dpos                                      = int(np.count_nonzero(mask_dloop_pos))
        n_rec_and_dpos                              = int(np.count_nonzero(mask_rec_pos & mask_dloop_pos))
        rec["global__recomb__cellpos_rate__cond_dloop__rate"] = clip01(safe_div(n_rec_and_dpos, n_dpos))

    recomb_donor_row                               = (
        df_cell_stats.loc["recomb_donor", :]
        if (df_cell_stats is not None and "recomb_donor" in df_cell_stats.index)
        else None
    )

    if recomb_donor_row is not None and t_rec.size == n_dloop.size:
        donors_arr                                  = recomb_donor_row.astype(str).to_numpy()

        mask_rec_het                                = mask_rec_pos & (donors_arr == "H")
        mask_rec_hom                                = mask_rec_pos & (donors_arr != "H")

        n_het_rec_cells                             = int(np.count_nonzero(mask_rec_het))
        n_hom_rec_cells                             = int(np.count_nonzero(mask_rec_hom))

        rec["het__recomb__cellpos_rate__raw__rate"]  = safe_rate(n_het_rec_cells, n_cells)
        rec["hom__recomb__cellpos_rate__raw__rate"]  = safe_rate(n_hom_rec_cells, n_cells)

        if n_hom.size == n_dloop.size:
            n_hom_dpos                               = int(np.count_nonzero(mask_hom_pos))
            rec["hom__recomb__cellpos_rate__cond_dloop__rate"] = clip01(
                safe_div(int(np.count_nonzero(mask_rec_hom & mask_hom_pos)), n_hom_dpos)
            )
        if n_het.size == n_dloop.size:
            n_het_dpos                               = int(np.count_nonzero(mask_het_pos))
            rec["het__recomb__cellpos_rate__cond_dloop__rate"] = clip01(
                safe_div(int(np.count_nonzero(mask_rec_het & mask_het_pos)), n_het_dpos)
            )

        for d in donors:
            d_str                                   = str(d)
            sc                                      = f"donor__{_sanitize_token(d_str)}"
            mask_rec_d                              = mask_rec_pos & (donors_arr == d_str)
            n_rec_d                                 = int(np.count_nonzero(mask_rec_d))

            rec[mkey(sc, "recomb", "cellpos_rate", "raw", "rate")]  = safe_rate(n_rec_d, n_cells)
            rec[mkey(sc, "recomb", "cellpos_rate", "raw", "logit")] = safe_logit(
                rec[mkey(sc, "recomb", "cellpos_rate", "raw", "rate")],
                eps=eps_cells,
            )

    # ======================================================================
    # DONOR-SPECIFIC DLOOPS — explicit cell-level summaries
    # ======================================================================

    for d in donors:
        d_str                                       = str(d)
        sc                                          = f"donor__{_sanitize_token(d_str)}"

        dn                                          = row_or_empty(df_cell_stats, f"{d_str}_n_dloops")
        dt_asso                                     = row_or_empty(df_cell_stats, f"{d_str}_t_1st_association")
        dt_dlp                                      = row_or_empty(df_cell_stats, f"{d_str}_t_1st_dloop")
        dsz                                         = row_or_empty(df_cell_stats, f"{d_str}_avg_dloop_size")
        dbp                                         = row_or_empty(df_cell_stats, f"{d_str}_n_bp_associated")

        if dn.size != n_dloop.size:
            continue

        mask_dn_pos                                 = np.isfinite(dn) & (dn > 0)

        rec[mkey(sc, "dloop", "count", "raw", "total")]          = safe_sum(dn)
        rec[mkey(sc, "dloop", "count", "per_cell", "mean")]      = safe_mean(dn)

        rec[mkey(sc, "dloop", "n_pos_cells", "raw", "count")]    = float(int(np.count_nonzero(mask_dn_pos)))
        rec[mkey(sc, "dloop", "cellpos_rate", "raw", "rate")]    = safe_rate(rec[mkey(sc, "dloop", "n_pos_cells", "raw", "count")], n_cells)
        rec[mkey(sc, "dloop", "cellpos_rate", "raw", "logit")]   = safe_logit(rec[mkey(sc, "dloop", "cellpos_rate", "raw", "rate")], eps=eps_cells)

        rec[mkey(sc, "dloop", "count", "per_pos_cell", "mean")]  = safe_div(
            rec[mkey(sc, "dloop", "count", "raw", "total")],
            rec[mkey(sc, "dloop", "n_pos_cells", "raw", "count")],
        )
        rec[mkey(sc, "dloop", "count", "per_pos_cell", "median")] = safe_median(dn[mask_dn_pos])

        # donor association time (unconditional)
        if dt_asso.size == n_dloop.size:
            x                                       = dt_asso[np.isfinite(dt_asso)]
            rec[mkey(sc, "association", "time", "raw", "median")] = safe_median(x)
            rec[mkey(sc, "association", "time", "raw", "q10")]    = safe_q(x, 0.10)
            rec[mkey(sc, "association", "time", "raw", "q90")]    = safe_q(x, 0.90)

        # donor dloop time (conditional on donor-positive)
        if dt_dlp.size == n_dloop.size:
            x                                       = dt_dlp[np.isfinite(dt_dlp) & mask_dn_pos]
            rec[mkey(sc, "dloop", "time", "raw", "median")] = safe_median(x)
            rec[mkey(sc, "dloop", "time", "raw", "q10")]    = safe_q(x, 0.10)
            rec[mkey(sc, "dloop", "time", "raw", "q90")]    = safe_q(x, 0.90)

        # donor dloop size (conditional)
        if dsz.size == n_dloop.size:
            x                                       = mask_by_count(dsz, dn)
            rec[mkey(sc, "dloop", "size", "raw", "median")] = safe_median(x)
            rec[mkey(sc, "dloop", "size", "raw", "q10")]    = safe_q(x, 0.10)
            rec[mkey(sc, "dloop", "size", "raw", "q90")]    = safe_q(x, 0.90)

            if np.isfinite(rad54_fp):
                rec[mkey(sc, "dloop", "size", "corr_fp", "median")] = rec[mkey(sc, "dloop", "size", "raw", "median")] - rad54_fp
                rec[mkey(sc, "dloop", "size", "corr_fp", "q90")]    = rec[mkey(sc, "dloop", "size", "raw", "q90")] - rad54_fp

        # donor bp associated (totals + per-cell mean)
        if dbp.size == n_dloop.size:
            rec[mkey(sc, "dloop", "bp", "raw", "total")]     = safe_sum(dbp)
            rec[mkey(sc, "dloop", "bp", "per_cell", "mean")] = safe_mean(dbp)

    # ======================================================================
    # Details-based event-level summaries (kept separate)
    # ======================================================================

    if df_dloops_details is not None and not df_dloops_details.empty:

        # ----------------------------- GLOBAL: all D-loop events -----------------------------
        if "size" in df_dloops_details.columns:
            x = to_float_array(df_dloops_details["size"])
            rec["global__dloop__size__event__mean"]     = safe_mean(x)
            rec["global__dloop__size__event__median"]   = safe_median(x)
            rec["global__dloop__size__event__q10"]      = safe_q(x, 0.10)
            rec["global__dloop__size__event__q90"]      = safe_q(x, 0.90)

            rec["global__dloop__size__corr_fp_event__median"]     = rec["global__dloop__size__event__median"]  - rad54_fp
            rec["global__dloop__size__corr_fp_event__q90"]        = rec["global__dloop__size__event__q90"]     - rad54_fp
            rec["global__dloop__size__excess_min_event__median"]  = rec["global__dloop__size__event__median"] - base_min

        # Use "period" as event-level stay if available
        if "period" in df_dloops_details.columns:
            x = to_float_array(df_dloops_details["period"])
            rec["global__dloop__stay__event__median"]   = safe_median(x)
            rec["global__dloop__stay__event__q10"]      = safe_q(x, 0.10)
            rec["global__dloop__stay__event__q90"]      = safe_q(x, 0.90)

        # ----------------------------- HOM/HET split (event-level size only) -----------------------------
        if "donor" in df_dloops_details.columns and "size" in df_dloops_details.columns:
            donor_col = df_dloops_details["donor"].astype(str)
            het_mask_evt = (donor_col == "H")

            hom_df = df_dloops_details.loc[~het_mask_evt]
            het_df = df_dloops_details.loc[het_mask_evt]

            for sub_df, sc in [(hom_df, "hom"), (het_df, "het")]:
                if sub_df.empty:
                    continue

                x = to_float_array(sub_df["size"])
                rec[mkey(sc, "dloop", "size", "event", "median")]   = safe_median(x)
                rec[mkey(sc, "dloop", "size", "event", "q10")]      = safe_q(x, 0.10)
                rec[mkey(sc, "dloop", "size", "event", "q90")]      = safe_q(x, 0.90)

                rec[mkey(sc, "dloop", "size", "corr_fp_event", "median")] = (
                        rec[mkey(sc, "dloop", "size", "event", "median")] - rad54_fp)

                rec[mkey(sc, "dloop", "size", "corr_fp_event", "q90")]    = (
                        rec[mkey(sc, "dloop", "size", "event", "q90")] - rad54_fp)

                rec[mkey(sc, "dloop", "size", "excess_min_event", "median")] = (
                    rec[mkey(sc, "dloop", "size", "event", "median")] - base_min)


        # ----------------------------- DONOR: event-level (e.g., LYS2) -----------------------------
        donor_col = df_dloops_details["donor"].astype(str)
        for d in donors:
            d_str = str(d)
            sc = f"donor_{_sanitize_token(d_str)}"

            sub_df = df_dloops_details.loc[donor_col == d_str]
            if sub_df.empty:
                continue

            if "size" in sub_df.columns:
                x = to_float_array(sub_df["size"])
                rec[mkey(sc, "dloop", "size", "event", "median")] = safe_median(x)
                rec[mkey(sc, "dloop", "size", "event", "q10")] = safe_q(x, 0.10)
                rec[mkey(sc, "dloop", "size", "event", "q90")] = safe_q(x, 0.90)

                rec[mkey(sc, "dloop", "size", "corr_fp_event", "median")] = (
                    rec[mkey(sc, "dloop", "size", "event", "median")] - rad54_fp)

                rec[mkey(sc, "dloop", "size", "corr_fp_event", "q90")] = (
                    rec[mkey(sc, "dloop", "size", "event", "q90")] - rad54_fp)

                rec[mkey(sc, "dloop", "size", "excess_min_event", "median")] = (
                    rec[mkey(sc, "dloop", "size", "event", "median")] - base_min)


    # ----------------------------- rounding for stable TSV diffs -----------------------------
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
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    vmin = float(np.nanmin(df[metric].to_numpy(dtype=float)))
    vmax = float(np.nanmax(df[metric].to_numpy(dtype=float)))

    n_pairs = len(param_pairs)
    if n_pairs <= 0:
        return

    n_cols = math.ceil(math.sqrt(n_pairs))
    n_rows = math.ceil(n_pairs / n_cols)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), constrained_layout=True)
    axes = np.array(axes).ravel()

    for ax, (px, py) in zip(axes, param_pairs):
        if px not in df.columns or py not in df.columns:
            ax.set_axis_off()
            continue

        sub = df[[px, py, metric]].dropna(subset=[px, py])
        if sub.empty:
            ax.set_axis_off()
            continue

        if agg == "median":
            grouped = sub.groupby([px, py], as_index=False)[metric].median()
        else:
            grouped = sub.groupby([px, py], as_index=False)[metric].mean()

        pivot = grouped.pivot(index=py, columns=px, values=metric).sort_index(axis=0).sort_index(axis=1)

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

    for k in range(len(param_pairs), len(axes)):
        fig.delaxes(axes[k])

    safe_name = metric.replace("/", "_").replace(" ", "_")
    out_path = os.path.join(out_dir, f"heatmaps_{safe_name}.{plot_format}")
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------
# Batch-level driver
# ---------------------------------------------------------------------

def compute_stats_summary(
    *,
    stats_dict: Dict[int, pd.DataFrame],
    dloops_dict: Dict[int, pd.DataFrame],
    df_params: pd.DataFrame,
    changing_params: Sequence[str],
    donors: Sequence[str],
    n_cells: int,
    num_workers: int,
) -> pd.DataFrame:
    u_stats = set(stats_dict.keys())
    u_dloops = set(dloops_dict.keys())
    common = sorted(u_stats & u_dloops)

    if not common:
        return pd.DataFrame()

    records: Dict[int, Dict[str, float]] = {}

    with ProcessPoolExecutor(max_workers=int(num_workers)) as ex:
        futs = [
            ex.submit(
                process_single_uid,
                uid,
                stats_dict[uid],
                dloops_dict[uid],
                df_params,
                list(changing_params),
                list(donors),
                int(n_cells),
            )
            for uid in common
        ]

        for fut in tqdm(as_completed(futs), total=len(futs), desc="[STATS]".ljust(18), ncols=120):
            try:
                uid_out, rec = fut.result()
                if rec:
                    records[int(uid_out)] = rec
            except Exception as e:
                print(f"[STATS] WARNING: uid failed: {e}", flush=True)

    if not records:
        return pd.DataFrame()

    rank_metric = "global__dloop__count__per_cell__mean"
    df_summary = utils.rank_simulations(
        records=records,
        criteria=[(rank_metric, "descending")],
    )

    if df_summary.index.name is None:
        df_summary.index.name = "uid"

    return df_summary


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
) -> None:
    batch_dir_path = Path(batch_dir).expanduser().resolve()
    if not batch_dir_path.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir_path}")

    print(f"[STATS] Batch dir: {batch_dir_path}", flush=True)

    meta, _all_dlc, _all_ecdf, all_stats, all_dloops, load_results = loader.load(
        batch_dir=batch_dir_path,
        what=["stats", "dloops"],
        strict=True,
        workers=int(n_threads),
        limit=None,
        use_cache=True,
        show_progress=True,
    )

    n_ok = sum(int(ok) for _, ok, _ in load_results) if load_results else len(meta.get("sim_ids", []))
    print(f"[STATS] Loaded {n_ok} simulations with stats + dloops.", flush=True)

    df_params = pd.read_csv(Path(meta["params_path"]), sep="\t")
    donors: List[str] = list(meta["donors"])
    n_cells_meta = int(meta["n_cells"])

    ignore = {"uid", "n_cells", "capture_every"}
    changing_params = [
        c for c in df_params.columns
        if c not in ignore and df_params[c].nunique(dropna=True) > 1
    ]

    print(f"[STATS] donors: {donors}", flush=True)
    print(f"[STATS] changing_params: {changing_params}", flush=True)

    analysis_dir = Path(output_dir) if output_dir is not None else (batch_dir_path / "analysis" / "statistics")
    plots_dir = analysis_dir / "plots" / "stats_heatmaps"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    df_summary = compute_stats_summary(
        stats_dict=all_stats,
        dloops_dict=all_dloops,
        df_params=df_params,
        changing_params=changing_params,
        donors=donors,
        n_cells=n_cells_meta,
        num_workers=int(n_threads),
    )

    if df_summary.empty:
        print("[STATS] ERROR: no summary produced.", flush=True)
        return

    out_summary = analysis_dir / "stats_summary.tsv"
    df_summary.to_csv(out_summary, sep="\t", index=True)
    print(f"[STATS] Wrote: {out_summary}", flush=True)

    keep_metrics = [c for c in KEY_METRICS_FLAT if c in df_summary.columns]
    df_summary_lite = df_summary[changing_params + keep_metrics]
    out_summary_lite = analysis_dir / "stats_summary_lite.tsv"
    df_summary_lite.to_csv(out_summary_lite, sep="\t", index=True)
    print(f"[STATS] Wrote: {out_summary_lite}", flush=True)

    if do_heatmaps and pairs_to_plot:
        metrics = detect_metric_columns(df_summary=df_summary_lite, df_params=df_params)
        print(f"[STATS] Heatmaps: {len(metrics)} metrics x {len(pairs_to_plot)} pairs", flush=True)

        for metric in metrics:
            try:
                make_heatmaps_for_metric(
                    df=df_summary_lite,
                    metric=metric,
                    param_pairs=list(pairs_to_plot),
                    out_dir=str(plots_dir),
                    dpi=int(heatmap_dpi),
                    plot_format=str(figure_format),
                    agg=str(heatmap_agg),
                )
            except Exception as e:
                print(f"[STATS] WARNING: heatmap failed for {metric}: {e}", flush=True)

    print("[STATS] Done.", flush=True)


if __name__ == "__main__":
    BATCH_DIR = "/home/adminico/Documents/projects-data/genomatch/HPC/sobol/M5-2025-12-22-Nano"
    OUTPUT_DIR = None

    DO_HEATMAPS = False
    PAIRS_TO_PLOT = [
        ("kon", "koff1"),
        ("kext", "koff1"),
        ("koff2", "kre"),
    ]

    main(
        batch_dir=BATCH_DIR,
        output_dir=OUTPUT_DIR,
        n_threads=12,
        figure_format="png",
        do_heatmaps=DO_HEATMAPS,
        pairs_to_plot=PAIRS_TO_PLOT,
        heatmap_dpi=200,
        heatmap_agg="mean",
    )