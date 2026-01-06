from __future__ import annotations

"""
Genomatch stats.py

This script computes per-UID aggregated metrics from:
  - per-cell statistics (df_cell_stats: index=metric rows, columns=cells)
  - per-D-loop details (df_dloops_details: columns like donor/size/period/time_to_dloop/...)
  - parameter grid (df_params, includes uid and model parameters)

Main objective
--------------
Make metric names human-readable and sortable using a strict grammar:

    <scope>__<object>__<quantity>__<operator>__<stat>

Where:
- scope    : global | hom | het | donor__<NAME>
- object   : dloop | association | recomb | time | contact | move | ...
- quantity : count | rate | size | stay | bp | time | ...
- operator : raw | per_cell | per_pos_cell | cond_dloop | corr_fp | excess_min | delta_<A>-<B> | ...
- stat     : total | mean | median | q10 | q90 | rate | logit | count

Design principles
-----------------
- One concept = one canonical metric name (avoid near-duplicates).
- Use NaN (not 0) for undefined conditional metrics.
- Keep parameter columns unchanged.
- Produce a "lite" dataframe with parameters + key metrics.
"""

import math
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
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
    # Event gating + early timing
    "initiation": [
        "global__association__time__raw__median",
        "global__association__time__raw__q10",
        "global__dloop__rate__raw__logit",
        "global__dloop__count__per_cell__mean",
        "global__time__time__raw_dloop__median",
        "global__time__time__raw_dloop__q10",
    ],
    # Size/stability/intensity (including conditional + corrected)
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
    # Recombination + timing deltas
    "resolution": [
        "global__recomb__rate__raw__logit",
        "global__recomb__rate__cond_dloop__rate",
        "global__time__time__raw_recomb__median",
        "global__time__time__raw_recomb__q90",
        "global__time__time__delta_recomb-dloop__median",
        "global__time__time__delta_dloop-association__median",
    ],
    # Hom/het balance + rates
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
    """Sanitize a token to be metric-name safe."""
    x = str(x)
    x = x.replace("/", "_").replace(" ", "_")
    x = re.sub(r"[^A-Za-z0-9_\-]+", "_", x)
    x = re.sub(r"_+", "_", x).strip("_")
    return x


def mkey(*parts: str) -> str:
    """Build a metric key with the standard delimiter."""
    return "__".join(_sanitize_token(p) for p in parts if p is not None and str(p) != "")


# ---------------------------------------------------------------------
# Numeric hygiene
# ---------------------------------------------------------------------

def _to_float_array(x: pd.Series | np.ndarray) -> np.ndarray:
    """Convert a row/series to a float array, coercing non-numeric to NaN."""
    if isinstance(x, pd.Series):
        arr = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    else:
        arr = np.asarray(x, dtype=float)
    arr = np.where(np.isfinite(arr), arr, np.nan)
    return arr


def _safe_mean(arr: np.ndarray) -> float:
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0 or np.isnan(arr).all():
        return float("nan")
    return float(np.nanmean(arr))


def _safe_median(arr: np.ndarray) -> float:
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0 or np.isnan(arr).all():
        return float("nan")
    return float(np.nanmedian(arr))


def _safe_sum(arr: np.ndarray) -> float:
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.nansum(arr))


def _safe_quantile(arr: np.ndarray, q: float) -> float:
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(np.quantile(arr, q))


def _rate(n: float, d: float) -> float:
    """Safe rate in [0..1] (returns NaN if denominator <=0)."""
    d = float(d)
    if d <= 0:
        return float("nan")
    return float(n) / d


def _logit(p: float, *, eps: float) -> float:
    """Numerically stable logit with clipping."""
    if p is None or not np.isfinite(p):
        return float("nan")
    p = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log(p / (1.0 - p)))


def _safe_div(num: float, den: float) -> float:
    """Safe division: return NaN if denominator is not strictly positive."""
    try:
        num = float(num)
        den = float(den)
    except Exception:
        return float("nan")
    if not np.isfinite(num) or not np.isfinite(den) or den <= 0.0:
        return float("nan")
    return num / den


def _clip01(x: float) -> float:
    """Clip a float into [0, 1], keeping NaN as NaN."""
    if x is None or not np.isfinite(x):
        return float("nan")
    return float(np.clip(float(x), 0.0, 1.0))


# ---------------------------------------------------------------------
# Schema helpers (input row names)
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class DonorRows:
    n_dloops: str
    t_1st_association: str
    t_1st_dloop: str
    t_recombination: str
    avg_dloop_size: str
    n_bp_associated: str


def _donor_rows(donor: str) -> DonorRows:
    donor = str(donor)
    return DonorRows(
        n_dloops=f"{donor}_n_dloops",
        t_1st_association=f"{donor}_t_1st_association",
        t_1st_dloop=f"{donor}_t_1st_dloop",
        t_recombination=f"{donor}_t_recombination",
        avg_dloop_size=f"{donor}_avg_dloop_size",
        n_bp_associated=f"{donor}_n_bp_associated",
    )


def _row_or_nan(df: pd.DataFrame, row: str) -> np.ndarray:
    """Return numeric row values (float array). Missing row -> empty array."""
    if df is None or row not in df.index:
        return np.array([], dtype=float)
    return _to_float_array(df.loc[row, :])


def _mask_by_count(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Mask values where counts == 0, keeping NaN elsewhere."""
    if values.size == 0 or counts.size == 0:
        return values
    out = np.array(values, dtype=float, copy=True)
    out = np.where(counts > 0, out, np.nan)
    return out


# ---------------------------------------------------------------------
# Metric builders (canonical summaries)
# ---------------------------------------------------------------------

def _summarize_counts(
    counts: np.ndarray,
    *,
    n_cells: int,
    scope: str,
    obj: str,
    quantity: str = "count",
) -> Dict[str, float]:
    """
    Summaries for per-cell count arrays.

    Outputs:
    - <...>__raw__total
    - <...>__per_cell__(mean/median)
    - <...>__n_pos_cells__raw__count
    - <...>__rate__raw__(rate/logit)
    """
    if counts.size == 0 or n_cells <= 0:
        return {}

    counts = np.asarray(counts, dtype=float)

    total = _safe_sum(counts)
    mean = _safe_mean(counts)
    median = _safe_median(counts)

    n_pos = int(np.count_nonzero(counts > 0))
    pos_rate = _rate(n_pos, n_cells)

    eps = 1.0 / max(2.0 * n_cells, 2.0)
    pos_logit = _logit(pos_rate, eps=eps)

    return {
        mkey(scope, obj, quantity, "raw", "total"): total,
        mkey(scope, obj, quantity, "per_cell", "mean"): mean,
        mkey(scope, obj, quantity, "per_cell", "median"): median,
        mkey(scope, obj, "n_pos_cells", "raw", "count"): float(n_pos),
        mkey(scope, obj, "rate", "raw", "rate"): pos_rate,
        mkey(scope, obj, "rate", "raw", "logit"): pos_logit,
    }


def _summarize_time(
    times: np.ndarray,
    *,
    mask: Optional[np.ndarray],
    scope: str,
    label: str,
) -> Dict[str, float]:
    """Summaries for event times (mean/median/q10/q90) under a mask."""
    if times.size == 0:
        return {}

    times = np.asarray(times, dtype=float)
    finite = np.isfinite(times)
    use = finite if mask is None else (finite & mask)
    x = times[use]

    out = {
        mkey(scope, "time", "time", f"raw_{label}", "mean"): float("nan"),
        mkey(scope, "time", "time", f"raw_{label}", "median"): float("nan"),
        mkey(scope, "time", "time", f"raw_{label}", "q10"): float("nan"),
        mkey(scope, "time", "time", f"raw_{label}", "q90"): float("nan"),
    }
    if x.size == 0:
        return out

    out[mkey(scope, "time", "time", f"raw_{label}", "mean")] = _safe_mean(x)
    out[mkey(scope, "time", "time", f"raw_{label}", "median")] = _safe_median(x)
    out[mkey(scope, "time", "time", f"raw_{label}", "q10")] = _safe_quantile(x, 0.10)
    out[mkey(scope, "time", "time", f"raw_{label}", "q90")] = _safe_quantile(x, 0.90)
    return out


def _summarize_continuous(
    values: np.ndarray,
    *,
    mask: Optional[np.ndarray],
    scope: str,
    obj: str,
    quantity: str,
) -> Dict[str, float]:
    """Summaries for continuous values (mean/median/q10/q90) under an optional mask."""
    if values.size == 0:
        return {}

    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    use = finite if mask is None else (finite & mask)
    x = values[use]

    out = {
        mkey(scope, obj, quantity, "raw", "mean"): float("nan"),
        mkey(scope, obj, quantity, "raw", "median"): float("nan"),
        mkey(scope, obj, quantity, "raw", "q10"): float("nan"),
        mkey(scope, obj, quantity, "raw", "q90"): float("nan"),
    }
    if x.size == 0:
        return out

    out[mkey(scope, obj, quantity, "raw", "mean")] = _safe_mean(x)
    out[mkey(scope, obj, quantity, "raw", "median")] = _safe_median(x)
    out[mkey(scope, obj, quantity, "raw", "q10")] = _safe_quantile(x, 0.10)
    out[mkey(scope, obj, quantity, "raw", "q90")] = _safe_quantile(x, 0.90)
    return out


# ---------------------------------------------------------------------
# Derived/corrected metrics (canonical names)
# ---------------------------------------------------------------------

def _add_derived_metrics(rec: Dict[str, float], *, donors: Sequence[str]) -> None:
    """
    Add derived metrics to reduce cascade bias for sensitivity analyses.

    Derived categories:
    - Conditional intensity: count per positive cell.
    - Conditional conversion: recombination given D-loop positive.
    - Delta-time: phase-specific timing differences.
    - Corrected size: subtract rad54_footprint from sizes.
    - Excess size: subtract a minimal baseline (8 + mismatch_gap + footprint).
    """
    # Conditional intensity
    dloop_total = rec.get(mkey("global", "dloop", "count", "raw", "total"), float("nan"))
    dloop_pos_cells = rec.get(mkey("global", "dloop", "n_pos_cells", "raw", "count"), float("nan"))
    rec[mkey("global", "dloop", "count", "per_pos_cell", "mean")] = _safe_div(dloop_total, dloop_pos_cells)

    for sc in ("hom", "het"):
        tot = rec.get(mkey(sc, "dloop", "count", "raw", "total"), float("nan"))
        pos = rec.get(mkey(sc, "dloop", "n_pos_cells", "raw", "count"), float("nan"))
        rec[mkey(sc, "dloop", "count", "per_pos_cell", "mean")] = _safe_div(tot, pos)

    # Conditional conversion: recombination given dloop positive
    rec_rate = rec.get(mkey("global", "recomb", "rate", "raw", "rate"), float("nan"))
    dloop_rate = rec.get(mkey("global", "dloop", "rate", "raw", "rate"), float("nan"))
    rec[mkey("global", "recomb", "rate", "cond_dloop", "rate")] = _clip01(_safe_div(rec_rate, dloop_rate))

    for sc in ("hom", "het"):
        rr = rec.get(mkey(sc, "recomb", "rate", "raw", "rate"), float("nan"))
        dr = rec.get(mkey(sc, "dloop", "rate", "raw", "rate"), float("nan"))
        rec[mkey(sc, "recomb", "rate", "cond_dloop", "rate")] = _clip01(_safe_div(rr, dr))

    # Delta-time (medians)
    t_asso = rec.get(mkey("global", "association", "time", "raw", "median"), float("nan"))
    t_dloop = rec.get(mkey("global", "time", "time", "raw_dloop", "median"), float("nan"))
    t_rec = rec.get(mkey("global", "time", "time", "raw_recomb", "median"), float("nan"))

    rec[mkey("global", "time", "time", "delta_dloop-association", "median")] = (
        t_dloop - t_asso if (np.isfinite(t_dloop) and np.isfinite(t_asso)) else float("nan")
    )
    rec[mkey("global", "time", "time", "delta_recomb-dloop", "median")] = (
        t_rec - t_dloop if (np.isfinite(t_rec) and np.isfinite(t_dloop)) else float("nan")
    )
    rec[mkey("global", "time", "time", "delta_recomb-association", "median")] = (
        t_rec - t_asso if (np.isfinite(t_rec) and np.isfinite(t_asso)) else float("nan")
    )

    # Corrected sizes (subtract footprint)
    fp = rec.get("rad54_footprint", float("nan"))
    if np.isfinite(fp):
        for sc in ("global", "hom", "het"):
            for stat in ("median", "q90"):
                k = mkey(sc, "dloop", "size", "raw", stat)
                if k in rec and np.isfinite(rec.get(k, float("nan"))):
                    rec[mkey(sc, "dloop", "size", "corr_fp", stat)] = rec[k] - fp

        for d in donors:
            sc = mkey("donor", d)
            for stat in ("median", "q90"):
                k = mkey(sc, "dloop", "size", "raw", stat)
                if k in rec and np.isfinite(rec.get(k, float("nan"))):
                    rec[mkey(sc, "dloop", "size", "corr_fp", stat)] = rec[k] - fp

    # Excess size over baseline minimum (best-effort)
    mm = rec.get("mismatch_gap", float("nan"))
    if np.isfinite(mm) and np.isfinite(fp):
        base_min = 8.0 + mm + fp
        k_med = mkey("global", "dloop", "size", "raw", "median")
        if k_med in rec and np.isfinite(rec.get(k_med, float("nan"))):
            rec[mkey("global", "dloop", "size", "excess_min", "median")] = rec[k_med] - base_min


# ---------------------------------------------------------------------
# Per-UID summarization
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
    """Compute one per-UID summary record."""
    rec: Dict[str, float] = {}

    # Parameters
    row = df_params.loc[df_params["uid"].astype(int) == int(uid)]
    if row.empty:
        return uid, {}

    for p in changing_params:
        rec[p] = float(row[p].iloc[0])

    # n_cells
    n_cells = int(df_cell_stats.shape[1]) if df_cell_stats is not None and df_cell_stats.shape[1] > 0 else int(n_cells_meta)
    rec["n_cells"] = float(n_cells)

    # D-loop counts
    n_dloops = _row_or_nan(df_cell_stats, "n_dloops")
    n_hom = _row_or_nan(df_cell_stats, "n_homologous_dloops")
    n_het = _row_or_nan(df_cell_stats, "n_heterologous_dloops")

    if n_dloops.size == 0:
        return uid, rec

    n_dloops = np.asarray(n_dloops, dtype=float)
    mask_dloop = (n_dloops > 0)

    rec.update(_summarize_counts(n_dloops, n_cells=n_cells, scope="global", obj="dloop"))
    if n_hom.size == n_dloops.size:
        rec.update(_summarize_counts(n_hom, n_cells=n_cells, scope="hom", obj="dloop"))
    if n_het.size == n_dloops.size:
        rec.update(_summarize_counts(n_het, n_cells=n_cells, scope="het", obj="dloop"))

    # Association time (unmasked)
    t_asso = _row_or_nan(df_cell_stats, "t_1st_association")
    if t_asso.size > 0:
        finite = np.isfinite(t_asso)
        x = t_asso[finite]
        rec[mkey("global", "association", "time", "raw", "mean")] = _safe_mean(x) if x.size else float("nan")
        rec[mkey("global", "association", "time", "raw", "median")] = _safe_median(x) if x.size else float("nan")
        rec[mkey("global", "association", "time", "raw", "q10")] = _safe_quantile(x, 0.10) if x.size else float("nan")
        rec[mkey("global", "association", "time", "raw", "q90")] = _safe_quantile(x, 0.90) if x.size else float("nan")

    # D-loop time (masked)
    t_dloop = _row_or_nan(df_cell_stats, "t_1st_dloop")
    if t_dloop.size > 0:
        rec.update(_summarize_time(t_dloop, mask=mask_dloop, scope="global", label="dloop"))

    # D-loop size/stay (masked by counts)
    avg_size = _row_or_nan(df_cell_stats, "avg_dloop_size")
    stay = _row_or_nan(df_cell_stats, "avg_dloop_stay")

    if avg_size.size == n_dloops.size:
        rec.update(_summarize_continuous(_mask_by_count(avg_size, n_dloops), mask=None, scope="global", obj="dloop", quantity="size"))
    if stay.size == n_dloops.size:
        rec.update(_summarize_continuous(_mask_by_count(stay, n_dloops), mask=None, scope="global", obj="dloop", quantity="stay"))

    # Optional contact/move metrics
    for row_name, obj in [
        ("n_contacts", "contact"),
        ("n_contacts_cis", "contact_cis"),
        ("n_contacts_trans", "contact_trans"),
        ("n_moves", "move"),
        ("n_time_cis", "time_cis"),
        ("n_time_trans", "time_trans"),
    ]:
        arr = _row_or_nan(df_cell_stats, row_name)
        if arr.size > 0:
            rec.update(_summarize_continuous(arr, mask=None, scope="global", obj=obj, quantity="count"))

    # Per-donor metrics
    for d in donors:
        dr = _donor_rows(str(d))
        d_n = _row_or_nan(df_cell_stats, dr.n_dloops)
        if d_n.size != n_dloops.size:
            continue

        d_n = np.asarray(d_n, dtype=float)
        d_mask = (d_n > 0)
        sc = mkey("donor", d)

        rec.update(_summarize_counts(d_n, n_cells=n_cells, scope=sc, obj="dloop"))

        d_t1 = _row_or_nan(df_cell_stats, dr.t_1st_dloop)
        if d_t1.size > 0:
            rec.update(_summarize_time(d_t1, mask=d_mask, scope=sc, label="dloop"))

        d_tasso = _row_or_nan(df_cell_stats, dr.t_1st_association)
        if d_tasso.size > 0:
            finite = np.isfinite(d_tasso)
            x = d_tasso[finite]
            rec[mkey(sc, "association", "time", "raw", "mean")] = _safe_mean(x) if x.size else float("nan")
            rec[mkey(sc, "association", "time", "raw", "median")] = _safe_median(x) if x.size else float("nan")
            rec[mkey(sc, "association", "time", "raw", "q10")] = _safe_quantile(x, 0.10) if x.size else float("nan")
            rec[mkey(sc, "association", "time", "raw", "q90")] = _safe_quantile(x, 0.90) if x.size else float("nan")

        d_size = _row_or_nan(df_cell_stats, dr.avg_dloop_size)
        if d_size.size == n_dloops.size:
            rec.update(_summarize_continuous(_mask_by_count(d_size, d_n), mask=None, scope=sc, obj="dloop", quantity="size"))

        d_bp = _row_or_nan(df_cell_stats, dr.n_bp_associated)
        if d_bp.size == n_dloops.size:
            rec.update(_summarize_counts(d_bp, n_cells=n_cells, scope=sc, obj="dloop", quantity="bp"))

    # Hom/het from details (if available)
    if df_dloops_details is not None and not df_dloops_details.empty and "donor" in df_dloops_details.columns:
        het_mask = df_dloops_details["donor"].astype(str) == "H"
        hom_df = df_dloops_details.loc[~het_mask]
        het_df = df_dloops_details.loc[het_mask]

        for sub, sc in [(hom_df, "hom"), (het_df, "het")]:
            if sub.empty:
                continue
            if "size" in sub.columns:
                rec.update(_summarize_continuous(_to_float_array(sub["size"]), mask=None, scope=sc, obj="dloop", quantity="size"))
            if "period" in sub.columns:
                rec.update(_summarize_continuous(_to_float_array(sub["period"]), mask=None, scope=sc, obj="dloop", quantity="stay"))
            if "time_to_dloop" in sub.columns:
                rec.update(_summarize_continuous(_to_float_array(sub["time_to_dloop"]), mask=None, scope=sc, obj="time", quantity="time_to_dloop"))

    # Recombination
    t_rec = _row_or_nan(df_cell_stats, "t_recombination")
    if t_rec.size == n_dloops.size:
        recomb_mask = np.isfinite(t_rec) & (t_rec > 0)
        n_rec = int(np.count_nonzero(recomb_mask))

        rec[mkey("global", "recomb", "rate", "raw", "rate")] = _rate(n_rec, n_cells)
        eps = 1.0 / max(2.0 * n_cells, 2.0)
        rec[mkey("global", "recomb", "rate", "raw", "logit")] = _logit(rec[mkey("global", "recomb", "rate", "raw", "rate")], eps=eps)
        rec.update(_summarize_time(t_rec, mask=recomb_mask, scope="global", label="recomb"))

        rec_donor_row = df_cell_stats.loc["recomb_donor", :] if "recomb_donor" in df_cell_stats.index else None
        if rec_donor_row is not None:
            donors_arr = rec_donor_row.astype(str).to_numpy()

            n_het_rec = int(np.count_nonzero(donors_arr == "H"))
            n_hom_rec = max(n_rec - n_het_rec, 0)
            rec[mkey("het", "recomb", "rate", "raw", "rate")] = _rate(n_het_rec, n_cells)
            rec[mkey("hom", "recomb", "rate", "raw", "rate")] = _rate(n_hom_rec, n_cells)

            for d in donors:
                sc = mkey("donor", d)
                n_d = int(np.count_nonzero(donors_arr == str(d)))
                rec[mkey(sc, "recomb", "rate", "raw", "rate")] = _rate(n_d, n_cells)
                rec[mkey(sc, "recomb", "rate", "raw", "logit")] = _logit(rec[mkey(sc, "recomb", "rate", "raw", "rate")], eps=eps)

    # Fractions hom/het among all dloops (requires totals)
    total_dloops = rec.get(mkey("global", "dloop", "count", "raw", "total"), float("nan"))
    hom_total = rec.get(mkey("hom", "dloop", "count", "raw", "total"), float("nan"))
    het_total = rec.get(mkey("het", "dloop", "count", "raw", "total"), float("nan"))

    if np.isfinite(total_dloops) and total_dloops > 0 and np.isfinite(hom_total) and np.isfinite(het_total):
        p_hom = float(hom_total) / float(total_dloops)
        p_het = float(het_total) / float(total_dloops)
        eps_d = 1.0 / max(2.0 * max(total_dloops, 1.0), 2.0)

        rec[mkey("global", "dloop", "frac_hom", "raw", "rate")] = p_hom
        rec[mkey("global", "dloop", "frac_het", "raw", "rate")] = p_het
        rec[mkey("global", "dloop", "frac_hom", "raw", "logit")] = _logit(p_hom, eps=eps_d)
        rec[mkey("global", "dloop", "frac_het", "raw", "logit")] = _logit(p_het, eps=eps_d)

    # Derived metrics (conditional/corrected/deltas)
    _add_derived_metrics(rec, donors=donors)

    # Round floats
    for k in list(rec.keys()):
        v = rec[k]
        if isinstance(v, float) and np.isfinite(v):
            rec[k] = float(np.round(v, 6))

    return uid, rec


# ---------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------

def detect_metric_columns(df_summary: pd.DataFrame, df_params: pd.DataFrame) -> List[str]:
    """Detect metric columns by excluding parameter columns and reserved identifiers."""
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
    """For one metric, create a grid of heatmaps (one per parameter pair)."""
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
    """Compute the per-UID summary table (one row per UID)."""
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

    # Rank criterion: mean dloops per cell (interpretable and stable)
    rank_metric = mkey("global", "dloop", "count", "per_cell", "mean")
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
    """
    Batch entry point.

    Produces:
    - stats_summary.tsv : per-UID summary metrics (clean nomenclature)
    - stats_summary_lite.tsv : parameters + KEY_METRICS_FLAT
    - plots/stats_heatmaps/heatmaps_<metric>.<fmt> (optional)
    """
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
    BATCH_DIR = "/home/nicolas/Documents/projects-data/genomatch/HPC/2026-01-05-Nano"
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
