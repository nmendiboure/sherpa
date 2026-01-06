
from __future__ import annotations

import math
import os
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

KEY_METRICS = [
    "LYS2_bp_associated_mean_per_cell",
    "LYS2_dloop_n_cells_pos_logit",
    "LYS2_dloop_size_median",
    "LYS2_recomb_cells_logit",
    "LYS2_t_1st_dloop_median",
    "dloop_frac_hom_logit",
    "dloop_het_n_cells_pos_logit",
    "dloop_hom_n_cells_pos_logit",
    "dloop_n_cells_pos_logit",
    "dloop_n_mean_per_cell",
    "dloop_size_median",
    "dloop_size_q90",
    "dloop_stay_median",
    "dloop_stay_q90",
    "recomb_cells_logit",
    "recomb_het_cells_rate",
    "recomb_hom_cells_rate",
    "t_1st_association_median",
    "t_1st_association_q10",
    "t_1st_dloop_median",
    "t_1st_dloop_q10",
    "t_recomb_median",
    "t_recomb_q90",
]

# ---------------------------------------------------------------------
# Numeric hygiene
# ---------------------------------------------------------------------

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


def _add_derived_metrics(rec: Dict[str, float], *, donors: Sequence[str]) -> None:
    """
    Add derived / corrected metrics to a per-UID record.

    Rationale
    ---------
    Many outputs are hierarchical ("cascade"):

        association -> D-loop formation -> D-loop size/stability -> recombination

    A strong upstream parameter (e.g. rad54_footprint) can dominate global
    feature importances because it gates downstream events.

    We therefore add:
      1) Conditional metrics (given the event happened),
      2) Conditional probabilities / ratios,
      3) Corrected metrics that remove deterministic contributions (e.g. footprint),
      4) Delta-time metrics to isolate phase-specific timing.

    Important:
    - Use NaN (not 0) when a condition is not met. This avoids injecting fake
      zeros and lets ML models ignore undefined values.
    """
    # ------------------------------------------------------------------
    # Conditional intensity: D-loops per positive cell
    # ------------------------------------------------------------------
    dloop_total = rec.get("dloop_n_total", float("nan"))
    dloop_pos_cells = rec.get("dloop_n_cells_pos", float("nan"))
    rec["dloop_n_mean_per_pos_cell"] = _safe_div(dloop_total, dloop_pos_cells)

    # Hom/Het intensity (if available)
    rec["dloop_hom_n_mean_per_pos_cell"] = _safe_div(
        rec.get("dloop_hom_n_total", float("nan")),
        rec.get("dloop_hom_n_cells_pos", float("nan")),
    )
    rec["dloop_het_n_mean_per_pos_cell"] = _safe_div(
        rec.get("dloop_het_n_total", float("nan")),
        rec.get("dloop_het_n_cells_pos", float("nan")),
    )

    # ------------------------------------------------------------------
    # Conditional probabilities: recombination given D-loop positive
    # ------------------------------------------------------------------
    rec_rate = rec.get("recomb_cells_rate", float("nan"))
    dloop_pos_rate = rec.get("dloop_n_cells_pos_rate", float("nan"))
    rec["recomb_rate_given_dloop_pos"] = _clip01(_safe_div(rec_rate, dloop_pos_rate))

    # Best-effort: hom/het conditional recombination
    hom_rec_rate = rec.get("recomb_hom_cells_rate", float("nan"))
    hom_dloop_pos_rate = rec.get("dloop_hom_n_cells_pos_rate", float("nan"))
    rec["recomb_hom_rate_given_hom_dloop_pos"] = _clip01(_safe_div(hom_rec_rate, hom_dloop_pos_rate))

    het_rec_rate = rec.get("recomb_het_cells_rate", float("nan"))
    het_dloop_pos_rate = rec.get("dloop_het_n_cells_pos_rate", float("nan"))
    rec["recomb_het_rate_given_het_dloop_pos"] = _clip01(_safe_div(het_rec_rate, het_dloop_pos_rate))

    # ------------------------------------------------------------------
    # Delta-time metrics (phase-specific timing)
    # ------------------------------------------------------------------
    t_asso = rec.get("t_1st_association_median", float("nan"))
    t_dloop = rec.get("t_1st_dloop_median", float("nan"))
    t_rec = rec.get("t_recomb_median", float("nan"))

    rec["dt_dloop_minus_association_median"] = (
        t_dloop - t_asso
        if (np.isfinite(t_dloop) and np.isfinite(t_asso))
        else float("nan")
    )
    rec["dt_recomb_minus_dloop_median"] = (
        t_rec - t_dloop
        if (np.isfinite(t_rec) and np.isfinite(t_dloop))
        else float("nan")
    )
    rec["dt_recomb_minus_association_median"] = (
        t_rec - t_asso
        if (np.isfinite(t_rec) and np.isfinite(t_asso))
        else float("nan")
    )

    # ------------------------------------------------------------------
    # Corrected size metrics: remove deterministic contributions
    # ------------------------------------------------------------------
    fp = rec.get("rad54_footprint", float("nan"))
    if np.isfinite(fp):
        for base_prefix in ["dloop_size", "dloop_hom_size", "dloop_het_size"]:
            med_key = f"{base_prefix}_median"
            q90_key = f"{base_prefix}_q90"
            if med_key in rec and np.isfinite(rec.get(med_key, float("nan"))):
                rec[f"{base_prefix}_median_corr_fp"] = rec[med_key] - fp
            if q90_key in rec and np.isfinite(rec.get(q90_key, float("nan"))):
                rec[f"{base_prefix}_q90_corr_fp"] = rec[q90_key] - fp

        # Per-donor size corrections, if present
        for d in donors:
            med_key = f"{d}_dloop_size_median"
            q90_key = f"{d}_dloop_size_q90"
            if med_key in rec and np.isfinite(rec.get(med_key, float("nan"))):
                rec[f"{d}_dloop_size_median_corr_fp"] = rec[med_key] - fp
            if q90_key in rec and np.isfinite(rec.get(q90_key, float("nan"))):
                rec[f"{d}_dloop_size_q90_corr_fp"] = rec[q90_key] - fp

    # Optional: excess size above a simple theoretical minimum (best-effort)
    # You can refine this formula later if your mechanistic definition changes.
    mm = rec.get("mismatch_gap", float("nan"))
    if np.isfinite(mm) and np.isfinite(fp):
        base_min = 8.0 + mm + fp
        if "dloop_size_median" in rec and np.isfinite(rec.get("dloop_size_median", float("nan"))):
            rec["dloop_size_median_excess_over_min"] = rec["dloop_size_median"] - base_min


def _to_float_array(x: pd.Series | np.ndarray) -> np.ndarray:
    """Convert a row/series to a float array, with non-numeric coerced to NaN."""
    if isinstance(x, pd.Series):
        arr = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    else:
        arr = np.asarray(x, dtype=float)
    # Normalize inf -> NaN (inf often encodes "never happened" for times)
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


def _pct(n: float, d: float) -> float:
    """Safe percent in [0..100] (returns NaN if denominator <=0)."""
    r = _rate(n, d)

    return float("nan") if np.isnan(r) else 100.0 * r


def _logit(p: float, *, eps: float) -> float:
    """
    Numerically stable logit with clipping.
    eps should scale with sample size, e.g. 1/(2*n_cells).
    """
    if p is None or not np.isfinite(p):
        return float("nan")
    p = float(np.clip(p, eps, 1.0 - eps))
    return float(np.log(p / (1.0 - p)))


# ---------------------------------------------------------------------
# Schema helpers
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
    """Row names used in per-cell stats for a given donor prefix."""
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
    if row not in df.index:
        return np.array([], dtype=float)
    return _to_float_array(df.loc[row, :])


def _mask_by_count(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """
    Mask 'values' where counts == 0, keeping NaN elsewhere.
    Returns a copy.
    """
    if values.size == 0 or counts.size == 0:
        return values
    out = np.array(values, dtype=float, copy=True)
    out = np.where(counts > 0, out, np.nan)
    return out


# ---------------------------------------------------------------------
# Per-UID summarization
# ---------------------------------------------------------------------


def _summarize_counts(counts: np.ndarray, *, n_cells: int, prefix: str) -> Dict[str, float]:
    """
    Summaries for per-cell count arrays:
    - total counts
    - mean/median per cell
    - fraction of cells with count>0 (raw + logit)
    """
    if counts.size == 0 or n_cells <= 0:
        return {}

    counts      = np.asarray(counts, dtype=float)
    mean        = _safe_mean(counts)
    med         = _safe_median(counts)

    n_pos       = int(np.count_nonzero(counts > 0))
    frac_pos    = _rate(n_pos, n_cells)

    eps         = 1.0 / max(2.0 * n_cells, 2.0)

    total       = _safe_sum(counts)

    return {
        f"{prefix}_total"           : total,
        f"{prefix}_mean_per_cell"   : mean,
        f"{prefix}_median_per_cell" : med,
        f"{prefix}_cells_pos"       : float(n_pos),
        f"{prefix}_cells_pos_rate"  : frac_pos,
        f"{prefix}_cells_pos_logit" : _logit(frac_pos, eps=eps),
    }


def _summarize_times(times: np.ndarray, *, mask: Optional[np.ndarray], prefix: str) -> Dict[str, float]:
    """
    Summaries for event times: mean/median and robust quantiles over the masked subset.
    mask: boolean array selecting valid events (e.g., n_dloops>0); if None, uses finite times.
    """
    if times.size == 0:
        return {}

    times = np.asarray(times, dtype=float)
    finite = np.isfinite(times)
    if mask is None:
        use = finite
    else:
        use = finite & mask

    x = times[use]
    if x.size == 0:
        return {
            f"{prefix}_mean"    : float("nan"),
            f"{prefix}_median"  : float("nan"),
            f"{prefix}_q10"     : float("nan"),
            f"{prefix}_q90"     : float("nan"),
        }

    return {
        f"{prefix}_mean"        : _safe_mean(x),
        f"{prefix}_median"      : _safe_median(x),
        f"{prefix}_q10"         : _safe_quantile(x, 0.10),
        f"{prefix}_q90"         : _safe_quantile(x, 0.90),
    }


def _summarize_continuous(values: np.ndarray, *, mask: Optional[np.ndarray], prefix: str) -> Dict[str, float]:
    """Mean/median and quantiles for continuous values under a mask."""
    if values.size == 0:
        return {}

    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    use = finite if mask is None else (finite & mask)
    x = values[use]
    if x.size == 0:
        return {
            f"{prefix}_mean"    : float("nan"),
            f"{prefix}_median"  : float("nan"),
            f"{prefix}_q10"     : float("nan"),
            f"{prefix}_q90"     : float("nan"),
        }

    return {
        f"{prefix}_mean"        : _safe_mean(x),
        f"{prefix}_median"      : _safe_median(x),
        f"{prefix}_q10"         : _safe_quantile(x, 0.10),
        f"{prefix}_q90"         : _safe_quantile(x, 0.90),
    }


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
    Robust per-UID summary.

    Notes:
    - We trust the *actual* number of columns if available (some runs may differ).
    - df_cell_stats is expected to have index=metrics and columns=cells.
    - df_dloops_details is expected to have columns including: donor, size, period, time_to_dloop, t_recombination.
    """
    rec: Dict[str, float] = {}

    # ---- parameters (always include them, for supervised sensitivity) ----
    row = df_params.loc[df_params["uid"].astype(int) == int(uid)]
    if row.empty:
        # If parameters are missing, skip the uid (better than emitting partially labeled data)
        return uid, {}

    for p in changing_params:
        rec[p] = float(row[p].iloc[0])

    # ---- infer n_cells ----
    n_cells = int(df_cell_stats.shape[1]) if df_cell_stats is not None and df_cell_stats.shape[1] > 0 else int(n_cells_meta)
    rec["n_cells"] = float(n_cells)

    # ---- global counts (per-cell arrays) ----
    n_dloops    = _row_or_nan(df_cell_stats, "n_dloops")
    n_hom       = _row_or_nan(df_cell_stats, "n_homologous_dloops")
    n_het       = _row_or_nan(df_cell_stats, "n_heterologous_dloops")

    # Many pipelines compute these rows; if missing, we can infer hom/het from donor labels in details,
    # but we prefer explicit per-cell rows when present.
    if n_dloops.size == 0:
        return uid, rec  # nothing to summarize

    # Ensure same shape for masks
    n_dloops = np.asarray(n_dloops, dtype=float)
    mask_dloop = (n_dloops > 0)

    rec.update(_summarize_counts(n_dloops, n_cells=n_cells, prefix="dloop_n"))
    if n_hom.size == n_dloops.size:
        rec.update(_summarize_counts(n_hom, n_cells=n_cells, prefix="dloop_hom_n"))
    if n_het.size == n_dloops.size:
        rec.update(_summarize_counts(n_het, n_cells=n_cells, prefix="dloop_het_n"))

    # ---- times (mask by event) ----
    t_asso  = _row_or_nan(df_cell_stats, "t_1st_association")
    t_dloop = _row_or_nan(df_cell_stats, "t_1st_dloop")
    t_hom   = _row_or_nan(df_cell_stats, "t_1st_homologous_dloop")
    t_het   = _row_or_nan(df_cell_stats, "t_1st_heterologous_dloop")

    rec.update(_summarize_times(t_asso, mask=None, prefix="t_1st_association"))  # can exist even without dloop
    rec.update(_summarize_times(t_dloop, mask=mask_dloop, prefix="t_1st_dloop"))
    if t_hom.size == n_dloops.size and n_hom.size == n_dloops.size:
        rec.update(_summarize_times(t_hom, mask=(n_hom > 0), prefix="t_1st_hom_dloop"))
    if t_het.size == n_dloops.size and n_het.size == n_dloops.size:
        rec.update(_summarize_times(t_het, mask=(n_het > 0), prefix="t_1st_het_dloop"))

    # ---- dloop continuous metrics (masked by n_dloops>0) ----
    avg_size = _row_or_nan(df_cell_stats, "avg_dloop_size")
    stay     = _row_or_nan(df_cell_stats, "avg_dloop_stay")

    rec.update(_summarize_continuous(_mask_by_count(avg_size, n_dloops), mask=None, prefix="dloop_size"))
    rec.update(_summarize_continuous(_mask_by_count(stay, n_dloops), mask=None, prefix="dloop_stay"))

    # ---- contact / move counts (if present) ----
    for k in [
        "n_contacts",
        "n_contacts_cis",
        "n_contacts_trans",
        "n_moves",
        "n_time_cis",
        "n_time_trans"
    ]:
        arr = _row_or_nan(df_cell_stats, k)
        if arr.size > 0:
            rec.update({
                f"{k}_mean"     : float(np.nanmean(arr)),
                f"{k}_median"   : float(np.nanmedian(arr)),
                f"{k}_q10"      : float(np.nanquantile(arr, 0.10)),
                f"{k}_q90"      : float(np.nanquantile(arr, 0.90)),
            })

    # ---- per-donor metrics (per-cell arrays) + details ----
    # We compute:
    # - fraction of cells that ever dlooped on donor
    # - time to first dloop on donor (masked by donor_n_dloops>0)
    # - avg size and bp associated (masked)
    for d in donors:
        dr = _donor_rows(str(d))
        d_n = _row_or_nan(df_cell_stats, dr.n_dloops)
        if d_n.size != n_dloops.size:
            continue

        d_n = np.asarray(d_n, dtype=float)
        d_mask = (d_n > 0)

        rec.update(_summarize_counts(d_n, n_cells=n_cells, prefix=f"{d}_dloop_n"))

        d_t1 = _row_or_nan(df_cell_stats, dr.t_1st_dloop)
        rec.update(_summarize_times(d_t1, mask=d_mask, prefix=f"{d}_t_1st_dloop"))

        d_tasso = _row_or_nan(df_cell_stats, dr.t_1st_association)
        rec.update(_summarize_times(d_tasso, mask=None, prefix=f"{d}_t_1st_association"))

        d_size = _row_or_nan(df_cell_stats, dr.avg_dloop_size)
        rec.update(_summarize_continuous(_mask_by_count(d_size, d_n), mask=None, prefix=f"{d}_dloop_size"))

        d_bp = _row_or_nan(df_cell_stats, dr.n_bp_associated)
        if d_bp.size == n_dloops.size:
            rec.update(_summarize_counts(d_bp, n_cells=n_cells, prefix=f"{d}_bp_associated"))

    # ---- homologous / heterologous from details (robust, in case per-cell hom/het missing) ----
    if df_dloops_details is not None and not df_dloops_details.empty and "donor" in df_dloops_details.columns:
        # Heuristic: heterologous donor is labeled "H" in many runs
        het_mask    = df_dloops_details["donor"].astype(str) == "H"
        hom_df      = df_dloops_details.loc[~het_mask]
        het_df      = df_dloops_details.loc[het_mask]

        for sub, lab in [(hom_df, "hom"), (het_df, "het")]:
            if sub.empty:
                continue
            if "size" in sub.columns:
                rec.update(_summarize_continuous(_to_float_array(sub["size"]), mask=None, prefix=f"dloop_{lab}_size"))
            if "period" in sub.columns:
                rec.update(_summarize_continuous(_to_float_array(sub["period"]), mask=None, prefix=f"dloop_{lab}_stay"))
            if "time_to_dloop" in sub.columns:
                rec.update(
                    _summarize_continuous(_to_float_array(sub["time_to_dloop"]), mask=None, prefix=f"dloop_{lab}_time_to_dloop")
                )

    # ---- recombination (per-cell) ----
    t_rec = _row_or_nan(df_cell_stats, "t_recombination")
    rec_donor_row = df_cell_stats.loc["recomb_donor", :] if "recomb_donor" in df_cell_stats.index else None

    if t_rec.size == n_dloops.size:
        recomb_mask = np.isfinite(t_rec) & (t_rec > 0)
        n_rec = int(np.count_nonzero(recomb_mask))
        rec["recomb_cells_rate"]    = _rate(n_rec, n_cells)

        eps = 1.0 / max(2.0 * n_cells, 2.0)
        rec["recomb_cells_logit"] = _logit(rec["recomb_cells_rate"], eps=eps)

        rec.update(_summarize_times(t_rec, mask=recomb_mask, prefix="t_recomb"))

        # Per-donor recombination rate (if donor identity available)
        if rec_donor_row is not None:
            donors_arr = rec_donor_row.astype(str).to_numpy()
            for d in donors:
                n_d = int(np.count_nonzero(donors_arr == str(d)))
                rec[f"{d}_recomb_cells_rate"]   = _rate(n_d, n_cells)
                rec[f"{d}_recomb_cells_pct"]    = _pct(n_d, n_cells)
                rec[f"{d}_recomb_cells_logit"]  = _logit(rec[f"{d}_recomb_cells_rate"], eps=eps)

            n_het = int(np.count_nonzero(donors_arr == "H"))
            n_hom = max(n_rec - n_het, 0)
            rec["recomb_het_cells_rate"]    = _rate(n_het, n_cells)
            rec["recomb_hom_cells_rate"]    = _rate(n_hom, n_cells)
            rec["recomb_het_cells_logit"]   = _logit(rec["recomb_het_cells_rate"], eps=eps)
            rec["recomb_hom_cells_logit"]   = _logit(rec["recomb_hom_cells_rate"], eps=eps)

    # ---- nice-to-have: derived ratios with safe denominators ----
    # Example: fraction of homologous dloops among all dloops.
    total_dloops    = rec.get("dloop_n_total", float("nan"))
    hom_total       = rec.get("dloop_hom_n_total", float("nan"))
    het_total       = rec.get("dloop_het_n_total", float("nan"))

    if np.isfinite(total_dloops) and total_dloops > 0:
        p_hom = float(hom_total) / float(total_dloops) if np.isfinite(hom_total) else float("nan")
        p_het = float(het_total) / float(total_dloops) if np.isfinite(het_total) else float("nan")

        # Logit with eps based on "total dloops" proxy. Use at least 2 for stability.
        eps_d = 1.0 / max(2.0 * max(total_dloops, 1.0), 2.0)

        rec["dloop_frac_hom"]       = p_hom
        rec["dloop_frac_het"]       = p_het
        rec["dloop_frac_hom_logit"] = _logit(p_hom, eps=eps_d)
        rec["dloop_frac_het_logit"] = _logit(p_het, eps=eps_d)

    # round float values for consistency
    for k in rec.keys():
        v = rec[k]
        if isinstance(v, float) and np.isfinite(v):
            rec[k] = float(np.round(v, 6))

    # ---- derived metrics ----
    _add_derived_metrics(rec, donors=donors)

    return uid, rec


# ---------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------


def detect_metric_columns(df_summary: pd.DataFrame, df_params: pd.DataFrame) -> List[str]:
    """
    Detect metric columns by excluding parameter columns and obvious identifiers.
    """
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
    """
    For one metric, create a grid of heatmaps (one per param pair).
    Missing combinations are left blank (NaN).
    """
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
    """
    Compute the per-UID summary table (one row per UID).
    """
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
                uid, rec = fut.result()
                if rec:
                    records[int(uid)] = rec
            except Exception as e:
                print(f"[STATS] WARNING: uid failed: {e}", flush=True)

    if not records:
        return pd.DataFrame()

    # rank simulations (default criterion kept from original intent)
    df_summary = utils.rank_simulations(
        records=records,
        criteria=[("dloop_n_mean_per_cell", "descending")],
    )

    # Ensure uid is the index name for clarity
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
    - stats_summary.tsv : per-UID summary metrics, robustly computed
    - plots/stats_heatmaps/heatmaps_<metric>.<fmt> (optional)
    - subsampled_<k>_individual_stats.tsv (optional)
    """
    batch_dir_path = Path(batch_dir).expanduser().resolve()
    if not batch_dir_path.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir_path}")

    print(f"[STATS] Batch dir: {batch_dir_path}", flush=True)

    # Only load stats + dloops (like original)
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

    # Read parameter grid
    df_params = pd.read_csv(Path(meta["params_path"]), sep="\t")
    donors: List[str] = list(meta["donors"])
    n_cells_meta = int(meta["n_cells"])

    # detect changing params
    ignore = {"uid", "n_cells", "capture_every"}
    changing_params = [
        c for c in df_params.columns
        if c not in ignore and df_params[c].nunique(dropna=True) > 1
    ]

    print(f"[STATS] donors: {donors}", flush=True)
    print(f"[STATS] changing_params: {changing_params}", flush=True)

    # output layout
    analysis_dir = Path(output_dir) if output_dir is not None else (batch_dir_path / "analysis" / "statistics")
    plots_dir = analysis_dir / "plots" / "stats_heatmaps"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # ---- summary table ----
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

    # --- Making a lighter summary with key metrics only ---
    df_summary_lite = df_summary[changing_params + [c for c in KEY_METRICS if c in df_summary.columns]]
    out_summary_lite = analysis_dir / "stats_summary_lite.tsv"
    df_summary_lite.to_csv(out_summary_lite, sep="\t", index=True)
    print(f"[STATS] Wrote: {out_summary_lite}", flush=True)

    # ---- heatmaps ----
    if do_heatmaps and pairs_to_plot:
        metrics = detect_metric_columns(df_summary=df_summary_lite, df_params=df_params)
        print(f"[STATS] Heatmaps: {len(metrics)} metrics x {len(pairs_to_plot)} pairs", flush=True)

        for m in metrics:
            try:
                make_heatmaps_for_metric(
                    df=df_summary_lite,
                    metric=m,
                    param_pairs=list(pairs_to_plot),
                    out_dir=str(plots_dir),
                    dpi=int(heatmap_dpi),
                    plot_format=str(figure_format),
                    agg=str(heatmap_agg),
                )
            except Exception as e:
                print(f"[STATS] WARNING: heatmap failed for {m}: {e}", flush=True)

    print("[STATS] Done.", flush=True)


if __name__ == "__main__":
    BATCH_DIR = "/home/nicolas/Documents/projects-data/genomatch/HPC/2025-12-18-18-18-27"
    OUTPUT_DIR = None

    DO_HEATMAPS = False
    PAIRS_TO_PLOT = [
        ("kon", "koff1"),
        ("kext", "koff1"),
        ("koff2", "kre")
    ]

    main(
        batch_dir=BATCH_DIR,
        output_dir=OUTPUT_DIR,
        n_threads=12,
        figure_format="png",
        do_heatmaps=DO_HEATMAPS,
        pairs_to_plot=PAIRS_TO_PLOT,
        heatmap_dpi=200,
        heatmap_agg="mean"
    )