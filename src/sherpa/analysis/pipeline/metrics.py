from __future__ import annotations

import re
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Key metrics (phase-structured, then flattened)
# ---------------------------------------------------------------------

# HEADLINE curated target set: ~10 metrics across 7 biological axes, ONE representative
# per correlation cluster, chosen for biological centrality + high CV R². These are the
# ONLY metrics the sensitivity stage scores; reduce_metrics still emits the full wide
# table (~130 columns, growing with the donor list) as a browsable archive.
# De-redundification rules already baked in (see also process_single_uid):
#   (a) additive COUNT/RATE: keep ONE intensity axis (global) + the composition split
#       (fraction_ontarget), not on-target AND off-target AND global.
#   (b) dispersion of right-skewed positive distributions uses idr_log (fold-spread
#       log10(q90/q10), decoupled from the median), not the raw idr.
#   (c) per_cell = prevalence x per_pos_cell -> never a target (product of the other two).
# the ontarget/offtarget split is kept ONLY where that contrast IS the question (recomb outcome, size,
# D-loop 1st passage); elsewhere a single global representative stands for its cluster.
KEY_METRICS_FAMILIES = {
    # overall D-loop formation activity (prevalence)
    "D-LOOP ACTIVITY": [
        "global__dloop__cellpos_rate__raw__logit",
    ],
    # share of D-loop+ cells with at least one on-target D-loop -- THE headline targeting readout
    "ON-TARGET FRACTION": [
        "global__dloop__cellpos_frac_ontarget__cond_dloop__rate",
    ],
    # D-loop extension outcome, target donor vs off-target sites (the on/off-target contrast)
    "EXTENSION OUTCOME": [
        "ontarget__recomb__cellpos_rate__cond_dloop__rate",
        "offtarget__recomb__cellpos_rate__cond_dloop__rate",
    ],
    # D-loop size, on-target vs off-target (off-target strongly param-determined, on-target much less -- a result)
    "D-LOOP SIZE": [
        "ontarget__dloop__size__event__median",
        "offtarget__dloop__size__event__median",
    ],
    # size dispersion (idr_log = fold-spread, decoupled from the median)
    "SIZE DISPERSION": [
        "offtarget__dloop__size__event__idr_log",
    ],
    # D-loop persistence / occupancy (represents the timing/persistence cluster)
    "D-LOOP PERSISTENCE": [
        "global__dloop__stay__event__median",
    ],
    # first-passage time to the first kon association on the target donor (larger =
    # slower); on-target only -- off-target has no single donor locus, see process_single_uid
    "SC 1ST PASSAGE": [
        "ontarget__dloop__time_association__cell__median",
    ],
    # first-passage time to an actual D-loop on that donor, from simulation start -- unlike
    # the per-event delta this replaces, it does NOT hide the koff1/koff2 turnover spent on
    # fragments that touched the donor and failed before the one that succeeded, on-target vs off-target
    "D-LOOP 1ST PASSAGE": [
        "ontarget__dloop__time_1st_passage__cell__median",
        "offtarget__dloop__time_1st_passage__cell__median",
    ],
}


# ---------------------------------------------------------------------
# Naming helpers
# ---------------------------------------------------------------------

# metric key -> its family label (the human name already lives in KEY_METRICS_FAMILIES)
_METRIC_FAMILY = {m: fam for fam, members in KEY_METRICS_FAMILIES.items() for m in members}


def pretty_label(metric: str) -> str:
    """Human-readable label for a metric key, for figure axes. Returns the family name
    from KEY_METRICS_FAMILIES plus an on-target/off-target tag when the on/off-target contrast is the point.
    The label DELIBERATELY drops the observable, statistic and units -- it reads
    'D-loop activity', not 'logit of the D-loop-positive-cell rate' -- so keep the scale
    (logit / rate / min / bp) in the figure caption. Curated labels stay collision-free
    only while each family is a singleton or an on-target/off-target split (the current table); two
    same-scope members in one family would silently share a label. Metrics outside the
    curated set fall back to a lossy parse of the 5-field convention (drops scope +
    conditioning, and mislabels 6-token donor__<name> keys) -- currently unreached, since
    pretty_label is only ever called on the curated set (stages.py -> figures.py)."""
    scope = str(metric).split("__", 1)[0]
    tag = {"ontarget": " (on-target)", "offtarget": " (off-target)"}.get(scope, "")
    fam = _METRIC_FAMILY.get(metric)
    if fam is not None:
        # plain .capitalize() would fold the SC acronym to 'Sc'
        return re.sub(r"\bsc\b", "SC", fam.capitalize(), flags=re.IGNORECASE) + tag
    parts = str(metric).split("__")            # <scope>__<observable>__<quantity>__<cond>__<stat>
    if len(parts) >= 5:
        return f"{parts[1]} {parts[2].replace('_', ' ')} ({parts[4]}){tag}"
    return str(metric)


# Unit of each curated metric, for the axes that a value is READ off (pretty_label deliberately
# drops it for tick labels). "steps" = a count of simulation timesteps, converted to minutes by
# axis_scale when the batch's dt is known. A metric absent here simply gets no unit.
METRIC_UNITS = {
    "global__dloop__cellpos_rate__raw__logit":            "logit",
    "global__dloop__cellpos_frac_ontarget__cond_dloop__rate":  "fraction of D-loop$^+$ cells",
    "ontarget__recomb__cellpos_rate__cond_dloop__rate":        "fraction of D-loop$^+$ cells",
    "offtarget__recomb__cellpos_rate__cond_dloop__rate":        "fraction of D-loop$^+$ cells",
    "ontarget__dloop__size__event__median":                    "nt",
    "offtarget__dloop__size__event__median":                    "nt",
    "offtarget__dloop__size__event__idr_log":                   "$\\log_{10}$ fold q90/q10",
    "global__dloop__stay__event__median":                 "steps",
    "ontarget__dloop__time_association__cell__median":         "steps",
    "ontarget__dloop__time_1st_passage__cell__median":         "steps",
    "offtarget__dloop__time_1st_passage__cell__median":         "steps",
}


def axis_scale(metric: str, *, dt_min: float | None = None) -> float:
    """Multiplier to apply before a metric is drawn on an axis: timestep counts become minutes
    when the batch's dt is known, everything else is left untouched."""
    return float(dt_min) if (METRIC_UNITS.get(str(metric)) == "steps" and dt_min) else 1.0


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
    """All scalar metrics for ONE simulation, returned as (uid, {metric_name: value}).

    Reads the per-cell summary (df_cell_stats) and the per-event D-loop table
    (df_dloops_details) and emits the full wide metric set under the
    <scope>__<observable>__<quantity>__<conditioning>__<statistic> naming convention.
    A missing/short input degrades to fewer metrics (left absent -> NaN downstream),
    never a crash. Pure: no I/O, no plotting.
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

    # Invasion length threshold under its successive names: l_commit (now),
    # l_min (X1000), dloop_min_size (X0100 and the thesis grids).
    l_min_col = next((c for c in ("l_commit", "l_min", "dloop_min_size") if c in p_row.columns),
                     "l_commit")
    l_min = float(p_row[l_min_col].iloc[0]) if l_min_col in p_row.columns else float("nan")
    mm_gap = float(p_row["mm_gap_rad51"].iloc[0]) if "mm_gap_rad51" in p_row.columns else float("nan")
    ksize = float(df_params["ksize"].iloc[0]) if "ksize" in df_params.columns else float("nan")
    # Smallest viable D-loop size: a fragment must reach l_commit before kdloop
    # can fire, so D-loops are anchored at >= that bound.
    base_min = max(ksize + mm_gap, l_min)

    # =====================================================================
    # CELL-LEVEL (df_cell_stats): intensity + cellpos rates (+ conditionals)
    # =====================================================================
    n_dloop_arr = row_or_empty(df_cell_stats, "n_dloops")
    if n_dloop_arr.size == 0:
        return uid, rec

    n_ontarget_arr           = row_or_empty(df_cell_stats, "n_ontarget_dloops")
    n_offtarget_arr           = row_or_empty(df_cell_stats, "n_offtarget_dloops")
    t_1st_dloop_arr     = row_or_empty(df_cell_stats, "t_1st_dloop")
    t_1st_offtarget_dloop_arr = row_or_empty(df_cell_stats, "t_1st_offtarget_dloop")
    t_1st_ontarget_dloop_arr = row_or_empty(df_cell_stats, "t_1st_ontarget_dloop")
    t_rec_arr           = row_or_empty(df_cell_stats, "t_recombination")

    same_len_ontarget = (n_ontarget_arr.size == n_dloop_arr.size) and (n_ontarget_arr.size > 0)
    same_len_offtarget = (n_offtarget_arr.size == n_dloop_arr.size) and (n_offtarget_arr.size > 0)
    same_len_rec = (t_rec_arr.size == n_dloop_arr.size) and (t_rec_arr.size > 0)

    mask_dloop_pos  = np.isfinite(n_dloop_arr) & (n_dloop_arr > 0)
    mask_ontarget_pos    = (np.isfinite(n_ontarget_arr) & (n_ontarget_arr > 0)) if same_len_ontarget else np.zeros_like(n_dloop_arr, dtype=bool)
    mask_offtarget_pos    = (np.isfinite(n_offtarget_arr) & (n_offtarget_arr > 0)) if same_len_offtarget else np.zeros_like(n_dloop_arr, dtype=bool)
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

    # ---------------- On-target / Off-target (cellpos + intensity) ----------------
    n_ontarget_pos_cells = 0
    n_offtarget_pos_cells = 0

    if same_len_ontarget:
        n_ontarget_count = safe_sum(n_ontarget_arr)
        n_ontarget_pos_cells = int(np.count_nonzero(mask_ontarget_pos))

        rec["ontarget__dloop__count__raw__total"] = float(n_ontarget_count)
        rec["ontarget__dloop__count__per_cell__mean"] = safe_mean(n_ontarget_arr)

        rec["ontarget__dloop__n_pos_cells__raw__count"] = float(n_ontarget_pos_cells)
        rec["ontarget__dloop__cellpos_rate__raw__rate"] = safe_rate(n_ontarget_pos_cells, n_cells)
        rec["ontarget__dloop__cellpos_rate__raw__logit"] = safe_logit(rec["ontarget__dloop__cellpos_rate__raw__rate"], eps=eps_logit)

        rec["ontarget__dloop__count__per_pos_cell__mean"] = safe_div(n_ontarget_count, n_ontarget_pos_cells)

    if same_len_offtarget:
        n_offtarget_count = safe_sum(n_offtarget_arr)
        n_offtarget_pos_cells = int(np.count_nonzero(mask_offtarget_pos))

        rec["offtarget__dloop__count__raw__total"]            = float(n_offtarget_count)
        rec["offtarget__dloop__count__per_cell__mean"]        = safe_mean(n_offtarget_arr)

        rec["offtarget__dloop__n_pos_cells__raw__count"]      = float(n_offtarget_pos_cells)
        rec["offtarget__dloop__cellpos_rate__raw__rate"]      = safe_rate(n_offtarget_pos_cells, n_cells)
        rec["offtarget__dloop__cellpos_rate__raw__logit"]     = safe_logit(rec["offtarget__dloop__cellpos_rate__raw__rate"], eps=eps_logit)

        rec["offtarget__dloop__count__per_pos_cell__mean"]    = safe_div(n_offtarget_count, n_offtarget_pos_cells)

    # ---------------- SC 1st passage (on-target only): first kon/fragment association on the
    # target donor(s) -- unconditional on ever reaching a stable D-loop, unlike
    # time_microhomology below (which only exists for the fragment that already won).
    # No off-target analogue: off-target sites have no single locus, so the genome-wide
    # equivalent (t_1st_association) is dominated by abundance, not by kon/koff/jump.
    assoc_arrs = [a for a in (row_or_empty(df_cell_stats, f"{d}_t_1st_association") for d in donors)
                  if a.size == n_dloop_arr.size]
    if assoc_arrs:
        t_1st_assoc_ontarget = np.fmin.reduce(np.stack(assoc_arrs))
        rec["ontarget__dloop__time_association__cell__median"] = safe_median(t_1st_assoc_ontarget)
        rec["ontarget__dloop__time_association__cell__idr"]    = safe_idr(t_1st_assoc_ontarget)

    # ---------------- D-loop 1st passage (on-target + off-target): first D-loop on that donor, from sim
    # start -- t_1st_ontarget/offtarget_dloop_arr already read above for the recomb delta below; exposed
    # directly here too so the elapsed time INCLUDES every failed fragment's turnover on the
    # way, which the per-event delta_creation-microhomology (paired to the winner only) hides.
    if t_1st_ontarget_dloop_arr.size == n_dloop_arr.size:
        rec["ontarget__dloop__time_1st_passage__cell__median"] = safe_median(t_1st_ontarget_dloop_arr)
        rec["ontarget__dloop__time_1st_passage__cell__idr"]    = safe_idr(t_1st_ontarget_dloop_arr)
    if t_1st_offtarget_dloop_arr.size == n_dloop_arr.size:
        rec["offtarget__dloop__time_1st_passage__cell__median"] = safe_median(t_1st_offtarget_dloop_arr)
        rec["offtarget__dloop__time_1st_passage__cell__idr"]    = safe_idr(t_1st_offtarget_dloop_arr)

    # ---------------- Cell-level on-target/off-target fractions among D-loop-positive cells ----------------
    if "ontarget__dloop__n_pos_cells__raw__count" in rec:
        rec["global__dloop__cellpos_frac_ontarget__cond_dloop__rate"] = \
            cond_rate(float(n_ontarget_pos_cells), float(n_dloop_pos_cells))
    if "offtarget__dloop__n_pos_cells__raw__count" in rec:
        rec["global__dloop__cellpos_frac_offtarget__cond_dloop__rate"] = \
            cond_rate(float(n_offtarget_pos_cells), float(n_dloop_pos_cells))

    # ---------------- Recombination (cell-level): global + conditional on D-loop ----------------
    n_rec_pos_cells = int(np.count_nonzero(mask_rec_pos))
    rec["global__recomb__cellpos_rate__raw__rate"]              = safe_rate(n_rec_pos_cells, n_cells)
    rec["global__recomb__cellpos_rate__raw__logit"]             = safe_logit(rec["global__recomb__cellpos_rate__raw__rate"], eps=eps_logit)
    rec["global__recomb__cellpos_rate__cond_dloop__rate"]       = cond_rate(float(n_rec_pos_cells), float(n_dloop_pos_cells))
    # Extensions go on after the first one until the search stops (k_stop).
    n_ext_arr = row_or_empty(df_cell_stats, "n_recomb")
    if n_ext_arr.size > 0:
        rec["global__recomb__count__per_cell__mean"]            = safe_mean(n_ext_arr)
        rec["global__recomb__count__per_pos_cell__mean"]        = safe_mean(n_ext_arr[n_ext_arr > 0])

    # delta needs t_recombination and t_1st_dloop aligned to the cell axis; if a row is
    # missing/short, leave these absent (-> NaN) rather than crash (and drop) the whole sim.
    if same_len_rec and t_1st_dloop_arr.size == n_dloop_arr.size:
        delta_t_rec_1dlp = t_rec_arr[mask_rec_pos] - t_1st_dloop_arr[mask_rec_pos]
        rec["global__time__delta_recomb-1st_dloop__cell__median"]  = safe_median(delta_t_rec_1dlp)
        rec["global__time__delta_recomb-1st_dloop__cell__idr"]     = safe_idr(delta_t_rec_1dlp)

    # ---------------- Recombination (cell-level): on-target/off-target and per-donor splits ----------------
    recomb_donor_row = (
        df_cell_stats.loc["recomb_donor", :]
        if (df_cell_stats is not None and "recomb_donor" in df_cell_stats.index)
        else None
    )
    if recomb_donor_row is not None and same_len_rec:
        rec_donor_arr = recomb_donor_row.astype(str).to_numpy()

        # Convention: donor == "H" means off-target D-loop extension
        mask_rec_offtarget = mask_rec_pos & (rec_donor_arr == "H")
        mask_rec_ontarget = mask_rec_pos & (rec_donor_arr != "H")

        n_rec_offtarget_cells = int(np.count_nonzero(mask_rec_offtarget))
        n_rec_ontarget_cells = int(np.count_nonzero(mask_rec_ontarget))

        rec["offtarget__recomb__cellpos_rate__raw__rate"]             = safe_rate(n_rec_offtarget_cells, n_cells)
        rec["offtarget__recomb__cellpos_rate__raw__logit"]            = safe_logit(rec["offtarget__recomb__cellpos_rate__raw__rate"], eps=eps_logit)
        rec["offtarget__recomb__cellpos_rate__cond_dloop__rate"]      = cond_rate(n_rec_offtarget_cells, n_dloop_pos_cells)

        if t_1st_offtarget_dloop_arr.size == n_dloop_arr.size:
            delta_t_offtarget_rec_1dlp = t_rec_arr[mask_rec_offtarget] - t_1st_offtarget_dloop_arr[mask_rec_offtarget]
            rec["offtarget__time__delta_recomb-1st_dloop__cell__median"] = safe_median(delta_t_offtarget_rec_1dlp)
            rec["offtarget__time__delta_recomb-1st_dloop__cell__idr"]    = safe_idr(delta_t_offtarget_rec_1dlp)

        rec["ontarget__recomb__cellpos_rate__raw__rate"]             = safe_rate(n_rec_ontarget_cells, n_cells)
        rec["ontarget__recomb__cellpos_rate__raw__logit"]            = safe_logit(rec["ontarget__recomb__cellpos_rate__raw__rate"], eps=eps_logit)
        rec["ontarget__recomb__cellpos_rate__cond_dloop__rate"]      = cond_rate(n_rec_ontarget_cells, n_dloop_pos_cells)

        if t_1st_ontarget_dloop_arr.size == n_dloop_arr.size:
            delta_t_ontarget_rec_1dlp = t_rec_arr[mask_rec_ontarget] - t_1st_ontarget_dloop_arr[mask_rec_ontarget]
            rec["ontarget__time__delta_recomb-1st_dloop__cell__median"] = safe_median(delta_t_ontarget_rec_1dlp)
            rec["ontarget__time__delta_recomb-1st_dloop__cell__idr"]    = safe_idr(delta_t_ontarget_rec_1dlp)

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
            rec["global__dloop__size_over_floor__event__median"] = size_median - base_min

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

        # ---------------- Event composition + splits (on-target/off-target + per-donor) ----------------
        if "donor" in dlp.columns:
            donor_evt   = dlp["donor"].astype(str)
            n_events    = int(donor_evt.shape[0])

            n_offtarget_evt = int((donor_evt == "H").sum())
            n_ontarget_evt = n_events - n_offtarget_evt

            p_ontarget_evt = clip01(safe_div(n_ontarget_evt, n_events))
            p_offtarget_evt = clip01(safe_div(n_offtarget_evt, n_events))

            rec["global__dloop__event_frac_ontarget__raw__rate"]  = p_ontarget_evt
            rec["global__dloop__event_frac_offtarget__raw__rate"]  = p_offtarget_evt
            rec["global__dloop__event_frac_ontarget__raw__logit"] = safe_logit(p_ontarget_evt, eps=eps_logit)
            rec["global__dloop__event_frac_offtarget__raw__logit"] = safe_logit(p_offtarget_evt, eps=eps_logit)

            ontarget_mask_evt = (donor_evt != "H").to_numpy()
            offtarget_mask_evt = (donor_evt == "H").to_numpy()

            # -------- Size split (on-target/off-target) + exact bp load (on-target/off-target) --------
            if size_evt is not None:
                size_ontarget_evt = size_evt[ontarget_mask_evt]
                size_offtarget_evt = size_evt[offtarget_mask_evt]

                ontarget_size_median = safe_median(size_ontarget_evt)
                rec["ontarget__dloop__size__event__median"]              = ontarget_size_median
                rec["ontarget__dloop__size__event__idr"]                 = safe_idr(size_ontarget_evt)
                rec["ontarget__dloop__size__event__idr_log"]             = safe_idr_log(size_ontarget_evt)
                rec["ontarget__dloop__size_over_floor__event__median"]   = ontarget_size_median - base_min

                size_ontarget_f = size_ontarget_evt[np.isfinite(size_ontarget_evt)]
                bp_ontarget = float(np.nansum(size_ontarget_f)) if size_ontarget_f.size > 0 else float("nan")
                rec["ontarget__dloop__n_bp__per_cell__mean"]             = safe_div(bp_ontarget, n_cells)
                rec["ontarget__dloop__n_bp__per_pos_cell__mean"]         = safe_div(bp_ontarget, n_ontarget_pos_cells)

                offtarget_size_median = safe_median(size_offtarget_evt)
                rec["offtarget__dloop__size__event__median"]              = offtarget_size_median
                rec["offtarget__dloop__size__event__idr"]                 = safe_idr(size_offtarget_evt)
                rec["offtarget__dloop__size__event__idr_log"]             = safe_idr_log(size_offtarget_evt)
                rec["offtarget__dloop__size_over_floor__event__median"]   = offtarget_size_median - base_min

                size_offtarget_f = size_offtarget_evt[np.isfinite(size_offtarget_evt)]
                bp_offtarget = float(np.nansum(size_offtarget_f)) if size_offtarget_f.size > 0 else float("nan")
                rec["offtarget__dloop__n_bp__per_cell__mean"] = safe_div(bp_offtarget, n_cells)
                rec["offtarget__dloop__n_bp__per_pos_cell__mean"] = safe_div(bp_offtarget, n_offtarget_pos_cells)

            # -------- Timing split (on-target/off-target): creation / microhomology / recomb + key deltas --------
            if t_creation_evt is not None:
                tc_ontarget = t_creation_evt[ontarget_mask_evt]
                tc_offtarget = t_creation_evt[offtarget_mask_evt]
                rec["ontarget__dloop__time_creation__event__median"] = safe_median(tc_ontarget)
                rec["ontarget__dloop__time_creation__event__idr"]    = safe_idr(tc_ontarget)
                rec["ontarget__dloop__time_creation__event__idr_log"] = safe_idr_log(tc_ontarget)

                rec["offtarget__dloop__time_creation__event__median"] = safe_median(tc_offtarget)
                rec["offtarget__dloop__time_creation__event__idr"]    = safe_idr(tc_offtarget)
                rec["offtarget__dloop__time_creation__event__idr_log"] = safe_idr_log(tc_offtarget)

            if t_mh_evt is not None:
                tmh_ontarget = t_mh_evt[ontarget_mask_evt]
                tmh_offtarget = t_mh_evt[offtarget_mask_evt]
                rec["ontarget__dloop__time_microhomology__event__median"]    = safe_median(tmh_ontarget)
                rec["ontarget__dloop__time_microhomology__event__idr"]       = safe_idr(tmh_ontarget)
                rec["ontarget__dloop__time_microhomology__event__idr_log"]   = safe_idr_log(tmh_ontarget)

                rec["offtarget__dloop__time_microhomology__event__median"]    = safe_median(tmh_offtarget)
                rec["offtarget__dloop__time_microhomology__event__idr"]       = safe_idr(tmh_offtarget)
                rec["offtarget__dloop__time_microhomology__event__idr_log"]   = safe_idr_log(tmh_offtarget)

            if t_recomb_evt_full is not None:
                tr_ontarget = t_recomb_evt_full[ontarget_mask_evt]
                tr_offtarget = t_recomb_evt_full[offtarget_mask_evt]
                rec["ontarget__recomb__time__event__median"] = safe_median(tr_ontarget)
                rec["ontarget__recomb__time__event__idr"]    = safe_idr(tr_ontarget)
                rec["ontarget__recomb__time__event__idr_log"] = safe_idr_log(tr_ontarget)

                rec["offtarget__recomb__time__event__median"] = safe_median(tr_offtarget)
                rec["offtarget__recomb__time__event__idr"]    = safe_idr(tr_offtarget)
                rec["offtarget__recomb__time__event__idr_log"] = safe_idr_log(tr_offtarget)

            if (t_mh_evt is not None) and (t_creation_evt is not None):
                dcm_ontarget = (t_creation_evt - t_mh_evt)[ontarget_mask_evt]
                dcm_offtarget = (t_creation_evt - t_mh_evt)[offtarget_mask_evt]
                rec["ontarget__time__delta_creation-microhomology__event__median"]  = safe_median(dcm_ontarget)
                rec["ontarget__time__delta_creation-microhomology__event__idr"]     = safe_idr(dcm_ontarget)

                rec["offtarget__time__delta_creation-microhomology__event__median"]  = safe_median(dcm_offtarget)
                rec["offtarget__time__delta_creation-microhomology__event__idr"]     = safe_idr(dcm_offtarget)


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
                    rec[f"{d_key}__dloop__size_over_floor__event__median"] = d_size_median - base_min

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
# The reduce kernel streamed by the behaviour stage (io.mapreduce)
# ---------------------------------------------------------------------

def reduce_metrics(sim, param_row, ctx):
    """Module-level reduce kernel (picklable -> usable by the process pool): one
    already-loaded sim (stats + dloops) -> its scalar metric record. Returns the
    small dict only, never the raw matrices. ctx carries {changing, donors, n_cells}."""
    df_one = pd.DataFrame([param_row])
    _, rec = process_single_uid(sim.uid, sim.stats, sim.dloops, df_one,
                                ctx["changing"], ctx["donors"], ctx["n_cells"])
    return rec


__all__ = ["reduce_metrics", "KEY_METRICS_FAMILIES", "process_single_uid"]
