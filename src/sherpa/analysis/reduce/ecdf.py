from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

import sherpa.utils as utils
from sherpa.analysis.io import batch as io_batch
from sherpa.analysis.io import loader as io_loader

mpl.rcParams.update(utils.MPL_CARLITO_FONT)


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------


@dataclass
class ParamBin:
    """Human-readable description of a parameter bin."""
    index: int          # 0, 1, 2, ...
    low: float          # lower bound in raw units
    high: float         # upper bound in raw units

    @property
    def label(self) -> str:
        """Simple range label for axis ticks."""
        return f"{format_float(self.low)}–{format_float(self.high)}"


def format_float(x: float) -> str:
    """Pretty formatting for parameter values in labels."""
    if x == 0:
        return "0"
    if x < 1e-3 or x >= 1e2:
        return f"{x:.1e}"
    return f"{x:.4g}"

# ---------------------------------------------------------------------
# ECDF utilities
# ---------------------------------------------------------------------


def build_ecdf_matrix(
    all_ecdf: Dict[int, Dict[str, np.ndarray]],
    key: str,
    n_timepoints: int,
) -> Tuple[np.ndarray, List[int]]:
    """Build a (n_sims, n_timepoints) matrix for a given ECDF key."""
    curves: List[np.ndarray] = []
    used_uids: List[int] = []

    for uid in sorted(all_ecdf.keys()):
        d = all_ecdf.get(uid)
        if not d or key not in d:
            continue

        arr = np.asarray(d[key], dtype=float)
        if arr.ndim != 1 or arr.size != n_timepoints:
            continue

        curves.append(arr)
        used_uids.append(uid)

    if not curves:
        return np.empty((0, n_timepoints), dtype=float), []

    mat = np.vstack(curves)
    return mat, used_uids


def build_tfrac_grid_direct(
    df: pd.DataFrame,
    param_x: str,
    param_y: str,
    t_col: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a 2D grid of median t_col over (param_x, param_y) **without binning**.

    - one cell per unique (param_x, param_y) pair from the design
    - median t_col inside each cell
    - NaN if no simulation in that cell reaches the target fraction
    """
    df = df.copy()
    df[param_x] = pd.to_numeric(df[param_x], errors="coerce")
    df[param_y] = pd.to_numeric(df[param_y], errors="coerce")
    df[t_col] = pd.to_numeric(df[t_col], errors="coerce")

    # we need real parameter values, but keep NaN in t_col (no t50) alive
    df = df.dropna(subset=[param_x, param_y])

    x_vals = np.sort(df[param_x].unique())
    y_vals = np.sort(df[param_y].unique())

    nx = x_vals.size
    ny = y_vals.size
    z_mat = np.full((ny, nx), np.nan, dtype=float)

    for iy, vy in enumerate(y_vals):
        sub_y = df[df[param_y] == vy]
        if sub_y.empty:
            continue
        for ix, vx in enumerate(x_vals):
            sub = sub_y[sub_y[param_x] == vx]
            if sub.empty:
                continue
            vals = pd.to_numeric(sub[t_col], errors="coerce").to_numpy(dtype=float)
            if np.all(np.isnan(vals)):
                # simulations exist but none reach the fraction -> stay NaN
                continue
            z_mat[iy, ix] = np.nanmedian(vals)

    return x_vals, y_vals, z_mat


def compute_population_quantiles(
    ecdf_mat: np.ndarray,
    quantiles: Sequence[float] = (0.1, 0.2, 0.25, 0.5, 0.75, 0.8, 0.9),
) -> Dict[float, np.ndarray]:
    """Compute pointwise ECDF quantiles across simulations."""
    if ecdf_mat.size == 0:
        return {q: np.array([]) for q in quantiles}
    q_arr = np.quantile(ecdf_mat, q=list(quantiles), axis=0)
    return {float(q): q_arr[i] for i, q in enumerate(quantiles)}


def time_to_fraction(ecdf_curve: np.ndarray, fraction: float) -> float:
    """Return earliest time index where the ECDF reaches a given fraction."""
    if ecdf_curve.size == 0:
        return float("nan")
    idx = np.where(ecdf_curve >= fraction)[0]
    if idx.size == 0:
        return float("nan")
    return float(idx[0])


def compute_tfractions_per_uid(
    ecdf_mat: np.ndarray,
    used_uids: List[int],
    fractions: Sequence[float],
) -> pd.DataFrame:
    """Compute t_p (e.g. t10, t50) per simulation UID."""
    rows = []
    for uid, curve in zip(used_uids, ecdf_mat):
        row = {"uid": uid}
        for f in fractions:
            row[f"t{int(f * 100)}"] = time_to_fraction(curve, f)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Filtering on other parameters (scalar or range)
# ---------------------------------------------------------------------


def filter_df_by_fixed_params(
    df: pd.DataFrame,
    fixed_params: Dict[str, Union[float, Tuple[float, float]]],
) -> pd.DataFrame:
    """
    Filter df by exact values or ranges for parameters we want to fix.

    fixed_params:
        - {"kext": 0.64}            -> keep only kext == 0.64
        - {"kext": (0.64, 0.8)}     -> keep 0.64 <= kext <= 0.8
    """
    out = df.copy()
    for name, spec in fixed_params.items():
        if name not in out.columns:
            continue
        col = pd.to_numeric(out[name], errors="coerce")
        if isinstance(spec, tuple):
            lo, hi = spec
            out = out[(col >= lo) & (col <= hi)]
        else:
            out = out[np.isclose(col, float(spec))]
    return out

# ---------------------------------------------------------------------
# Univariate binning and plotting (science-readable)
# ---------------------------------------------------------------------


def make_param_quantile_bins(
    df_params: pd.DataFrame,
    param: str,
    used_uids: List[int],
    n_bins: int,
) -> Tuple[pd.DataFrame, List[ParamBin]]:
    """
    Assign each UID to a log-quantile bin of a parameter,
    and return human-readable bin ranges in raw units.
    """
    if param not in df_params.columns:
        raise KeyError(f"Parameter '{param}' not found in df_params.")

    df = df_params.loc[df_params["uid"].isin(used_uids), ["uid", param]].dropna().copy()
    if df.empty:
        return pd.DataFrame(), []

    vals = df[param].astype(float).to_numpy()
    mask_pos = vals > 0
    df = df.loc[mask_pos].copy()
    if df.empty:
        return pd.DataFrame(), []

    vals = df[param].astype(float).to_numpy()
    log_vals = np.log10(vals)

    q = np.linspace(0.0, 1.0, n_bins + 1)
    edges_log = np.quantile(log_vals, q)

    # If values are very discrete, some quantiles can collapse.
    # We keep unique edges but warn if we compress bins.
    edges_log_unique = np.unique(edges_log)
    if edges_log_unique.size - 1 < n_bins:
        print(
            f"[BINS] Requested {n_bins} bins for {param}, "
            f"but only {edges_log_unique.size - 1} distinct bins available "
            "after filtering (discrete values + t_fraction filter)."
        )
    edges_log = edges_log_unique
    if edges_log.size < 2:
        return pd.DataFrame(), []

    # Bin ranges in raw units
    edges_raw = 10 ** edges_log
    bins: List[ParamBin] = []
    for i in range(edges_raw.size - 1):
        bins.append(ParamBin(index=i, low=float(edges_raw[i]), high=float(edges_raw[i + 1])))

    # Assign each row to a bin index based on log10(param)
    df["log_param"] = np.log10(df[param].astype(float))
    df["bin_index"] = pd.cut(
        df["log_param"],
        bins=edges_log,
        labels=np.arange(edges_log.size - 1),
        include_lowest=True,
    ).astype("float").astype("Int64")

    df = df.dropna(subset=["bin_index"])
    df["bin_index"] = df["bin_index"].astype(int)

    return df, bins


def compute_median_ecdf_by_bin(
    ecdf_mat: np.ndarray,
    used_uids: List[int],
    df_bins: pd.DataFrame,
) -> Dict[int, np.ndarray]:
    """Compute median ECDF per parameter bin index."""
    if df_bins.empty or ecdf_mat.size == 0:
        return {}

    uid_to_row = {uid: i for i, uid in enumerate(used_uids)}
    out: Dict[int, np.ndarray] = {}

    for idx, grp in df_bins.groupby("bin_index", observed=True):
        indices = [uid_to_row[uid] for uid in grp["uid"].astype(str) if uid in uid_to_row]
        if not indices:
            continue
        mat_bin = ecdf_mat[indices, :]
        out[int(idx)] = np.nanmedian(mat_bin, axis=0)

    return out


def _auto_ylim(curves: Sequence[np.ndarray]) -> Tuple[float, float]:
    """Pick reasonable y-limits based on the curves."""
    vals = []
    for c in curves:
        if c is None or getattr(c, "size", 0) == 0:
            continue
        vals.append(c[~np.isnan(c)])
    if not vals:
        return 0.0, 1.0
    all_vals = np.concatenate(vals)
    if all_vals.size == 0:
        return 0.0, 1.0
    ymax = float(all_vals.max())
    ymax = min(1.0, max(0.2, ymax * 1.05))
    return 0.0, ymax



def plot_population_ecdf(
    t_axis: np.ndarray,
    changing_params: Sequence[str],
    n_sims: int,
    quantiles_dict: Dict[float, np.ndarray],
    q_upper: float,
    q_lower: float,
    event_label: str,
    out_path: str,
    dpi: int = 200,
) -> None:
    """
    Population ECDF: median + [q_lower, q_upper] band.

    quantiles_dict keys are quantiles in [0, 1], e.g. {0.25: arr, 0.5: arr, 0.75: arr}.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # ---- Validate quantile inputs ----
    if not (0.0 <= q_lower <= 1.0 and 0.0 <= q_upper <= 1.0):
        raise ValueError(f"q_lower/q_upper must be in [0,1]. Got {q_lower=} {q_upper=}")
    if q_lower > q_upper:
        raise ValueError(f"q_lower must be <= q_upper. Got {q_lower=} {q_upper=}")

    # ---- Fetch arrays ----
    q50 = quantiles_dict.get(0.5)
    if q50 is None or np.size(q50) == 0:
        return

    qlo = quantiles_dict.get(q_lower)
    qhi = quantiles_dict.get(q_upper)

    # ---- Basic shape checks (optional but saves pain) ----
    t_axis = np.asarray(t_axis, dtype=float)
    q50 = np.asarray(q50, dtype=float)

    if t_axis.shape[0] != q50.shape[0]:
        raise ValueError(f"t_axis and q50 must have same length. Got {t_axis.shape=} {q50.shape=}")

    if qlo is not None:
        qlo = np.asarray(qlo, dtype=float)
        if qlo.shape[0] != t_axis.shape[0]:
            raise ValueError(f"q_lower array length mismatch. Got {qlo.shape=} vs {t_axis.shape=}")

    if qhi is not None:
        qhi = np.asarray(qhi, dtype=float)
        if qhi.shape[0] != t_axis.shape[0]:
            raise ValueError(f"q_upper array length mismatch. Got {qhi.shape=} vs {t_axis.shape=}")

    fig, ax = plt.subplots(figsize=(8, 4), dpi=dpi)

    # ---- Band ----
    if qlo is not None and qhi is not None and np.size(qlo) > 0 and np.size(qhi) > 0:
        ax.fill_between(
            t_axis,
            qlo,
            qhi,
            alpha=0.3,
            label=f"{int(q_lower*100)}–{int(q_upper*100)}% across simulations",
        )

    # ---- Median ----
    ax.plot(t_axis, q50, lw=2, label="Median ECDF")

    # ---- Axes ----
    ax.set_xlim(float(t_axis[0]), float(t_axis[-1]))

    # Use your helper; pass the arrays that exist
    ymin, ymax = _auto_ylim([qlo, q50, qhi])
    ax.set_ylim(ymin, ymax)

    ax.set_xlabel("Simulation time step")
    ax.set_ylabel("Cumulative fraction of cells")
    ax.set_title(f"{event_label}\nPopulation ECDF", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.2)

    # ---- Annotation text ----
    params_str = ", ".join(changing_params) if changing_params else "None"
    info_text = f"N ECDF: {n_sims}\nVariable(s): {params_str}"

    ax.text(
        0.02, 0.98,
        info_text,
        transform=ax.transAxes,
        fontsize=9,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.7, edgecolor="none"),
    )

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_ecdf_by_param_bins(
    t_axis: np.ndarray,
    curves_by_bin: Dict[int, np.ndarray],
    bins: List[ParamBin],
    event_label: str,
    param: str,
    out_path: str,
    dpi: int = 200,
) -> None:
    """Median ECDF per parameter bin, with readable labels."""
    if not curves_by_bin:
        return

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=dpi)

    # Sort by bin index
    bin_indices = sorted(curves_by_bin.keys())
    labels = [bins[i].label for i in bin_indices]

    for idx, label in zip(bin_indices, labels):
        ax.plot(t_axis, curves_by_bin[idx], lw=2, label=label)

    ymin, ymax = _auto_ylim([curves_by_bin[i] for i in bin_indices])
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(t_axis[0], t_axis[-1])

    ax.set_xlabel("Simulation time step")
    ax.set_ylabel("Cumulative fraction of cells")
    ax.set_title(f"{event_label}\nMedian ECDF by {param} ranges", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right", title=f"{param} range")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_tfrac_vs_param_bins_grid(
    *,
    df_bins: pd.DataFrame,
    bins: List["ParamBin"],
    t_cols: Sequence[str],
    param: str,
    event_label: str,
    out_path: str,
    dpi: int = 200,
) -> None:
    """
    Grid version of plot_tfrac_vs_param_bins:
      - 1 row x len(t_cols) columns (e.g. t10, t25, t50)
      - median + IQR error bars per bin_index
      - X axis = bin labels (ranges), only shown on bottom row (here it's the only row)
      - Y label only on the left panel
      - sharey across panels
    """
    if df_bins.empty:
        return
    if "bin_index" not in df_bins.columns:
        return

    # keep only existing t_cols
    t_cols = [c for c in t_cols if c in df_bins.columns]
    if not t_cols:
        return

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Determine which bin indices are actually present (and safe for bins list)
    present = sorted(pd.unique(df_bins["bin_index"].dropna()).astype(int).tolist())
    present = [i for i in present if 0 <= i < len(bins)]
    if not present:
        return

    # X positions and labels (same for all panels)
    x = np.arange(len(present))
    x_labels = [bins[i].label for i in present]

    # Shared Y limits computed across all t_cols
    y_all = []
    for t_col in t_cols:
        vals = pd.to_numeric(df_bins[t_col], errors="coerce").to_numpy()
        vals = vals[np.isfinite(vals)]
        if vals.size:
            y_all.append(vals)
    if not y_all:
        return
    y_all = np.concatenate(y_all)
    ymin, ymax = float(np.min(y_all)), float(np.max(y_all))

    n = len(t_cols)
    fig, axes = plt.subplots(
        1, n,
        figsize=(6.2 * n, 4.2),
        dpi=dpi,
        sharey=True,
        squeeze=False,
    )
    axes = axes[0]

    for j, t_col in enumerate(t_cols):
        ax = axes[j]

        # Group by bin_index exactly like your single-panel function
        grp = df_bins.groupby("bin_index", observed=True)[t_col]
        median = grp.median()
        q25 = grp.quantile(0.25)
        q75 = grp.quantile(0.75)

        # Align to 'present' bins, fill missing with NaN
        med = np.array([median.get(i, np.nan) for i in present], dtype=float)
        q1  = np.array([q25.get(i, np.nan) for i in present], dtype=float)
        q3  = np.array([q75.get(i, np.nan) for i in present], dtype=float)

        # yerr expects distances
        err_low  = med - q1
        err_high = q3 - med

        # mask NaNs so matplotlib doesn't freak out
        ok = np.isfinite(med) & np.isfinite(err_low) & np.isfinite(err_high)

        if not np.any(ok):
            ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=10)
            ax.set_xticks([])
            ax.set_title(t_col, fontsize=11)
            continue

        ax.errorbar(
            x[ok],
            med[ok],
            yerr=[err_low[ok], err_high[ok]],
            fmt="o-",
            capsize=3,
        )

        ax.set_title(t_col, fontsize=11)
        ax.grid(alpha=0.2)
        ax.set_ylim(ymin, ymax)

        # X ticks/labels: only bottom row (here it's the only row)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=20, ha="right", fontsize=8)
        ax.set_xlabel(f"{param} range")

        # Y label only on left panel
        if j == 0:
            ax.set_ylabel("t (simulation steps)")
        else:
            ax.tick_params(axis="y", labelleft=False)

    fig.suptitle(f"{event_label}\nBinned t-fractions vs {param} range", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_logparam_vs_tfrac_scatter_grid(
    df: pd.DataFrame,
    *,
    param: str,
    t_cols: Sequence[str],
    event_label: str,
    out_path: str,
    dpi: int = 200,
) -> None:
    """
    One figure: 1 row x len(t_cols) columns.
    X axis: raw param values, displayed in LOG scale.
    Y axis: tXX (simulation steps).
    """

    if df.empty:
        return

    keep_cols = [param] + list(t_cols)
    for c in keep_cols:
        if c not in df.columns:
            return

    df2 = df[keep_cols].copy()
    df2[param] = pd.to_numeric(df2[param], errors="coerce")
    df2 = df2.dropna(subset=[param])
    if df2.empty:
        return

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    # Global limits for consistency across panels
    x_global = df2[param].values.astype(float)
    x_global = x_global[np.isfinite(x_global) & (x_global > 0)]
    if x_global.size == 0:
        return

    xmin, xmax = x_global.min(), x_global.max()

    # Y global limits (only finite)
    y_vals_all = []
    for t_col in t_cols:
        if t_col in df2.columns:
            y_tmp = pd.to_numeric(df2[t_col], errors="coerce").values
            y_tmp = y_tmp[np.isfinite(y_tmp)]
            if y_tmp.size:
                y_vals_all.append(y_tmp)
    if not y_vals_all:
        return

    y_all = np.concatenate(y_vals_all)
    ymin, ymax = y_all.min(), y_all.max()

    n = len(t_cols)
    fig, axes = plt.subplots(
        1, n,
        figsize=(4.5 * n, 4),
        dpi=dpi,
        sharey=True,
        squeeze=False
    )
    axes = axes[0]

    for j, t_col in enumerate(t_cols):
        ax = axes[j]
        sub = df2[[param, t_col]].copy()
        sub[t_col] = pd.to_numeric(sub[t_col], errors="coerce")
        sub = sub.dropna(subset=[t_col])

        if sub.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(t_col, fontsize=11)
            continue

        x = sub[param].to_numpy(dtype=float)
        y = sub[t_col].to_numpy(dtype=float)

        ax.scatter(x, y, s=18, alpha=0.7)

        # ---- LOG SCALE HERE ----
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

        ax.set_title(t_col, fontsize=11)
        ax.set_xlabel(param)
        ax.grid(alpha=0.25, which="both")

        if j == 0:
            ax.set_ylabel("t (simulation steps)")
        else:
            ax.tick_params(axis="y", labelleft=False)

    fig.suptitle(f"{event_label}\n{param} vs t-fractions", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_bivariate_tfrac_heatmap_grid(
    *,
    panel_data: List[List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]]],
    event_keys: Sequence[str],
    fractions: Sequence[float],
    param_x: str,
    param_y: str,
    out_path: Path,
    dpi: int = 200,
    cbar_label: str = "t (simulation steps)",
) -> None:
    n_rows = len(event_keys)
    n_cols = len(fractions)
    if n_rows == 0 or n_cols == 0:
        return

    # ---- Global vmin/vmax across all panels ----
    global_min = np.inf
    global_max = -np.inf
    for i in range(n_rows):
        for j in range(n_cols):
            pdata = panel_data[i][j]
            if pdata is None:
                continue
            _x, _y, z, _tcol = pdata
            finite = np.asarray(z, dtype=float)
            finite = finite[np.isfinite(finite)]
            if finite.size:
                global_min = min(global_min, float(finite.min()))
                global_max = max(global_max, float(finite.max()))

    if (not np.isfinite(global_min)) or (not np.isfinite(global_max)) or (global_min == global_max):
        print("[BIVARIATE_PLOT] No finite values to plot.")
        return

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3.2 * n_cols + 1.6, 3.0 * n_rows),
        dpi=dpi,
        squeeze=False,
    )

    # Space: left for row label + param_y label-per-row, right for colorbar
    left_margin = 0.24
    right_margin = 0.88
    fig.subplots_adjust(left=left_margin, right=right_margin, wspace=0.12, hspace=0.12)

    last_im = None
    row_paramy_text_positions = []  # store (y_center_in_figcoords)

    for i_ev, event_key in enumerate(event_keys):
        for j_f, frac in enumerate(fractions):
            ax = axes[i_ev][j_f]
            ax.set_facecolor("white")

            pdata = panel_data[i_ev][j_f]
            if pdata is None:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            x_vals, y_vals, z_mat, t_col = pdata
            Z = np.ma.masked_invalid(np.asarray(z_mat, dtype=float))

            im = ax.imshow(
                Z,
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                vmin=global_min,
                vmax=global_max,
            )
            last_im = im

            # Column titles
            if i_ev == 0:
                ax.set_title(t_col, fontsize=10)

            # ticks
            ax.set_xticks(np.arange(x_vals.size))
            ax.set_yticks(np.arange(y_vals.size))

            # Left column: show y tick labels + row label
            if j_f == 0:
                ax.set_yticklabels([format_float(v) for v in y_vals], fontsize=8)
                ax.tick_params(axis="y", pad=2)

                # Row label (event name), pushed far left
                ax.set_ylabel(event_key.replace("_", " "), fontsize=9)
                ax.yaxis.set_label_coords(-0.46, 0.5)

                # record y center for placing param_y text in figure coords
                bb = ax.get_position()  # in figure coordinates
                row_paramy_text_positions.append(bb.y0 + bb.height / 2.0)
            else:
                ax.set_yticklabels([])
                ax.tick_params(axis="y", which="both", length=3)

            # X ticklabels only on bottom row
            if i_ev == n_rows - 1:
                ax.set_xticklabels(
                    [format_float(v) for v in x_vals],
                    rotation=90,
                    ha="center",
                    fontsize=8,
                )
                ax.set_xlabel(param_x, fontsize=9)
            else:
                ax.set_xticklabels([])
                ax.tick_params(axis="x", which="both", length=3)

    # ---- Add param_y once per row, between row label and first heatmap ----
    # We position it just left of the first column axes area.
    # x is in figure coords: slightly left of left_margin.
    x_paramy = left_margin - 0.035
    for y_center in row_paramy_text_positions:
        fig.text(
            x_paramy, y_center, param_y,
            va="center", ha="right",
            rotation=90,
            fontsize=10,
        )

    # ---- Shared colorbar ----
    if last_im is not None:
        cax = fig.add_axes([0.90, 0.15, 0.02, 0.70])
        cbar = fig.colorbar(last_im, cax=cax)
        cbar.set_label(cbar_label, fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[BIVARIATE_PLOT] Saved: {out_path}")


# ---------------------------------------------------------------------
# Bivariate kon / koff1 interactions (science-readable)
# ---------------------------------------------------------------------


def _make_log_quantile_bins(
    values: np.ndarray,
    n_bins: int,
    param_name: str,
) -> Tuple[np.ndarray, List[ParamBin]]:
    """Return log10-quantile edges and readable raw bins."""
    log_vals = np.log10(values.astype(float))
    q = np.linspace(0.0, 1.0, n_bins + 1)
    edges_log = np.quantile(log_vals, q)

    edges_log_unique = np.unique(edges_log)
    if edges_log_unique.size - 1 < n_bins:
        print(
            f"[BINS] Requested {n_bins} bins for {param_name}, "
            f"but only {edges_log_unique.size - 1} distinct bins available."
        )
    edges_log = edges_log_unique
    if edges_log.size < 2:
        raise ValueError(f"Not enough variation in {param_name} to build bins.")

    edges_raw = 10 ** edges_log
    bins: List[ParamBin] = []
    for i in range(edges_raw.size - 1):
        bins.append(ParamBin(index=i, low=float(edges_raw[i]), high=float(edges_raw[i + 1])))

    print(f"[BINS] {param_name} bins (raw units):")
    for b in bins:
        print(f"  Bin {b.index}: {b.label}")

    return edges_log, bins


def plot_tfrac_heatmap(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    z_mat: np.ndarray,
    param_x: str,
    param_y: str,
    t_col: str,
    title: str,
    out_path: str,
    dpi: int = 200,
) -> None:
    """
    Heatmap of t_fraction over (param_x, param_y) using **raw design values**.

    - X/Y axis ticks are the actual parameter values (formatted)
    - NaN cells stay white = no t_fraction reached for that combination
    """
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    Z = np.ma.masked_invalid(z_mat)

    fig, ax = plt.subplots(figsize=(6, 5), dpi=dpi)
    im = ax.imshow(
        Z,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(f"{t_col} (simulation steps)")

    ax.set_title(title, fontsize=11)

    xticks = np.arange(x_vals.size)
    yticks = np.arange(y_vals.size)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([format_float(v) for v in x_vals], rotation=25, ha="right")
    ax.set_yticklabels([format_float(v) for v in y_vals])

    ax.set_xlabel(param_x)
    ax.set_ylabel(param_y)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)



# ---------------------------------------------------------------------
# High-level drivers
# ---------------------------------------------------------------------


def _univariate_dir(output_dir: Path, category: str) -> Path:
    """Directory for all univariate figures of a category (typically: event_key)."""
    return Path(output_dir) / "univariate" / category


def _bivariate_dir(output_dir: Path, category: str) -> Path:
    """Directory for all bivariate figures of a category (typically: event_key)."""
    return Path(output_dir) / "bivariate" / category


def _tcol_from_fraction(frac: float) -> str:
    """Convert a fraction (0.1, 0.5, ...) to a column name like 't10', 't50'."""
    return f"t{int(round(frac * 100))}"

def compute_delta_tfractions_per_uid(
    df_t_a: pd.DataFrame,
    df_t_b: pd.DataFrame,
    fractions: Sequence[float],
    *,
    prefix: str = "delta",
) -> pd.DataFrame:
    """
    ECDF-level delta between two events:

        delta_tXX(uid) = tXX(event_b, uid) - tXX(event_a, uid)

    Notes
    -----
    - tXX can be NaN if the ECDF never reaches that fraction -> delta becomes NaN.
    - This is *not* a per-cell delta. It is a delta of ECDF-derived summary times.
    """
    if df_t_a.empty or df_t_b.empty:
        return pd.DataFrame(columns=["uid"])

    df = df_t_a.merge(df_t_b, on="uid", how="inner", suffixes=("_a", "_b"))
    out = pd.DataFrame({"uid": df["uid"].astype(str).to_numpy()})

    for f in fractions:
        t_col = _tcol_from_fraction(float(f))
        a = df[f"{t_col}_a"].to_numpy(dtype=float)
        b = df[f"{t_col}_b"].to_numpy(dtype=float)
        out[f"{prefix}_{t_col}"] = b - a

    return out


def plot_scalar_ecdf_by_param_bins(
    df_bins: pd.DataFrame,
    bins: List[ParamBin],
    *,
    value_col: str,
    param: str,
    title: str,
    out_path: str,
    dpi: int = 200,
) -> None:
    """
    "ECDF by bins" for a scalar value (e.g. delta_t50).

    Each curve is the ECDF of `value_col` across UIDs in that bin.
    X axis is the scalar value (can be negative). Y axis is [0,1].
    """
    if df_bins.empty or value_col not in df_bins.columns:
        return

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=dpi)

    n_plotted = 0
    for b in bins:
        sub = df_bins.loc[df_bins["bin_index"] == b.index, value_col].to_numpy(dtype=float)
        sub = sub[np.isfinite(sub)]
        if sub.size == 0:
            continue
        sub.sort()
        y = np.arange(1, sub.size + 1, dtype=float) / float(sub.size)
        ax.plot(sub, y, lw=2, label=b.label)
        n_plotted += 1

    if n_plotted == 0:
        plt.close(fig)
        return

    ax.set_xlabel(f"{value_col} (simulation steps)")
    ax.set_ylabel("ECDF")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=8, loc="lower right", title=f"{param} range")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def run_univariate_ecdf_analysis(
    all_ecdf: Dict[int, Dict[str, np.ndarray]],
    meta: dict,
    df_params: pd.DataFrame,
    *,
    output_dir: Path,
    event_keys: Sequence[str],
    delta_event_keys: Sequence[Tuple[str, str, str]] = (),
    params_of_interest: Sequence[str],
    fractions: Sequence[float],
    n_param_bins: int = 4,
    fixed_params: Optional[Dict[str, Union[float, Tuple[float, float]]]] = None,
    dpi: int = 200,
    plot_format: str = "pdf"
) -> None:
    """Run the univariate ECDF analysis for a set of events and parameters."""
    n_timepoints = int(meta["n_timepoints"])
    t_axis = np.arange(n_timepoints, dtype=float)

    print(f"[UNIVARIATE] n_timepoints: {n_timepoints}")
    print(f"[UNIVARIATE] n_simulations with ECDF: {len(all_ecdf)}")

    df_params_filtered = filter_df_by_fixed_params(df_params, fixed_params)
    root_out = Path(output_dir)

    for event_key in event_keys:
        print(f"[UNIVARIATE] Event: {event_key}")

        out_dir = _univariate_dir(root_out, event_key)
        out_dir.mkdir(parents=True, exist_ok=True)

        ecdf_mat, used_uids = build_ecdf_matrix(
            all_ecdf=all_ecdf,
            key=event_key,
            n_timepoints=n_timepoints,
        )
        if ecdf_mat.size == 0 or not used_uids:
            print(f"[UNIVARIATE]   No ECDF curves for '{event_key}', skipping.")
            continue

        event_label = event_key.replace("_", " ")

        # t-fractions per uid (t10, t25, t50, ...)
        df_t = compute_tfractions_per_uid(
            ecdf_mat=ecdf_mat,
            used_uids=used_uids,
            fractions=fractions,
        )

        # population ECDF (single file)
        quantiles_dict = compute_population_quantiles(ecdf_mat)
        out_pop = out_dir / f"population_ecdf.{plot_format}"
        plot_population_ecdf(
            t_axis=t_axis,
            changing_params=params_of_interest,
            n_sims=len(used_uids),
            quantiles_dict=quantiles_dict,
            q_lower=0.25,
            q_upper=0.75,
            event_label=event_label,
            out_path=str(out_pop),
            dpi=dpi,
        )

        if not params_of_interest:
            continue

        for param in params_of_interest:
            if param not in df_params_filtered.columns:
                print(f"[UNIVARIATE]   Param '{param}' not in df_params, skipping.")
                continue

            print(f"[UNIVARIATE]   Param: {param}")

            df_bins, bins = make_param_quantile_bins(
                df_params=df_params_filtered,
                param=param,
                used_uids=used_uids,
                n_bins=n_param_bins,
            )
            if df_bins.empty or not bins:
                print(f"[UNIVARIATE]   No valid bins for '{param}', skipping.")
                continue

            df_bins = df_bins.merge(df_t, on="uid", how="inner")

            # ECDF by bins (one file per param)
            curves_by_bin = compute_median_ecdf_by_bin(
                ecdf_mat=ecdf_mat,
                used_uids=used_uids,
                df_bins=df_bins,
            )

            out_ecdf_bins = out_dir / f"ecdf_bins.{plot_format}"
            plot_ecdf_by_param_bins(
                t_axis=t_axis,
                curves_by_bin=curves_by_bin,
                bins=bins,
                event_label=event_label,
                param=param,
                out_path=str(out_ecdf_bins),
                dpi=dpi,
            )

            t_cols = [_tcol_from_fraction(float(f)) for f in fractions]
            out_tfrac_bins_grid = out_dir / f"tfrac_bins_{param}_grid.{plot_format}"

            plot_tfrac_vs_param_bins_grid(
                df_bins=df_bins,
                bins=bins,
                t_cols=t_cols,
                param=param,
                event_label=event_label,
                out_path=str(out_tfrac_bins_grid),
                dpi=dpi,
            )

            out_scatter_grid = out_dir / f"tfrac_scatter_{param}_grid.{plot_format}"
            plot_logparam_vs_tfrac_scatter_grid(
                df=df_bins,
                param=param,
                t_cols=t_cols,
                event_label=event_label,
                out_path=str(out_scatter_grid),
                dpi=dpi,
            )


    # ------------------------------------------------------------------
    # ECDF-level DELTAS (optional)
    # ------------------------------------------------------------------
    if not delta_event_keys:
        return

    print(f"[UNIVARIATE] n_delta_categories: {len(delta_event_keys)}")

    for delta_key, event_a, event_b in delta_event_keys:
        print(f"[DELTA] {delta_key}: {event_b} - {event_a}")

        out_dir = _univariate_dir(root_out, delta_key)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Build ECDF matrices for both events
        ecdf_a, used_a = build_ecdf_matrix(all_ecdf=all_ecdf, key=event_a, n_timepoints=n_timepoints)
        ecdf_b, used_b = build_ecdf_matrix(all_ecdf=all_ecdf, key=event_b, n_timepoints=n_timepoints)

        if ecdf_a.size == 0 or ecdf_b.size == 0 or not used_a or not used_b:
            print("[DELTA]   Missing ECDF curves for A or B, skipping.")
            continue

        # Keep only common uids and reindex matrices accordingly
        common = sorted(set(used_a).intersection(set(used_b)))
        if not common:
            print("[DELTA]   No common uids between A and B, skipping.")
            continue

        idx_a = {uid: i for i, uid in enumerate(used_a)}
        idx_b = {uid: i for i, uid in enumerate(used_b)}
        ecdf_a2 = np.vstack([ecdf_a[idx_a[uid]] for uid in common])
        ecdf_b2 = np.vstack([ecdf_b[idx_b[uid]] for uid in common])

        # t-fractions per uid for each event
        df_t_a = compute_tfractions_per_uid(ecdf_mat=ecdf_a2, used_uids=common, fractions=fractions)
        df_t_b = compute_tfractions_per_uid(ecdf_mat=ecdf_b2, used_uids=common, fractions=fractions)

        # delta_t10, delta_t50, ...
        df_delta = compute_delta_tfractions_per_uid(df_t_a, df_t_b, fractions, prefix="delta")
        if df_delta.empty:
            print("[DELTA]   Empty delta table, skipping.")
            continue

        # Merge params (already filtered) with delta
        df_merge = df_params_filtered.merge(df_delta, on="uid", how="inner")
        if df_merge.empty:
            print("[DELTA]   Empty merged params+delta table, skipping.")
            continue

        delta_label = f"{event_b} − {event_a} (ECDF-level)"

        if not params_of_interest:
            continue

        # Per-param binning and plots
        for param in params_of_interest:
            if param not in df_params_filtered.columns:
                print(f"[DELTA]   Param '{param}' not in df_params, skipping.")
                continue

            used_uids_delta = df_merge["uid"].astype(str).to_list()

            df_bins, bins = make_param_quantile_bins(
                df_params=df_params_filtered,
                param=param,
                used_uids=used_uids_delta,
                n_bins=n_param_bins,
            )
            if df_bins.empty or not bins:
                print(f"[DELTA]   No valid bins for '{param}', skipping.")
                continue

            # Attach delta columns to df_bins
            delta_cols = [f"delta_{_tcol_from_fraction(float(f))}" for f in fractions]
            df_bins = df_bins.merge(df_merge[["uid"] + delta_cols], on="uid", how="inner")

            # 0) "ECDF by bins" of delta scalars (before summaries)
            for f in fractions:
                t_col = _tcol_from_fraction(float(f))
                delta_col = f"delta_{t_col}"

                out_ecdf_bins = out_dir / f"delta_ecdf_bins_{param}_{t_col}.{plot_format}"
                plot_scalar_ecdf_by_param_bins(
                    df_bins=df_bins,
                    bins=bins,
                    value_col=delta_col,
                    param=param,
                    title=f"{delta_label}\nECDF of {delta_col} by {param} ranges",
                    out_path=str(out_ecdf_bins),
                    dpi=dpi,
                )

            # --- DELTA plots (GRID) ---
            t_cols = [_tcol_from_fraction(float(f)) for f in fractions]
            delta_cols = [f"delta_{c}" for c in t_cols]

            # tmp will contain: t10/t25/t50 = delta_t10/delta_t25/delta_t50
            tmp = df_bins.copy()
            for t_col, dcol in zip(t_cols, delta_cols):
                if dcol in tmp.columns:
                    tmp[t_col] = tmp[dcol]

            # 1) delta bins grid (median + IQR vs bin_index)
            out_bins_grid = out_dir / f"delta_bins_{param}_grid.{plot_format}"
            plot_tfrac_vs_param_bins_grid(
                df_bins=tmp,
                bins=bins,
                t_cols=t_cols,
                param=param,
                event_label=delta_label,
                out_path=str(out_bins_grid),
                dpi=dpi,
            )

            # 2) delta scatter grid (log x-scale, raw param values)
            out_scatter_grid = out_dir / f"delta_scatter_{param}_grid.{plot_format}"
            plot_logparam_vs_tfrac_scatter_grid(
                df=tmp,  # IMPORTANT: this function expects df + t_cols
                param=param,
                t_cols=t_cols,
                event_label=delta_label,
                out_path=str(out_scatter_grid),
                dpi=dpi,
            )

def run_bivariate_ecdf_analysis(
    *,
    all_ecdf: Dict[int, Dict[str, np.ndarray]],
    meta: Dict,
    df_params: pd.DataFrame,
    output_dir: Path,
    params_of_interest: Sequence[str],
    event_keys: Sequence[str],
    delta_event_keys: Sequence[Tuple[str, str, str]] = (),  # (delta_key, event_a, event_b)
    fractions: Sequence[float] = (0.1, 0.25, 0.5),
    fixed_params: Optional[Dict[str, Union[float, Tuple[float, float]]]] = None,
    dpi: int = 200,
    plot_format: str = "pdf",
) -> None:
    """
    Bivariate ECDF analysis:
      - normal grid: rows=event_keys, cols=t-fractions
      - delta grids: one grid per delta_key (rows=that single delta category, cols=t-fractions)
        OR if you prefer: rows = delta_key list (multiple deltas in one figure) -> easy tweak.
    """
    n_timepoints = int(meta.get("n_timepoints", 0))
    if n_timepoints <= 0:
        raise ValueError("meta['n_timepoints'] must be > 0")

    fixed_params = fixed_params or {}
    root_out = Path(output_dir)
    df_params_filtered = filter_df_by_fixed_params(df_params, fixed_params)


    for param_x, param_y in combinations(params_of_interest, 2):
        # ----------------------------
        # A) Normal events grid
        # ----------------------------
        out_dir = root_out / "bivariate_grid"
        out_dir.mkdir(parents=True, exist_ok=True)

        n_rows = len(event_keys)
        n_cols = len(fractions)
        panel_data: List[List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]]] = [
            [None for _ in range(n_cols)] for _ in range(n_rows)
        ]

        for i_ev, event_key in enumerate(event_keys):
            ecdf_mat, used_uids = build_ecdf_matrix(all_ecdf=all_ecdf, key=event_key, n_timepoints=n_timepoints)
            if ecdf_mat.size == 0 or not used_uids:
                print(f"[BIVARIATE] No ECDF for {event_key}, row empty.")
                continue

            for j_f, frac in enumerate(fractions):
                t_col = _tcol_from_fraction(float(frac))

                df_tfrac = compute_tfractions_per_uid(ecdf_mat=ecdf_mat, used_uids=used_uids, fractions=[float(frac)])
                df = df_params_filtered.merge(df_tfrac, on="uid", how="inner")
                df = df.replace({np.inf: np.nan, -np.inf: np.nan})
                if df.empty:
                    continue

                x_vals, y_vals, z_mat = build_tfrac_grid_direct(df=df, param_x=param_x, param_y=param_y, t_col=t_col)
                if x_vals.size == 0 or y_vals.size == 0:
                    continue

                panel_data[i_ev][j_f] = (x_vals, y_vals, z_mat, t_col)

        plot_bivariate_tfrac_heatmap_grid(
            panel_data=panel_data,
            event_keys=event_keys,
            fractions=fractions,
            param_x=param_x,
            param_y=param_y,
            out_path=out_dir / f"grid_{param_x}_{param_y}.{plot_format}",
            dpi=dpi,
            cbar_label="t (simulation steps)",
        )

        # ----------------------------
        # B) Delta grids (ALL deltas in ONE grid)
        # ----------------------------
        if not delta_event_keys:
            continue

        n_delta_rows = len(delta_event_keys)
        panel_data_delta: List[List[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]]] = [
            [None for _ in range(n_cols)] for _ in range(n_delta_rows)
        ]
        delta_row_labels: List[str] = []

        for i_d, (delta_key, event_a, event_b) in enumerate(delta_event_keys):
            print(f"[BIVARIATE_DELTA] {delta_key}: {event_b} - {event_a}")
            delta_row_labels.append(delta_key)

            ecdf_a, used_a = build_ecdf_matrix(all_ecdf=all_ecdf, key=event_a, n_timepoints=n_timepoints)
            ecdf_b, used_b = build_ecdf_matrix(all_ecdf=all_ecdf, key=event_b, n_timepoints=n_timepoints)
            if ecdf_a.size == 0 or ecdf_b.size == 0 or not used_a or not used_b:
                print("[BIVARIATE_DELTA] Missing ECDF curves for A or B, row empty.")
                continue

            common = sorted(set(used_a).intersection(set(used_b)))
            if not common:
                print("[BIVARIATE_DELTA] No common uids, row empty.")
                continue

            idx_a = {uid: i for i, uid in enumerate(used_a)}
            idx_b = {uid: i for i, uid in enumerate(used_b)}
            ecdf_a2 = np.vstack([ecdf_a[idx_a[uid]] for uid in common])
            ecdf_b2 = np.vstack([ecdf_b[idx_b[uid]] for uid in common])

            # t-fractions for both events (for ALL fractions at once)
            df_t_a = compute_tfractions_per_uid(ecdf_mat=ecdf_a2, used_uids=common, fractions=fractions)
            df_t_b = compute_tfractions_per_uid(ecdf_mat=ecdf_b2, used_uids=common, fractions=fractions)
            df_delta = compute_delta_tfractions_per_uid(df_t_a, df_t_b, fractions, prefix="delta")
            if df_delta.empty:
                print("[BIVARIATE_DELTA] Empty delta table, row empty.")
                continue

            # Merge with params (filtered once)
            df = df_params_filtered.merge(df_delta, on="uid", how="inner")
            df = df.replace({np.inf: np.nan, -np.inf: np.nan})
            if df.empty:
                print("[BIVARIATE_DELTA] Empty merged table, row empty.")
                continue

            # Fill each fraction column for this delta row
            for j_f, frac in enumerate(fractions):
                t_col = _tcol_from_fraction(float(frac))
                dcol = f"delta_{t_col}"

                if dcol not in df.columns:
                    continue

                # Reuse build_tfrac_grid_direct: temp column named t_col contains delta values
                df_tmp = df[[param_x, param_y, dcol]].copy()
                df_tmp[t_col] = df_tmp[dcol]
                df_tmp = df_tmp.drop(columns=[dcol])

                x_vals, y_vals, z_mat = build_tfrac_grid_direct(
                    df=df_tmp,
                    param_x=param_x,
                    param_y=param_y,
                    t_col=t_col,
                )
                if x_vals.size == 0 or y_vals.size == 0:
                    continue

                panel_data_delta[i_d][j_f] = (x_vals, y_vals, z_mat, t_col)

        # One single delta grid figure
        plot_bivariate_tfrac_heatmap_grid(
            panel_data=panel_data_delta,
            event_keys=delta_row_labels,  # rows = delta keys
            fractions=fractions,
            param_x=param_x,
            param_y=param_y,
            out_path= out_dir / f"grid_delta_{param_x}_{param_y}.{plot_format}",
            dpi=dpi,
            cbar_label="Δt (simulation steps)",
        )

# ---------------------------------------------------------------------
# Main configuration block (edit by hand, no parser)
# ---------------------------------------------------------------------
def _reduce_ecdf_keys(task, *, filament, donors, needed):
    """Worker: load one sim's ecdf npz, keep ONLY the requested event-key curves
    (float32 to halve RAM/IPC). Returns (uid, {key: curve}) or (uid, None)."""
    uid, sim_path = task
    try:
        sim = io_loader.load_simulation(uid, os.path.dirname(sim_path), filament,
                                        donors=donors, what=["ecdf"], strict=True)
        if not sim.ok or not sim.ecdf:
            return uid, None
        return uid, {k: sim.ecdf[k].astype(np.float32) for k in needed if k in sim.ecdf}
    except Exception:
        return uid, None


def _stream_ecdf(sim_dirs, filament, donors, needed, n_threads):
    """Build {uid: {event_key: curve}} restricted to `needed` keys. Bounds RAM to the
    curve stack of the few requested keys, not every npz key, and writes no cache."""
    worker = partial(_reduce_ecdf_keys, filament=filament, donors=list(donors), needed=list(needed))
    tasks = [(u, sim_dirs[u]) for u in sorted(sim_dirs)]
    chunk = max(1, min(16, len(tasks) // 256))
    out: Dict[str, Dict[str, np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=int(n_threads)) as ex:
        for uid, d in tqdm(ex.map(worker, tasks, chunksize=chunk), total=len(tasks),
                           desc="[ecdf]".ljust(16), unit="sim", ncols=110):
            if d:
                out[uid] = d
    return out


def main(
    batch_dir,
    output_dir: Optional[str] = None,
    *,
    donor: Optional[str] = None,
    fixed_params: Optional[Dict[str, Union[float, Tuple[float, float]]]] = None,
    event_keys: Sequence[str] = (),
    delta_event_keys: Sequence[Tuple[str, str, str]] = (),
    fractions: Sequence[float] = (0.1, 0.25, 0.5),
    n_threads: int = 8,
    plot_format: str = "png",
) -> None:
    """Stream the per-sim ECDF curves (keeping only the requested event keys) and run
    the univariate + bivariate analyses. No all-keys dict, no cache. event_keys /
    delta_event_keys default to the donor's standard recombination set."""
    batch_dir_path = Path(batch_dir).expanduser().resolve()
    sim_dirs, df_params, filament, donors, n_cells, n_tp = io_batch.resolve_sim_dirs(batch_dir_path)

    output_dir_path = Path(output_dir) if output_dir else (batch_dir_path / "analysis" / "ecdf")
    output_dir_path = output_dir_path.expanduser().resolve()
    output_dir_path.mkdir(parents=True, exist_ok=True)

    changing_params = utils.detect_changing_params(df_params)
    params_of_interest = list(changing_params.keys())

    donor = donor or (donors[0] if donors else None)
    if not event_keys and donor:
        event_keys = [f"{donor}_t_1st_association", f"{donor}_t_1st_dloop", f"{donor}_t_recombination"]
    if not delta_event_keys and donor:
        delta_event_keys = [
            (f"{donor}_delta_t_1st_association_t_1st_dloop", f"{donor}_t_1st_association", f"{donor}_t_1st_dloop"),
            (f"{donor}_delta_t_1st_dloop_t_recombination", f"{donor}_t_1st_dloop", f"{donor}_t_recombination"),
        ]

    fixed_params = fixed_params or {}
    needed = set(event_keys)
    for _dk, a, b in delta_event_keys:
        needed.update((a, b))

    uids = sorted(set(df_params["uid"].astype(str)) & set(sim_dirs))
    all_ecdf = _stream_ecdf({u: sim_dirs[u] for u in uids}, filament, donors, needed, n_threads)
    meta = {"n_timepoints": int(n_tp)}
    print(f"[ECDF] {len(all_ecdf)} sims  n_timepoints={n_tp}  events={list(event_keys)}", flush=True)

    run_univariate_ecdf_analysis(
        all_ecdf=all_ecdf, meta=meta, df_params=df_params, output_dir=output_dir_path,
        event_keys=event_keys, delta_event_keys=delta_event_keys,
        params_of_interest=params_of_interest, fractions=fractions, n_param_bins=8,
        fixed_params=fixed_params, dpi=200, plot_format=plot_format,
    )
    run_bivariate_ecdf_analysis(
        all_ecdf=all_ecdf, meta=meta, df_params=df_params, output_dir=output_dir_path,
        params_of_interest=params_of_interest, event_keys=event_keys,
        delta_event_keys=delta_event_keys, fractions=fractions,
        fixed_params=fixed_params, dpi=200, plot_format=plot_format,
    )
    print("[ECDF] done.", flush=True)
