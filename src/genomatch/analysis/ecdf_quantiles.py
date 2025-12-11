from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------
# Basic ECDF utilities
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


def compute_population_quantiles(
    ecdf_mat: np.ndarray,
    quantiles: Sequence[float] = (0.25, 0.5, 0.75),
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
# Parameter filtering: single value or range
# ---------------------------------------------------------------------


def filter_df_by_fixed_params(
    df: pd.DataFrame,
    fixed_params: Optional[Dict[str, Union[float, Tuple[float, float]]]],
    tol: float = 1e-9,
) -> pd.DataFrame:
    """
    Filter simulations by fixing some parameters.

    For each entry in fixed_params:
      - scalar value  -> keep rows where param ~= value (np.isclose)
      - (low, high)   -> keep rows with low <= param <= high

    This lets you "mute" other varying parameters, either to one value
    or to a sub-range that you know is safe.
    """
    if not fixed_params:
        return df

    out = df.copy()
    for name, spec in fixed_params.items():
        if name not in out.columns:
            print(f"[FILTER] Warning: parameter '{name}' not in df, skipping.")
            continue

        vals = out[name].astype(float).to_numpy()
        before = out.shape[0]

        if isinstance(spec, (list, tuple)) and len(spec) == 2:
            low, high = float(spec[0]), float(spec[1])
            mask = (vals >= low) & (vals <= high)
            desc = f"[{low}, {high}]"
        else:
            target = float(spec)  # type: ignore[arg-type]
            mask = np.isclose(vals, target, atol=tol, rtol=0.0)
            desc = f"~{target}"

        out = out.loc[mask].copy()
        after = out.shape[0]
        print(f"[FILTER] {name}{desc}: kept {after}/{before} simulations.")

    return out


# ---------------------------------------------------------------------
# Univariate binning and plotting
# ---------------------------------------------------------------------


def make_param_quantile_bins(
    df_params: pd.DataFrame,
    param: str,
    used_uids: List[int],
    n_bins: int,
) -> pd.DataFrame:
    """Assign each UID to a log-quantile bin of a parameter."""
    if param not in df_params.columns:
        raise KeyError(f"Parameter '{param}' not found in df_params.")

    df = df_params.loc[df_params["uid"].isin(used_uids), ["uid", param]].dropna().copy()
    if df.empty:
        return pd.DataFrame()

    vals = df[param].astype(float).to_numpy()
    mask_pos = vals > 0
    df = df.loc[mask_pos].copy()
    if df.empty:
        return pd.DataFrame()

    vals = df[param].astype(float).to_numpy()
    log_vals = np.log10(vals)

    q = np.linspace(0.0, 1.0, n_bins + 1)
    edges_log = np.quantile(log_vals, q)
    edges_log = np.unique(edges_log)
    if edges_log.size < 2:
        return pd.DataFrame()

    labels = [f"D{i+1}" for i in range(edges_log.size - 1)]
    df["log_param"] = np.log10(df[param].astype(float))

    df["bin_label"] = pd.cut(
        df["log_param"],
        bins=edges_log,
        labels=labels,
        include_lowest=True,
    )
    df = df.dropna(subset=["bin_label"])
    df["bin_label"] = df["bin_label"].astype(str)

    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    df["bin_index"] = df["bin_label"].map(label_to_idx)

    return df


def compute_median_ecdf_by_bin(
    ecdf_mat: np.ndarray,
    used_uids: List[int],
    df_bins: pd.DataFrame,
) -> Dict[str, np.ndarray]:
    """Compute median ECDF per parameter bin."""
    if df_bins.empty or ecdf_mat.size == 0:
        return {}

    uid_to_row = {uid: i for i, uid in enumerate(used_uids)}
    out: Dict[str, np.ndarray] = {}

    for label, grp in df_bins.groupby("bin_label", observed=True):
        indices = [uid_to_row[uid] for uid in grp["uid"].astype(int) if uid in uid_to_row]
        if not indices:
            continue
        mat_bin = ecdf_mat[indices, :]
        out[str(label)] = np.nanmedian(mat_bin, axis=0)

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
    quantiles_dict: Dict[float, np.ndarray],
    event_label: str,
    out_path: str,
    x_fraction: float = 0.6,
    dpi: int = 200,
) -> None:
    """Population ECDF: median + 25–75% band."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    q25 = quantiles_dict.get(0.25)
    q50 = quantiles_dict.get(0.5)
    q75 = quantiles_dict.get(0.75)
    if q50 is None or q50.size == 0:
        return

    fig, ax = plt.subplots(figsize=(6, 4), dpi=dpi)

    if q25 is not None and q75 is not None and q25.size > 0:
        ax.fill_between(
            t_axis,
            q25,
            q75,
            alpha=0.3,
            label="25–75% across simulations",
        )

    ax.plot(t_axis, q50, lw=2, label="Median ECDF")

    t_max = t_axis[int(len(t_axis) * x_fraction)]
    ax.set_xlim(t_axis[0], t_max)

    ymin, ymax = _auto_ylim([q25, q50, q75])
    ax.set_ylim(ymin, ymax)

    ax.set_xlabel("Simulation time step")
    ax.set_ylabel("Cumulative fraction of cells")
    ax.set_title(f"{event_label}\nPopulation ECDF", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_ecdf_by_param_bins(
    t_axis: np.ndarray,
    curves_by_label: Dict[str, np.ndarray],
    event_label: str,
    param: str,
    out_path: str,
    dpi: int = 200,
) -> None:
    """Median ECDF per parameter quantile bin."""
    if not curves_by_label:
        return

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=dpi)

    # Labels D1, D2, ... sorted by index
    labels = sorted(curves_by_label.keys(), key=lambda x: int(x[1:]))

    for label in labels:
        ax.plot(t_axis, curves_by_label[label], lw=2, label=label)

    ymin, ymax = _auto_ylim([curves_by_label[l] for l in labels])
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(t_axis[0], t_axis[-1])

    ax.set_xlabel("Simulation time step")
    ax.set_ylabel("Cumulative fraction of cells")
    ax.set_title(f"{event_label}\nMedian ECDF by {param} quantile bins", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_tfrac_vs_param_bins(
    df_bins: pd.DataFrame,
    t_col: str,
    param: str,
    event_label: str,
    out_path: str,
    dpi: int = 200,
) -> None:
    """Median t_fraction vs parameter bins (with IQR)."""
    if df_bins.empty or t_col not in df_bins.columns:
        return

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    grp = df_bins.groupby("bin_label", observed=True)[t_col]
    median = grp.median()
    q25 = grp.quantile(0.25)
    q75 = grp.quantile(0.75)

    labels = median.index.astype(str).tolist()
    x = np.arange(len(labels))

    med = median.to_numpy()
    err_low = med - q25.to_numpy()
    err_high = q75.to_numpy() - med

    fig, ax = plt.subplots(figsize=(6, 4), dpi=dpi)
    ax.errorbar(x, med, yerr=[err_low, err_high], fmt="o-", capsize=3)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(f"{param} quantile bins (low -> high)")
    ax.set_ylabel(f"{t_col} (simulation steps)")
    ax.set_title(f"{event_label}\n{t_col} vs {param} quantile bins", fontsize=11)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_logparam_vs_tfrac_scatter(
    df_bins: pd.DataFrame,
    t_col: str,
    param: str,
    event_label: str,
    out_path: str,
    dpi: int = 200,
) -> None:
    """Diagnostic scatter: log10(param) vs t_fraction."""
    if df_bins.empty or t_col not in df_bins.columns:
        return

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    df = df_bins[["log_param", t_col]].dropna()
    if df.empty:
        return

    x = df["log_param"].to_numpy()
    y = df[t_col].astype(float).to_numpy()

    fig, ax = plt.subplots(figsize=(5, 4), dpi=dpi)
    ax.scatter(x, y, s=15, alpha=0.7)

    ax.set_xlabel(f"log10({param})")
    ax.set_ylabel(f"{t_col} (simulation steps)")
    ax.set_title(f"{event_label}\nlog10({param}) vs {t_col}", fontsize=11)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------
# Bivariate kon / koff1 interactions
# ---------------------------------------------------------------------


def _make_log_quantile_bins(
    values: np.ndarray,
    n_bins: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return log10-quantile edges and centers."""
    log_vals = np.log10(values.astype(float))
    q = np.linspace(0.0, 1.0, n_bins + 1)
    edges_log = np.quantile(log_vals, q)
    edges_log = np.unique(edges_log)
    if edges_log.size < 2:
        raise ValueError("Not enough variation in parameter values to build bins.")
    centers_log = 0.5 * (edges_log[:-1] + edges_log[1:])
    return edges_log, centers_log


def assign_bivariate_bins(
    df: pd.DataFrame,
    param_x: str,
    param_y: str,
    n_bins_x: int,
    n_bins_y: int,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Attach bivariate (x_bin, y_bin) indices to each simulation."""
    if param_x not in df.columns or param_y not in df.columns:
        missing = [p for p in (param_x, param_y) if p not in df.columns]
        raise KeyError(f"Parameters not found in df: {missing}")

    df = df.copy()
    x_vals = df[param_x].astype(float).to_numpy()
    y_vals = df[param_y].astype(float).to_numpy()

    mask_pos = (x_vals > 0) & (y_vals > 0)
    df = df.loc[mask_pos].copy()
    if df.empty:
        raise ValueError("No positive values left for bivariate binning.")

    x_vals = df[param_x].astype(float).to_numpy()
    y_vals = df[param_y].astype(float).to_numpy()

    x_edges_log, x_centers_log = _make_log_quantile_bins(x_vals, n_bins_x)
    y_edges_log, y_centers_log = _make_log_quantile_bins(y_vals, n_bins_y)

    df["log_param_x"] = np.log10(df[param_x].astype(float))
    df["log_param_y"] = np.log10(df[param_y].astype(float))

    df["x_bin"] = pd.cut(
        df["log_param_x"],
        bins=x_edges_log,
        labels=np.arange(x_edges_log.size - 1),
        include_lowest=True,
    ).astype("float").astype("Int64")

    df["y_bin"] = pd.cut(
        df["log_param_y"],
        bins=y_edges_log,
        labels=np.arange(y_edges_log.size - 1),
        include_lowest=True,
    ).astype("float").astype("Int64")

    df = df.dropna(subset=["x_bin", "y_bin"])
    df["x_bin"] = df["x_bin"].astype(int)
    df["y_bin"] = df["y_bin"].astype(int)

    return df, x_centers_log, y_centers_log


def plot_t50_heatmap(
    z_mat: np.ndarray,
    param_x: str,
    param_y: str,
    title: str,
    out_path: str,
    x_labels: Optional[List[str]] = None,
    y_labels: Optional[List[str]] = None,
    dpi: int = 200,
) -> None:
    """2D heatmap of median t50 versus (param_x, param_y) bins."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    ny, nx = z_mat.shape
    if x_labels is None:
        x_labels = [f"D{i+1}" for i in range(nx)]
    if y_labels is None:
        y_labels = [f"D{i+1}" for i in range(ny)]

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=dpi)
    z_masked = np.ma.masked_invalid(z_mat)

    im = ax.imshow(z_masked, origin="lower", aspect="auto", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("t50 (simulation steps)")

    ax.set_xticks(np.arange(nx))
    ax.set_yticks(np.arange(ny))
    ax.set_xticklabels(x_labels)
    ax.set_yticklabels(y_labels)

    ax.set_xlabel(f"{param_x} quantile bins (low -> high)")
    ax.set_ylabel(f"{param_y} quantile bins (low -> high)")
    ax.set_title(title, fontsize=11)

    # Annotate values for quick reading
    for iy in range(ny):
        for ix in range(nx):
            if not np.isnan(z_mat[iy, ix]):
                ax.text(
                    ix,
                    iy,
                    f"{int(z_mat[iy, ix])}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white",
                )

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_t50_contour(
    z_mat: np.ndarray,
    x_centers_log: np.ndarray,
    y_centers_log: np.ndarray,
    param_x: str,
    param_y: str,
    title: str,
    out_path: str,
    dpi: int = 200,
) -> None:
    """Contour map of median t50 over log10(param_x) x log10(param_y)."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    ny, nx = z_mat.shape
    if nx != x_centers_log.size or ny != y_centers_log.size:
        raise ValueError("Shape mismatch between z_mat and centers.")

    X, Y = np.meshgrid(x_centers_log, y_centers_log)
    Z = np.ma.masked_invalid(z_mat)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=dpi)
    cf = ax.contourf(X, Y, Z, levels=8)
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label("t50 (simulation steps)")

    ax.set_xlabel(f"log10({param_x})")
    ax.set_ylabel(f"log10({param_y})")
    ax.set_title(title, fontsize=11)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------
# High-level drivers
# ---------------------------------------------------------------------


def run_univariate_ecdf_analysis(
    batch_dir: Path,
    all_ecdf: Dict[int, Dict[str, np.ndarray]],
    meta: dict,
    df_params: pd.DataFrame,
    *,
    output_dir: Path,
    event_keys: Sequence[str],
    params_of_interest: Sequence[str],
    fractions: Sequence[float],
    n_param_bins: int = 4,
    fixed_params: Optional[Dict[str, Union[float, Tuple[float, float]]]] = None,
    dpi: int = 200,
) -> None:
    """Run the univariate ECDF analysis for a set of events and parameters."""
    n_timepoints = int(meta["n_timepoints"])
    t_axis = np.arange(n_timepoints, dtype=float)

    print(f"[UNIVARIATE] n_timepoints: {n_timepoints}")
    print(f"[UNIVARIATE] n_simulations with ECDF: {len(all_ecdf)}")

    df_params_filtered = filter_df_by_fixed_params(df_params, fixed_params)

    for event_key in event_keys:
        print(f"[UNIVARIATE] Event: {event_key}")

        ecdf_mat, used_uids = build_ecdf_matrix(
            all_ecdf=all_ecdf,
            key=event_key,
            n_timepoints=n_timepoints,
        )
        if ecdf_mat.size == 0 or not used_uids:
            print(f"[UNIVARIATE]   No ECDF curves for '{event_key}', skipping.")
            continue

        event_label = event_key.replace("_", " ")

        df_t = compute_tfractions_per_uid(
            ecdf_mat=ecdf_mat,
            used_uids=used_uids,
            fractions=fractions,
        )

        # Population envelope (median + IQR)
        quantiles_dict = compute_population_quantiles(ecdf_mat)
        out_pop = output_dir / f"{event_key}_population_ecdf.png"
        plot_population_ecdf(
            t_axis=t_axis,
            quantiles_dict=quantiles_dict,
            event_label=event_label,
            out_path=str(out_pop),
            x_fraction=0.6,
            dpi=dpi,
        )

        if not params_of_interest:
            continue

        for param in params_of_interest:
            if param not in df_params_filtered.columns:
                print(f"[UNIVARIATE]   Param '{param}' not in df_params, skipping.")
                continue

            print(f"[UNIVARIATE]   Param: {param}")

            df_bins = make_param_quantile_bins(
                df_params=df_params_filtered,
                param=param,
                used_uids=used_uids,
                n_bins=n_param_bins,
            )
            if df_bins.empty:
                print(f"[UNIVARIATE]   No valid bins for '{param}', skipping.")
                continue

            df_bins = df_bins.merge(df_t, on="uid", how="inner")

            curves_by_label = compute_median_ecdf_by_bin(
                ecdf_mat=ecdf_mat,
                used_uids=used_uids,
                df_bins=df_bins,
            )

            out_ecdf_bins = output_dir / f"{event_key}_ecdf_by_{param}_bins.png"
            plot_ecdf_by_param_bins(
                t_axis=t_axis,
                curves_by_label=curves_by_label,
                event_label=event_label,
                param=param,
                out_path=str(out_ecdf_bins),
                dpi=dpi,
            )

            if "t50" in df_bins.columns:
                out_t50_bins = output_dir / f"{event_key}_t50_vs_{param}_bins.png"
                plot_tfrac_vs_param_bins(
                    df_bins=df_bins,
                    t_col="t50",
                    param=param,
                    event_label=event_label,
                    out_path=str(out_t50_bins),
                    dpi=dpi,
                )

                out_scatter = output_dir / f"{event_key}_scatter_{param}_t50.png"
                plot_logparam_vs_tfrac_scatter(
                    df_bins=df_bins,
                    t_col="t50",
                    param=param,
                    event_label=event_label,
                    out_path=str(out_scatter),
                    dpi=dpi,
                )


def run_bivariate_interaction_analysis(
    batch_dir: Path,
    all_ecdf: Dict[int, Dict[str, np.ndarray]],
    meta: dict,
    df_params: pd.DataFrame,
    *,
    output_dir: Path,
    event_key: str,
    param_x: str,
    param_y: str,
    fixed_params: Optional[Dict[str, Union[float, Tuple[float, float]]]] = None,
    target_fraction: float = 0.5,
    n_bins_x: int = 4,
    n_bins_y: int = 4,
    dpi: int = 200,
) -> None:
    """Run bivariate (param_x, param_y) interaction analysis on t50."""
    n_timepoints = int(meta["n_timepoints"])

    print(f"[BIVARIATE] Event: {event_key}")
    print(f"[BIVARIATE] Using parameters: {param_x}, {param_y}")

    ecdf_mat, used_uids = build_ecdf_matrix(
        all_ecdf=all_ecdf,
        key=event_key,
        n_timepoints=n_timepoints,
    )
    if ecdf_mat.size == 0 or not used_uids:
        print(f"[BIVARIATE]   No ECDF curves for '{event_key}', skipping.")
        return

    df_t = compute_tfractions_per_uid(
        ecdf_mat=ecdf_mat,
        used_uids=used_uids,
        fractions=[target_fraction],
    )
    t_col = f"t{int(target_fraction * 100)}"

    df = df_params.loc[df_params["uid"].isin(used_uids)].copy()
    df = df.merge(df_t, on="uid", how="inner")

    df = filter_df_by_fixed_params(df, fixed_params)
    df = df.replace({np.inf: np.nan, -np.inf: np.nan})
    df = df.dropna(subset=[param_x, param_y, t_col])
    if df.empty:
        print("[BIVARIATE] No simulations left after filtering.")
        return

    df_bins, x_centers_log, y_centers_log = assign_bivariate_bins(
        df=df,
        param_x=param_x,
        param_y=param_y,
        n_bins_x=n_bins_x,
        n_bins_y=n_bins_y,
    )

    ny = len(y_centers_log)
    nx = len(x_centers_log)
    z_mat = np.full((ny, nx), np.nan, dtype=float)

    for (x_bin, y_bin), grp in df_bins.groupby(["x_bin", "y_bin"], observed=True):
        if grp.empty:
            continue
        med = grp[t_col].median()
        z_mat[y_bin, x_bin] = med

    x_labels = [f"D{i+1}" for i in range(nx)]
    y_labels = [f"D{i+1}" for i in range(ny)]

    title_heatmap = (
        f"{event_key.replace('_', ' ')}\n"
        f"{t_col} vs {param_x} x {param_y} quantile bins"
    )
    out_heatmap = output_dir / f"{event_key}_{t_col}_{param_x}_{param_y}_heatmap.png"
    plot_t50_heatmap(
        z_mat=z_mat,
        param_x=param_x,
        param_y=param_y,
        title=title_heatmap,
        out_path=str(out_heatmap),
        x_labels=x_labels,
        y_labels=y_labels,
        dpi=dpi,
    )

    title_contour = (
        f"{event_key.replace('_', ' ')}\n"
        f"{t_col} over log10({param_x}) x log10({param_y})"
    )
    out_contour = output_dir / f"{event_key}_{t_col}_{param_x}_{param_y}_contour.png"
    plot_t50_contour(
        z_mat=z_mat,
        x_centers_log=x_centers_log,
        y_centers_log=y_centers_log,
        param_x=param_x,
        param_y=param_y,
        title=title_contour,
        out_path=str(out_contour),
        dpi=dpi,
    )


# ---------------------------------------------------------------------
# Main configuration block (edit by hand, no parser)
# ---------------------------------------------------------------------


if __name__ == "__main__":
    # Import Genomatch loader here to avoid circular imports at import-time
    import genomatch.analysis.loader as loader

    # 1) Point this to your batch directory
    BATCH_DIR = Path("/home/nicolas/Documents/projects-data/genomatch/HPC/2025-12-08-15-42-33").expanduser()

    OUTPUT_DIR = BATCH_DIR / "analysis" / "ecdf_all"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 2) Load ECDFs and meta
    what: Sequence[loader.ResourceKind] = ("ecdf",)
    meta, _dlc, all_ecdf, _stats, _dloops, _results = loader.load(
        batch_dir=BATCH_DIR,
        what=what,
        strict=True,
        workers=None,
        limit=None,
        use_cache=True,
        show_progress=True,
    )

    params_path = Path(meta["params_path"])
    df_params = pd.read_csv(params_path, sep="\t")
    if "uid" not in df_params.columns:
        raise KeyError("Expected 'uid' column in parameters_space.tsv.")

    # 3) Fix or slice other varying parameters to mute their effect.
    #    You can mix scalar and ranges here.
    FIXED_PARAMS: Dict[str, Union[float, Tuple[float, float]]] = {
        "kext": 0.8,
        # "kext": (0.64, 0.8),
    }

    # 4) Univariate ECDF analysis (kon, koff1, ...)
    EVENT_KEYS = [
        "LYS2_t_1st_association",
        "LYS2_t_1st_dloop",
        "LYS2_t_recombination",
    ]
    PARAMS_OF_INTEREST = [
        "kon",
        "koff1",
        # "kext",
    ]
    FRACTIONS = (0.1, 0.5)  # t10 and t50

    # run_univariate_ecdf_analysis(
    #     batch_dir=BATCH_DIR,
    #     all_ecdf=all_ecdf,
    #     meta=meta,
    #     df_params=df_params,
    #     output_dir=OUTPUT_DIR,
    #     event_keys=EVENT_KEYS,
    #     params_of_interest=PARAMS_OF_INTEREST,
    #     fractions=FRACTIONS,
    #     n_param_bins=4,
    #     fixed_params=FIXED_PARAMS,
    #     dpi=200,
    # )

    # 5) Bivariate interaction analysis: kon x koff1 on t50
    INTER_EVENT_KEY = "LYS2_t_recombination"
    PARAM_X = "kon"
    PARAM_Y = "koff1"

    run_bivariate_interaction_analysis(
        batch_dir=BATCH_DIR,
        all_ecdf=all_ecdf,
        meta=meta,
        df_params=df_params,
        output_dir=OUTPUT_DIR,
        event_key=INTER_EVENT_KEY,
        param_x=PARAM_X,
        param_y=PARAM_Y,
        fixed_params=FIXED_PARAMS,
        target_fraction=0.5,  # t50
        n_bins_x=4,
        n_bins_y=4,
        dpi=200,
    )
