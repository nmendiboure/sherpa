from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import genomatch.analysis.loader as loader


# ---------------------------------------------------------------------
# ECDF handling
# ---------------------------------------------------------------------


def build_ecdf_matrix(
    all_ecdf: Dict[int, Dict[str, np.ndarray]],
    key: str,
    n_timepoints: int,
) -> Tuple[np.ndarray, List[int]]:
    """
    Build a (n_sims, n_timepoints) matrix for a given ECDF key.

    Each row is the ECDF of one simulation UID.
    """
    curves: List[np.ndarray] = []
    used_uids: List[int] = []

    for uid in sorted(all_ecdf.keys()):
        ecdf_dict = all_ecdf.get(uid)
        if not ecdf_dict:
            continue
        if key not in ecdf_dict:
            continue

        arr = np.asarray(ecdf_dict[key], dtype=float)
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
    """
    Compute pointwise ECDF quantiles across simulations.
    """
    if ecdf_mat.size == 0:
        return {q: np.array([]) for q in quantiles}

    q_arr = np.quantile(ecdf_mat, q=list(quantiles), axis=0)
    return {float(q): q_arr[i, :] for i, q in enumerate(quantiles)}


def time_to_fraction(ecdf_curve: np.ndarray, fraction: float) -> float:
    """
    Earliest time index where ECDF reaches a given fraction.
    Returns np.nan if never reached.
    """
    if ecdf_curve.size == 0:
        return np.nan

    idx = np.where(ecdf_curve >= fraction)[0]
    if idx.size == 0:
        return np.nan
    return float(idx[0])


def compute_tfractions_per_uid(
    ecdf_mat: np.ndarray,
    used_uids: List[int],
    fractions: Sequence[float],
) -> pd.DataFrame:
    """
    Compute characteristic times t_p per UID for a set of fractions p.

    Returns a DataFrame with columns: uid, t10, t25, t50, ...
    depending on the input `fractions`.
    """
    rows = []
    for uid, curve in zip(used_uids, ecdf_mat):
        row = {"uid": uid}
        for f in fractions:
            t = time_to_fraction(curve, f)
            row[f"t{int(f * 100)}"] = t
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Parameter binning
# ---------------------------------------------------------------------


def make_param_quantile_bins(
    df_params: pd.DataFrame,
    param: str,
    used_uids: List[int],
    n_bins: int,
) -> pd.DataFrame:
    """
    Assign each UID to a quantile bin of a parameter.

    We use quantiles so that each bin contains ~ the same number of
    simulations. The parameter itself can be broadly distributed.
    """
    if param not in df_params.columns:
        raise KeyError(f"Parameter '{param}' not found in df_params.")

    df = (
        df_params.loc[df_params["uid"].isin(used_uids), ["uid", param]]
        .dropna()
        .copy()
    )
    if df.empty:
        return pd.DataFrame()

    vals = df[param].astype(float).to_numpy()

    # Quantile edges in log-scale for robustness across orders of magnitude.
    # This keeps equal-count bins but avoids huge gaps at the high end.
    log_vals = np.log10(vals)
    q = np.linspace(0.0, 1.0, n_bins + 1)
    edges_log = np.quantile(log_vals, q)
    edges_log = np.unique(edges_log)

    if edges_log.size < 2:
        # No variation
        return pd.DataFrame()

    n_bins_eff = edges_log.size - 1
    labels = [f"D{i+1}" for i in range(n_bins_eff)]

    df["log_param"] = np.log10(df[param].astype(float))

    df["bin_label"] = pd.cut(
        df["log_param"],
        bins=edges_log,
        labels=labels,
        include_lowest=True,
    )
    df = df.dropna(subset=["bin_label"])
    df["bin_label"] = df["bin_label"].astype(str)

    # Integer index for ordering along x-axis
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    df["bin_index"] = df["bin_label"].map(label_to_idx)

    return df


def compute_median_ecdf_by_bin(
    ecdf_mat: np.ndarray,
    used_uids: List[int],
    df_bins: pd.DataFrame,
) -> Dict[str, np.ndarray]:
    """
    For each parameter bin, compute the median ECDF across simulations.
    """
    if df_bins.empty or ecdf_mat.size == 0:
        return {}

    uid_to_row = {uid: i for i, uid in enumerate(used_uids)}
    curves_by_label: Dict[str, np.ndarray] = {}

    for label, grp in df_bins.groupby("bin_label", observed=True):
        indices = [
            uid_to_row[uid]
            for uid in grp["uid"].astype(int).tolist()
            if uid in uid_to_row
        ]
        if not indices:
            continue

        mat_bin = ecdf_mat[indices, :]
        median_curve = np.nanmedian(mat_bin, axis=0)
        curves_by_label[str(label)] = median_curve

    return curves_by_label


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------


def _auto_ylim(curves: Sequence[np.ndarray]) -> Tuple[float, float]:
    """
    Choose a reasonable [ymin, ymax] based on the curves passed in.
    Avoids the '0-1 with tiny signal' problem.
    """
    if not curves:
        return 0.0, 1.0

    all_vals = np.concatenate([c[~np.isnan(c)] for c in curves if c.size > 0])
    if all_vals.size == 0:
        return 0.0, 1.0

    ymax = float(all_vals.max())
    # Give a bit of headroom, clamp to [0.2, 1.0]
    ymax = min(1.0, max(0.2, ymax * 1.05))
    return 0.0, ymax


def plot_population_ecdf(
    t_axis: np.ndarray,
    quantiles_dict: Dict[float, np.ndarray],
    event_label: str,
    out_path: str,
    *,
    x_fraction: float = 0.6,
    dpi: int = 200,
) -> None:
    """
    Population ECDF envelope for one event:
    - median (solid line)
    - 25–75 % band (shaded)

    x_fraction controls the visible fraction of the full time window.
    """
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

    # Limit x-axis to early time window (where the action is)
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
    *,
    dpi: int = 200,
) -> None:
    """
    Median ECDF per parameter quantile bin.

    Typically used with 4 bins (quartiles) so that all curves remain
    readable on a single panel.
    """
    if not curves_by_label:
        return

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4), dpi=dpi)

    labels = sorted(curves_by_label.keys(), key=lambda x: int(x[1:]))  # D1, D2, ...

    for label in labels:
        curve = curves_by_label[label]
        ax.plot(t_axis, curve, lw=2, label=label)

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
    *,
    dpi: int = 200,
) -> None:
    """
    Plot median t_fraction per parameter quantile bin, with 25–75 % IQR.
    """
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

    ax.errorbar(
        x,
        med,
        yerr=[err_low, err_high],
        fmt="o-",
        capsize=3,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(f"{param} quantile bins (low → high)")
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
    *,
    dpi: int = 200,
) -> None:
    """
    Diagnostic scatter: log10(param) vs t_fraction, one point per simulation.
    """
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
# Main driver
# ---------------------------------------------------------------------


def main(
    batch_dir: str,
    *,
    output_dir: Optional[str] = None,
    event_keys: Optional[List[str]] = None,
    params_of_interest: Optional[List[str]] = None,
    fractions: Sequence[float] = (0.1, 0.5),
    n_param_bins: int = 4,   # quartiles by default
    dpi: int = 200,
) -> None:
    """
    ECDF comparison script for Genomatch simulations.

    For each event key:
      1. Build population ECDF envelope (median + 25–75 % band).
      2. Compute characteristic times t_p (e.g. t10, t50) per simulation.
      3. For each parameter of interest:
         - assign simulations to quantile bins (quartiles),
         - plot median ECDF per bin,
         - plot t50 vs parameter bins (median + IQR),
         - plot log10(param) vs t50 scatter (optional, diagnostic).
    """
    batch_dir_path = Path(batch_dir).expanduser().resolve()
    if not batch_dir_path.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir_path}")

    print(f"[ECDF] Batch dir : {batch_dir_path}")

    if output_dir is None:
        out_dir_path = batch_dir_path / "analysis" / "ecdf_quantiles"
    else:
        out_dir_path = Path(output_dir).expanduser().resolve()

    out_dir_path.mkdir(parents=True, exist_ok=True)

    # Load ECDFs and meta
    what: Sequence[loader.ResourceKind] = ("ecdf",)
    meta, _dlc, all_ecdf, _stats, _dloops, _results = loader.load(
        batch_dir=batch_dir_path,
        what=what,
        strict=True,
        workers=None,
        limit=None,
        use_cache=True,
        show_progress=True,
    )

    n_timepoints = int(meta["n_timepoints"])
    t_axis = np.arange(n_timepoints, dtype=float)

    params_path = Path(meta["params_path"])
    df_params = pd.read_csv(params_path, sep="\t")
    if "uid" not in df_params.columns:
        raise KeyError("Expected 'uid' column in parameters_space.tsv.")

    if event_keys is None:
        event_keys = [
            "LYS2_t_1st_association",
            "LYS2_t_1st_dloop",
            "LYS2_t_recombination",
        ]

    print(f"[ECDF] n_timepoints: {n_timepoints}")
    print(f"[ECDF] Loaded ECDFs for {len(all_ecdf)} simulations.")

    # Loop on ECDF events
    for event_key in event_keys:
        print(f"[ECDF] Processing event key: {event_key}")

        ecdf_mat, used_uids = build_ecdf_matrix(
            all_ecdf=all_ecdf,
            key=event_key,
            n_timepoints=n_timepoints,
        )
        if ecdf_mat.size == 0 or not used_uids:
            print(f"[ECDF]   No ECDF curves for '{event_key}', skipping.")
            continue

        event_label = event_key.replace("_", " ")

        # 1) Population envelope
        q_dict = compute_population_quantiles(ecdf_mat)
        out_pop = out_dir_path / f"{event_key}_population_ecdf.png"
        plot_population_ecdf(
            t_axis=t_axis,
            quantiles_dict=q_dict,
            event_label=event_label,
            out_path=str(out_pop),
            x_fraction=0.6,
            dpi=dpi,
        )

        # 2) Characteristic times per UID
        df_tfrac = compute_tfractions_per_uid(
            ecdf_mat=ecdf_mat,
            used_uids=used_uids,
            fractions=fractions,
        )

        if not params_of_interest:
            continue

        # 3) Parameter-specific analyses
        for param in params_of_interest:
            if param not in df_params.columns:
                print(f"[ECDF]   Param '{param}' not in parameters_space.tsv, skipping.")
                continue

            print(f"[ECDF]   Stratifying by parameter: {param}")

            df_bins = make_param_quantile_bins(
                df_params=df_params,
                param=param,
                used_uids=used_uids,
                n_bins=n_param_bins,
            )
            if df_bins.empty:
                print(f"[ECDF]   No valid bins for '{param}', skipping.")
                continue

            # Attach t_fractions to each simulation in the bins
            df_bins = df_bins.merge(df_tfrac, on="uid", how="inner")

            # a) ECDF per bin (median curves)
            curves_by_label = compute_median_ecdf_by_bin(
                ecdf_mat=ecdf_mat,
                used_uids=used_uids,
                df_bins=df_bins,
            )
            out_ecdf_bins = out_dir_path / f"{event_key}_ecdf_by_{param}_bins.png"
            plot_ecdf_by_param_bins(
                t_axis=t_axis,
                curves_by_label=curves_by_label,
                event_label=event_label,
                param=param,
                out_path=str(out_ecdf_bins),
                dpi=dpi,
            )

            # b) t50 vs parameter bins (median + IQR)
            if "t50" in df_bins.columns:
                out_t50_bins = out_dir_path / f"{event_key}_t50_vs_{param}_bins.png"
                plot_tfrac_vs_param_bins(
                    df_bins=df_bins,
                    t_col="t50",
                    param=param,
                    event_label=event_label,
                    out_path=str(out_t50_bins),
                    dpi=dpi,
                )

                # c) Diagnostic scatter log10(param) vs t50
                out_scatter = out_dir_path / f"{event_key}_scatter_{param}_t50.png"
                plot_logparam_vs_tfrac_scatter(
                    df_bins=df_bins,
                    t_col="t50",
                    param=param,
                    event_label=event_label,
                    out_path=str(out_scatter),
                    dpi=dpi,
                )

    print("[ECDF] Done.")


# ---------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------

if __name__ == "__main__":
    # Adapt these paths/choices to your current batch.
    BATCH_DIR = "/home/nicolas/Documents/projects-data/genomatch/HPC/2025-12-08-15-42-33"

    OUTPUT_DIR = None  # None → put figures under <batch>/analysis/ecdf_quantiles

    DONOR_NAME = "LYS2"
    EVENT_KEYS = [
        f"{DONOR_NAME}_t_1st_association",
        f"{DONOR_NAME}_t_1st_dloop",
        f"{DONOR_NAME}_t_recombination",
    ]

    PARAMS_OF_INTEREST = [
        "kon",
        "koff1",
        # "kext",
    ]

    main(
        batch_dir=BATCH_DIR,
        output_dir=OUTPUT_DIR,
        event_keys=EVENT_KEYS,
        params_of_interest=PARAMS_OF_INTEREST,
        fractions=(0.1, 0.5),  # t10 and t50
        n_param_bins=4,        # quartiles → D1..D4
        dpi=200,
    )
