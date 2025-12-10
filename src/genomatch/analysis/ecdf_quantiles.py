from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import genomatch.analysis.loader as loader


# ---------------------------------------------------------------------
# Core helpers: ECDF handling
# ---------------------------------------------------------------------


def build_ecdf_matrix(
    all_ecdf: Dict[int, Dict[str, np.ndarray]],
    key: str,
    n_timepoints: int,
) -> Tuple[np.ndarray, List[int]]:
    """
    Build a (n_sims, n_timepoints) matrix for a given ECDF key.

    Each row is the ECDF of one simulation UID.

    Parameters
    ----------
    all_ecdf
        Mapping uid -> dict[event_key -> 1D ECDF array].
    key
        ECDF key to extract (e.g. 't_1st_association', 't_1st_dloop').
    n_timepoints
        Expected length of each ECDF array.

    Returns
    -------
    mat : ndarray, shape (n_sims, n_timepoints)
    used_uids : list[int]
        UIDs for which a valid ECDF was found.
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


def compute_ecdf_quantiles(
    ecdf_mat: np.ndarray,
    quantiles: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9),
) -> Dict[float, np.ndarray]:
    """
    Compute pointwise ECDF quantiles across simulations.

    Returns q -> ECDF_q(t). If no data, curves are empty arrays.
    """
    if ecdf_mat.size == 0:
        return {q: np.array([]) for q in quantiles}

    ecdf_q = np.quantile(ecdf_mat, q=list(quantiles), axis=0)
    return {float(q): ecdf_q[i, :] for i, q in enumerate(quantiles)}


def time_to_fraction(ecdf_curve: np.ndarray, fraction: float) -> float:
    """
    For a single ECDF curve, return the earliest time index where it
    crosses a given fraction.

    If the ECDF never reaches 'fraction', returns np.nan.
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

    Parameters
    ----------
    ecdf_mat
        2D array of ECDF curves (n_sims, n_timepoints).
    used_uids
        List of UIDs corresponding to rows of ecdf_mat.
    fractions
        Sequence of fractions (e.g. [0.1, 0.5, 0.9]).

    Returns
    -------
    df_tfrac : DataFrame
        Columns: uid, t10, t50, t90 (depending on fractions).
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
# Parameter binning (quantile bins for log-spaced params)
# ---------------------------------------------------------------------


def make_param_quantile_bins(
    df_params: pd.DataFrame,
    param: str,
    used_uids: List[int],
    n_bins: int,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Assign each UID to a quantile bin of a parameter.

    The parameter can span several orders of magnitude; quantile bins are
    built in the original scale (monotonic w.r.t. log scale).

    Parameters
    ----------
    df_params
        Dataframe containing 'uid' and param.
    param
        Parameter to bin (kon, koff1, kext, kjump, ...).
    used_uids
        UIDs that have ECDF data for the event.
    n_bins
        Number of quantile bins (e.g. 3, 5, 10).

    Returns
    -------
    df_bins : DataFrame
        Columns: uid, param, bin_label, bin_index, log_param.
    edges : ndarray
        Quantile edges (original parameter scale).
    """
    if param not in df_params.columns:
        raise KeyError(f"Parameter '{param}' not found in df_params.")

    df = df_params.loc[df_params["uid"].isin(used_uids), ["uid", param]].dropna()
    if df.empty:
        return pd.DataFrame(), np.array([])

    vals = df[param].astype(float).to_numpy()

    # Quantile edges in linear scale, then deduplicate to avoid zero-width bins
    q = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(vals, q)
    edges = np.unique(edges)

    if edges.size < 2:
        # No variation
        return pd.DataFrame(), edges

    # Build bin labels D1..Dk where k = number of actual bins
    n_bins_eff = edges.size - 1
    labels = [f"D{i+1}" for i in range(n_bins_eff)]

    df["bin_label"] = pd.cut(
        df[param].astype(float),
        bins=edges,
        labels=labels,
        include_lowest=True,
    )
    df = df.dropna(subset=["bin_label"])

    # Map label to integer index
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    df["bin_index"] = df["bin_label"].astype(str).map(label_to_idx)

    # log10 param for plotting (avoid -inf)
    df["log_param"] = np.log10(df[param].astype(float))

    return df, edges


# ---------------------------------------------------------------------
# Plotting routines
# ---------------------------------------------------------------------


def plot_ecdf_envelope(
    t_axis: np.ndarray,
    quantiles_dict: Dict[float, np.ndarray],
    event_label: str,
    out_path: str,
    *,
    t_max_fraction: float = 0.4,
    dpi: int = 200,
) -> None:
    """
    Plot the population ECDF envelope: median, 25–75%, 10–90%.

    The x-axis is truncated to the early time window (t_max_fraction of
    the simulation) where the ECDF actually changes.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=dpi)

    q10 = quantiles_dict.get(0.1)
    q25 = quantiles_dict.get(0.25)
    q50 = quantiles_dict.get(0.5)
    q75 = quantiles_dict.get(0.75)
    q90 = quantiles_dict.get(0.9)

    if q10 is not None and q90 is not None and q10.size > 0:
        ax.fill_between(t_axis, q10, q90, alpha=0.25, label="10–90% across simulations")

    if q25 is not None and q75 is not None and q25.size > 0:
        ax.fill_between(t_axis, q25, q75, alpha=0.4, label="25–75% across simulations")

    if q50 is not None and q50.size > 0:
        ax.plot(t_axis, q50, lw=2, label="Median ECDF")

    t_max = t_axis[int(len(t_axis) * t_max_fraction)]
    ax.set_xlim(t_axis[0], t_max)

    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Simulation time step")
    ax.set_ylabel("Cumulative fraction of cells")
    ax.set_title(f"{event_label}\nPopulation ECDF envelope", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_ecdf_for_param_groups(
    t_axis: np.ndarray,
    all_ecdf: Dict[int, Dict[str, np.ndarray]],
    event_key: str,
    group_df: pd.DataFrame,
    param: str,
    out_path: str,
    *,
    n_groups_to_show: int = 3,
    dpi: int = 200,
) -> None:
    """
    Plot median ECDF curves for a subset of parameter bins.

    If n_groups_to_show >= number of bins, all bins are shown.
    Otherwise, n_groups_to_show bins are selected evenly across the
    available range (e.g. D1, D3, D5, D7, D9 for 5 groups out of 10).
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if group_df.empty:
        return

    unique_bins = sorted(group_df["bin_index"].unique())
    n_available = len(unique_bins)

    if n_available == 0:
        return

    # How many bins do we actually show?
    n_show = min(max(1, n_groups_to_show), n_available)

    if n_show == n_available:
        bins_to_plot = unique_bins
    else:
        # Evenly spaced indices across the bin range
        idxs = np.linspace(0, n_available - 1, n_show, dtype=int)
        bins_to_plot = [unique_bins[i] for i in idxs]

    fig, ax = plt.subplots(figsize=(6, 4), dpi=dpi)

    for b in bins_to_plot:
        mask = group_df["bin_index"] == b
        uids = group_df.loc[mask, "uid"].astype(int).tolist()
        if not uids:
            continue

        curves = []
        for uid in uids:
            ecdf_dict = all_ecdf.get(uid)
            if not ecdf_dict or event_key not in ecdf_dict:
                continue
            arr = np.asarray(ecdf_dict[event_key], dtype=float)
            curves.append(arr)

        if not curves:
            continue

        mat = np.vstack(curves)
        median_curve = np.nanmedian(mat, axis=0)

        label = group_df.loc[group_df["bin_index"] == b, "bin_label"].iloc[0]
        ax.plot(t_axis, median_curve, lw=2, label=str(label))

    ax.set_xlim(t_axis[0], t_axis[-1])
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Simulation time step")
    ax.set_ylabel("Cumulative fraction of cells")
    ax.set_title(f"{event_key.replace('_', ' ')}\nMedian ECDF by {param} bins", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)



def plot_param_vs_tfrac_scatter(
    df_params: pd.DataFrame,
    df_tfrac: pd.DataFrame,
    param: str,
    t_col: str,
    event_label: str,
    out_path: str,
    *,
    dpi: int = 200,
) -> None:
    """
    Scatter plot: log10(parameter) vs t_fraction (per simulation).

    This directly shows monotonic or saturating trends.
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if param not in df_params.columns:
        print(f"[ECDF] Parameter '{param}' not found in df_params, skipping scatter.")
        return

    df = (
        df_params[["uid", param]]
        .merge(df_tfrac[["uid", t_col]], on="uid", how="inner")
        .dropna(subset=[param, t_col])
    )
    if df.empty:
        print(f"[ECDF] No data for '{param}' and {t_col}.")
        return

    x = np.log10(df[param].astype(float).to_numpy())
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


def plot_param_bins_vs_tfrac(
    group_df: pd.DataFrame,
    t_col: str,
    param: str,
    event_label: str,
    out_path: str,
    *,
    dpi: int = 200,
) -> None:
    """
    Plot median t_frac per parameter quantile bin, with 25–75% IQR.

    x-axis is the bin index (low to high parameter values).
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if group_df.empty:
        return

    grp = group_df.groupby("bin_label", observed=True)[t_col]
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
    ax.set_xlabel(f"{param} quantile bins (low to high)")
    ax.set_ylabel(f"{t_col} (simulation steps)")
    ax.set_title(f"{event_label}\n{t_col} vs {param} quantile bins", fontsize=11)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------
# Main analysis driver
# ---------------------------------------------------------------------


def main(
    batch_dir: str,
    *,
    output_dir: Optional[str] = None,
    event_keys: Optional[List[str]] = None,
    params_of_interest: Optional[List[str]] = None,
    fractions: Sequence[float] = (0.1, 0.5, 0.9),
    n_param_bins: int = 10,
    n_param_groups_for_ecdf: int = 3,
    dpi: int = 200,
) -> None:
    """
    Quantify and visualize ECDF differences for Genomatch simulations.

    For each ECDF event key:
      1. load ECDFs via loader.load,
      2. compute population ECDF envelope (median, 25–75, 10–90),
      3. compute characteristic times t_p per simulation,
      4. for each parameter of interest:
         - build parameter quantile bins (e.g. deciles),
         - plot median ECDF for a few bins (low / mid / high),
         - plot log10(param) vs t50 scatter,
         - plot t50 vs parameter quantile bins with IQR.

    The goal is to obtain clean, quantitative relationships between
    kinetic parameters (kon, koff1, kext, kjump) and the timing of
    key events in the pre–D-loop and recombination phases.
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

    # 1) Load ECDFs and metadata
    what: Sequence[loader.ResourceKind] = ("ecdf",)
    meta, _all_dlc, all_ecdf, _all_stats, _all_dloops, _results = loader.load(
        batch_dir=batch_dir_path,
        what=what,
        strict=True,
        workers=None,
        limit=None,
        use_cache=True,
        show_progress=True,
    )

    n_timepoints = int(meta["n_timepoints"])
    params_path = Path(meta["params_path"])
    df_params = pd.read_csv(params_path, sep="\t")

    if "uid" not in df_params.columns:
        raise KeyError("Expected 'uid' column in parameters_space.tsv.")

    if event_keys is None:
        event_keys = [
            "t_1st_association",
            "t_1st_dloop",
            "t_recombination",
        ]

    t_axis = np.arange(n_timepoints, dtype=float)

    print(f"[ECDF] n_timepoints: {n_timepoints}")
    print(f"[ECDF] Loaded ECDFs for {len(all_ecdf)} simulations.")

    # 2) Loop on ECDF events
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

        # 2.1 Population envelope
        quantiles_dict = compute_ecdf_quantiles(ecdf_mat)
        out_env = out_dir_path / f"ecdf_envelope_{event_key}.png"
        plot_ecdf_envelope(
            t_axis=t_axis,
            quantiles_dict=quantiles_dict,
            event_label=event_label,
            out_path=str(out_env),
            t_max_fraction=0.4,
            dpi=dpi,
        )

        # 2.2 Characteristic times per UID
        df_tfrac = compute_tfractions_per_uid(
            ecdf_mat=ecdf_mat,
            used_uids=used_uids,
            fractions=fractions,
        )

        if not params_of_interest:
            continue

        # 2.3 Parameter-specific analyses
        for param in params_of_interest:
            if param not in df_params.columns:
                print(f"[ECDF]   Param '{param}' not in parameters_space.tsv, skipping.")
                continue

            print(f"[ECDF]   Stratifying by parameter: {param}")

            # Build quantile bins
            df_bins, edges = make_param_quantile_bins(
                df_params=df_params,
                param=param,
                used_uids=used_uids,
                n_bins=n_param_bins,
            )
            if df_bins.empty:
                print(f"[ECDF]   No valid bins for '{param}', skipping.")
                continue

            # Merge tfrac into bins
            df_bins = df_bins.merge(df_tfrac, on="uid", how="inner")

            # 2.3.1 ECDF curves for a few bins (low/mid/high)
            out_groups = out_dir_path / f"ecdf_{event_key}_by_{param}_bins.png"
            plot_ecdf_for_param_groups(
                t_axis=t_axis,
                all_ecdf=all_ecdf,
                event_key=event_key,
                group_df=df_bins,
                param=param,
                out_path=str(out_groups),
                n_groups_to_show=n_param_groups_for_ecdf,
                dpi=dpi,
            )

            # 2.3.2 log10(param) vs t50 scatter
            if "t50" in df_tfrac.columns:
                out_scatter = out_dir_path / f"{event_key}_scatter_{param}_t50.png"
                plot_param_vs_tfrac_scatter(
                    df_params=df_params,
                    df_tfrac=df_tfrac,
                    param=param,
                    t_col="t50",
                    event_label=event_label,
                    out_path=str(out_scatter),
                    dpi=dpi,
                )

            # 2.3.3 t50 vs parameter quantile bins
            if "t50" in df_bins.columns:
                out_bins = out_dir_path / f"{event_key}_bins_{param}_t50.png"
                plot_param_bins_vs_tfrac(
                    group_df=df_bins,
                    t_col="t50",
                    param=param,
                    event_label=event_label,
                    out_path=str(out_bins),
                    dpi=dpi,
                )

    print("[ECDF] Done.")


# ---------------------------------------------------------------------
# Script entry point
# ---------------------------------------------------------------------

if __name__ == "__main__":
    BATCH_DIR = "/home/adminico/Documents/projects-data/genomatch/HPC/2025-12-10/2025-12-08-15-42-33"

    OUTPUT_DIR = None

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

    main(
        batch_dir=BATCH_DIR,
        output_dir=OUTPUT_DIR,
        event_keys=EVENT_KEYS,
        params_of_interest=PARAMS_OF_INTEREST,
        fractions=(0.1, 0.25, 0.5, 0.9),
        n_param_bins=10,              # deciles; set 3/5/10 as you like
        n_param_groups_for_ecdf=6,    # how many bins to show as ECDF curves
        dpi=200,
    )
