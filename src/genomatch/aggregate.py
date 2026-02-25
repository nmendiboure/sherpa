"""
Aggregate the individual trajectories and statistics of a simulation run.
Single-core optimized version (MPI removed).
"""

import os
import re
import time
from os.path import join

import numpy as np
import pandas as pd
import yaml

import genomatch.plot as plot
import genomatch.utils as utils


def _4c_profile(
    mat                 : np.ndarray,
    profiles_4c         : np.ndarray,
    step_4c_hours       : list[int],
    points              : list,
    convo               : int,
    current_bin_size    : int = 5_000,
    target_bin_size     : int = 1_000,
) -> np.ndarray:
    """
    Generate 4C-like profiles from a contact matrix.
    """

    for idx, (window, hour) in enumerate(zip(points, step_4c_hours)):
        # Average over the selected time steps
        profile = np.mean(mat[window, :], axis=0).astype(float)

        # Normalization safeguard: if the window has no contacts, keep zeros
        total = profile.sum()
        if total <= 0 or not np.isfinite(total):
            # just store zeros; nothing to normalize or convolve
            profiles_4c[idx] = 0.0
            continue

        # Normalize by the sum
        profile /= total

        # Optionnal rescaling
        if current_bin_size != target_bin_size:
            # Rescale profile to target bin size
            scale_factor = target_bin_size / current_bin_size
            profile *= scale_factor

        # Optional convolution smoothing
        if convo and convo > 1:
            kernel = np.ones(convo, dtype=float) / float(convo)
            profile = np.convolve(profile, kernel, mode="same")

        profiles_4c[idx] = profile

    return profiles_4c

def _load_metadata(simu_dir: str, verbose: bool) -> dict:
    """
    Read simulation metadata and decide if cells must be (re)loaded.
    """
    records_dir = join(simu_dir, "records")
    trajs_dir   = join(records_dir, "trajectories")
    plots_dir   = join(simu_dir, "plots")

    if not os.path.exists(records_dir):
        raise FileNotFoundError(f"Records directory {records_dir} not found.")
    if not os.path.exists(trajs_dir):
        raise FileNotFoundError(f"Trajectories directory {trajs_dir} not found.")

    simu_hash = os.path.basename(simu_dir)
    with open(join(simu_dir, f"{simu_hash}.yaml"), "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

        # filament and donors info
        data_fil        = data["filament"]
        donors_names    = [d["name"] for d in data["donors"]]
        timepoints      = data["parameters"]["n_timepoints"]
        n_hours         = data["parameters"]["n_hours"]
        cis_window      = data["parameters"]["cis_window"]
        capture_every   = data["parameters"]["capture_every"]
        filament_name   = data_fil["name"]
        filament_size   = len(data_fil["sequence"])
        n_donors        = len(donors_names)

        # aggregate params
        data_aggr       = data["plots"]["aggr"]
        crosslinkers    = data_aggr.get("crosslinkers", [500])
        step_4c_hour    = data_aggr.get("step_4c_hour", [2, 4, 6])
        step_4c_sd      = data_aggr.get("step_4c_sd", 3)
        convolution_4c  = data_aggr.get("convolution_4c", 5)
        bin_size_4c     = data_aggr.get("bin_size_4c", 1_000)
        plots_list      = data_aggr.get("list", [])


    # load bin info
    if not os.path.exists(join(simu_dir, "bins_meta.yaml")):
        raise FileNotFoundError(f"Bins metadata file not found in {simu_dir}.")
    with open(join(simu_dir, "bins_meta.yaml"), "r", encoding="utf-8") as f:
        bins_meta       = yaml.safe_load(f)
        bin_size        = bins_meta.get("bin_size")
        bins_names      = bins_meta.get("bins_names")
        n_bins          = len(bins_names)
        dsb_bin_id      = bins_meta.get("dsb_bin_id")
        cis_bins_ids    = bins_meta.get("cis_bins_id", [])

    # Discover available cells
    pattern         = re.compile(r"cell_(\d+)")
    all_traj_files  = os.listdir(trajs_dir)
    cells_list      = sorted([int(m.group(1)) for f in all_traj_files if (m := pattern.search(f))])
    n_cells         = len(cells_list)

    if verbose:
        print("[AGG] :: [INFO ] : Importing the individual trajectories", flush=True)
        print(f"[AGG] :: [INFO ] : Found {n_cells} trajectories", flush=True)

    return {
        "bins_names"            : bins_names,
        "bin_size"              : bin_size,
        "bin_size_4c"           : bin_size_4c,
        "capture_every"         : capture_every,
        "cells_list"            : cells_list,
        "cis_bins_ids"          : cis_bins_ids,
        "cis_window"            : cis_window,
        "convolution_4c"        : convolution_4c,
        "crosslinkers"          : crosslinkers,
        "donors_names"          : donors_names,
        "dsb_bin_id"            : dsb_bin_id,
        "filament_name"         : filament_name,
        "filament_size"         : filament_size,
        "plots_dir"             : plots_dir,
        "plots_list"            : plots_list,
        "n_bins"                : n_bins,
        "n_cells"               : n_cells,
        "n_hours"               : n_hours,
        "n_donors"              : n_donors,
        "records_dir"           : records_dir,
        "step_4c_sd"            : step_4c_sd,
        "step_4c_hour"          : step_4c_hour,
        "timepoints"            : timepoints,
        "trajs_dir"             : trajs_dir,
    }


def _normalize_vec(col: pd.Series, timepoints: int) -> np.ndarray:
    """
    Normalize a column of df_stats to integer event times.

    - Valid times are in [0, timepoints-1].
    - Anything invalid (None, NaN, '', -1, inf, out of range) becomes
      the sentinel 'timepoints' = "event never occurred".
    """
    # Convert everything to numeric; non-convertible -> NaN
    vals = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)

    # Sentinel by default
    out = np.full(vals.shape[0], timepoints, dtype=int)

    # Keep only finite values in [0, timepoints)
    mask = np.isfinite(vals) & (vals >= 0) & (vals < timepoints)
    out[mask] = vals[mask].astype(int)

    return out


def _compute_ecdf(times, timepoints, normalize=True):
    valid = times[times < timepoints]
    if valid.size == 0:
        return np.zeros(timepoints)

    counts = np.bincount(valid, minlength=timepoints)
    ecdf = np.cumsum(counts)
    if normalize:
        ecdf = ecdf / len(times)
    return ecdf

def _process_cells(cells_list: list[int], meta: dict):
    """
    Aggregate all cell-level NPZ bundles into population-level metrics.

    Assumptions:
    - Each cell is stored as a single NPZ bundle.
    - No YAML is used.
    - D-loops are stored column-wise (ragged arrays per cell).
    - Summary stats are stored as (summary_keys, summary_vals).

    Design goals:
    - Single NPZ load per cell
    - No dynamic resizing
    - Column-wise accumulation
    - No dict-per-row
    - Clear separation: load → accumulate → finalize
    """


    # ----------------------------
    # Metadata
    # ----------------------------
    trajs_dir       = meta["trajs_dir"]
    filament_name   = meta["filament_name"]
    donors          = meta["donors_names"]
    n_cells         = meta["n_cells"]
    timepoints      = meta["timepoints"]
    filament_size   = meta["filament_size"]
    capture_every   = meta["capture_every"]
    n_bins          = meta["n_bins"]
    cis_bins_ids    = np.asarray(meta["cis_bins_ids"], dtype=int)

    n_steps = timepoints // capture_every

    # ----------------------------
    # Allocate aggregation arrays
    # ----------------------------
    aggr_dlc_dict = {d: np.zeros((n_cells, timepoints), dtype=np.int16) for d in donors}

    aggr_n_bp_homologous_dict = {d: np.zeros(timepoints, dtype=np.float64) for d in donors}
    aggr_n_bp_associated      = np.zeros(timepoints, dtype=np.float64)
    aggr_n_bp_heterologous    = np.zeros(timepoints, dtype=np.float64)

    aggr_bins_contacts             = np.zeros((n_steps, n_bins), dtype=np.uint32)
    aggr_bins_contacts_dloops_only = np.zeros((n_steps, n_bins), dtype=np.uint32)

    n_4c = len(meta["step_4c_hour"])
    aggr_4c_profiles  = np.zeros((n_4c, n_bins), dtype=np.float64)
    aggr_4c_cis_ratio = np.zeros((n_4c, n_cells), dtype=np.float64)

    # ECDF placeholders (computed later from df_stats)
    ecdf_dict = {
        "t_1st_association": np.zeros(timepoints, dtype=np.float64),
        "t_1st_dloop": np.zeros(timepoints, dtype=np.float64),
        "t_recombination": np.zeros(timepoints, dtype=np.float64),
    }
    for d in donors:
        ecdf_dict[f"{d}_t_1st_association"] = np.zeros(timepoints, dtype=np.float64)
        ecdf_dict[f"{d}_t_1st_dloop"]       = np.zeros(timepoints, dtype=np.float64)
        ecdf_dict[f"{d}_t_recombination"]   = np.zeros(timepoints, dtype=np.float64)

    # ----------------------------
    # Precompute 4C windows
    # ----------------------------
    eight_hours_arr = np.linspace(0, n_steps - 1, 9, dtype=int)
    step_4c = list(eight_hours_arr[meta["step_4c_hour"]])
    sd = int(meta["step_4c_sd"])

    # Use numpy arrays (faster than Python lists for indexing)
    step_4c_span = [
        np.arange(max(0, s - sd), min(n_steps, s + sd + 1), dtype=int)
        for s in step_4c
    ]

    # ----------------------------
    # Summary accumulators (column-wise)
    # ----------------------------
    summary_keys_ref = None
    summary_cols: dict[str, list[str]] = {}
    stats_index: list[int] = []

    # ----------------------------
    # D-loop accumulators (ragged -> concatenate once)
    # ----------------------------
    donors_ref = None

    d_cell_list   = []
    d_size_list   = []
    d_period_list = []
    d_bin_list    = []
    d_t0_list     = []
    d_tr_list     = []
    d_tm_list     = []
    d_t2_list     = []
    d_donor_list  = []

    # ==========================================================
    # Main loop
    # ==========================================================
    for c in cells_list:
        npz_path = join(trajs_dir, f"{filament_name}_track_traj_cell_{c}.npz")
        npz = np.load(npz_path, allow_pickle=False)

        # ---- trajectories ----
        # grab often-used arrays once
        bc = npz["bins_contacts"]

        # DLC + donor-specific homologous occupancy
        for d in donors:
            aggr_dlc_dict[d][c, :] = npz[f"{d}_DLC"]
            aggr_n_bp_homologous_dict[d] += npz[f"{d}_n_bp_associated"]

        aggr_n_bp_associated   += npz["n_bp_associated"]
        aggr_n_bp_heterologous += npz["n_bp_heterologous"]

        aggr_bins_contacts             += bc
        aggr_bins_contacts_dloops_only += npz["bins_contacts_dloops_only"]

        # ---- 4C cis ratio ----
        # compute on per-cell bc, store per cell
        for i, span in enumerate(step_4c_span):
            avg = bc[span].mean(axis=0)
            tot = float(avg.sum())
            if tot > 0.0:
                aggr_4c_cis_ratio[i, c] = float(avg[cis_bins_ids].sum()) / tot
            else:
                aggr_4c_cis_ratio[i, c] = np.nan

        # ---- summary ----
        s_keys = npz["summary_keys"].astype(str)
        s_vals = npz["summary_vals"].astype(str)

        if summary_keys_ref is None:
            summary_keys_ref = s_keys
            summary_cols = {k: [] for k in s_keys}

        for k, v in zip(s_keys, s_vals):
            summary_cols[k].append(v)
        stats_index.append(c)

        # ---- dloops ----
        if donors_ref is None and "donors" in npz.files:
            donors_ref = npz["donors"].astype(str)

        n_d = int(npz["dloops_n"][0]) if "dloops_n" in npz.files else 0
        if n_d > 0:
            did = npz["d_donor_id"]
            donor_str = np.where(did < 0, "H", donors_ref[did])

            chr_ = npz["d_chr"]
            bin_ = npz["d_bin"]
            bin_str = np.char.add(np.char.add(chr_.astype(str), ":"), bin_.astype(str))

            d_cell_list.append(np.full(n_d, c, dtype=np.int32))
            d_size_list.append(npz["d_size"])
            d_period_list.append(npz["d_period"])
            d_bin_list.append(bin_str)
            d_t0_list.append(npz["d_t_creation"])
            d_tr_list.append(npz["d_t_recombination"])
            d_tm_list.append(npz["d_t_microhomology"])
            d_t2_list.append(npz["d_time_to_dloop"])
            d_donor_list.append(donor_str)

    # ==========================================================
    # Finalize DataFrames (once)
    # ==========================================================
    if summary_keys_ref is not None:
        df_stats = pd.DataFrame({k: summary_cols[k] for k in summary_keys_ref}, index=stats_index)
        df_stats.sort_index(inplace=True)
    else:
        df_stats = pd.DataFrame()

    cols = [
        "cell", "size", "period", "bin", "donor",
        "t_creation", "t_recombination", "t_microhomology", "time_to_dloop"
    ]

    if d_cell_list:
        tr = np.concatenate(d_tr_list)
        df_dloops = pd.DataFrame({
            "cell": np.concatenate(d_cell_list),
            "size": np.concatenate(d_size_list),
            "period": np.concatenate(d_period_list),
            "bin": np.concatenate(d_bin_list),
            "donor": np.concatenate(d_donor_list),
            "t_creation": np.concatenate(d_t0_list),
            "t_recombination": np.where(tr < 0, np.nan, tr),
            "t_microhomology": np.where(np.concatenate(d_tm_list) < 0, np.nan, np.concatenate(d_tm_list)),
            "time_to_dloop": np.where(np.concatenate(d_t2_list) < 0, np.nan, np.concatenate(d_t2_list)),
        })
    else:
        df_dloops = pd.DataFrame(columns=cols)

    # ==========================================================
    # Fractions
    # ==========================================================
    norm = n_cells * (filament_size / 100.0)
    aggr_frac_bp_homologous_dict = {d: aggr_n_bp_homologous_dict[d] / norm for d in donors}
    aggr_frac_bp_associated      = aggr_n_bp_associated / norm
    aggr_frac_bp_heterologous    = aggr_n_bp_heterologous / norm

    # ==========================================================
    # 4C profiles on aggregated matrix
    # ==========================================================
    _4c_profile(
        mat=aggr_bins_contacts,
        points=step_4c_span,
        profiles_4c=aggr_4c_profiles,
        step_4c_hours=meta["step_4c_hour"],
        convo=meta["convolution_4c"],
        current_bin_size=meta["bin_size"],
        target_bin_size=meta["bin_size_4c"],
    )

    # ==========================================================
    # ECDF
    # ==========================================================
    if not df_stats.empty:
        for attr in ecdf_dict.keys():
            if attr in df_stats.columns:
                times = _normalize_vec(df_stats[attr], timepoints)
                ecdf_dict[attr] = _compute_ecdf(times, timepoints, normalize=True)

    # D-loops arrays for histograms / npz save
    dloops_sizes  = df_dloops["size"].to_numpy(dtype=np.uint32, copy=False) if not df_dloops.empty else np.empty(0, dtype=np.uint32)
    dloops_period = df_dloops["period"].to_numpy(dtype=np.uint32, copy=False) if not df_dloops.empty else np.empty(0, dtype=np.uint32)
    dloops_bins   = df_dloops["bin"].to_numpy(dtype="U", copy=False) if not df_dloops.empty else np.empty(0, dtype="U")

    return (
        aggr_dlc_dict,
        aggr_frac_bp_homologous_dict,
        aggr_frac_bp_associated,
        aggr_frac_bp_heterologous,
        aggr_bins_contacts,
        aggr_bins_contacts_dloops_only,
        aggr_4c_profiles,
        aggr_4c_cis_ratio,
        df_stats,
        dloops_sizes,
        dloops_period,
        dloops_bins,
        df_dloops,
        ecdf_dict,
    )


def _save_and_plot(
        meta,
        totals,
        plots_list,
        plot_format,
        log_scale,
        verbose
):
    """
    Save aggregated data and generate plots.
    """
    crosslinkers    = meta["crosslinkers"]
    records_dir     = meta["records_dir"]
    plots_dir       = meta["plots_dir"]
    filament_name   = meta["filament_name"]
    filament_size   = meta["filament_size"]
    donors_names    = meta["donors_names"]
    bins_names      = meta["bins_names"]
    timepoints      = meta["timepoints"]
    n_hours         = meta["n_hours"]
    capture_every   = meta["capture_every"]
    n_cells         = meta["n_cells"]

    aggr_dir = join(records_dir, "aggregated")
    os.makedirs(aggr_dir, exist_ok=True)

    (aggr_dlc_dict,
     aggr_n_bp_homologous_dict,
     aggr_n_bp_associated,
     aggr_n_bp_heterologous,
     aggr_bins_contacts,
     aggr_bins_contacts_dloops_only,
     aggr_4c_profiles,
     aggr_4c_cis_ratio,
     df_stats,
     dloops_sizes,
     dloops_period,
     dloops_bins,
     df_dloops,
     ecdf_dict,
     ) = totals

    # Save dataframes
    df_stats = df_stats.transpose()
    df_stats.to_csv(join(aggr_dir, f"{filament_name}_summary_stats.tsv"), sep="\t", index=True, header=True)
    df_dloops.to_csv(join(aggr_dir, f"{filament_name}_dloops.tsv"), sep="\t", index=False, header=True)

    # Save npz bundles
    for donor in donors_names:
        np.savez_compressed(
            file=join(aggr_dir, f"{filament_name}_{donor}_dlc_raw.npz"),
            arr=aggr_dlc_dict[donor]
        )

    np.savez_compressed(
        join(aggr_dir, f"{filament_name}_frac_bp_aggr.npz"),
        **{f"frac_bp_{d}": aggr_n_bp_homologous_dict[d] for d in donors_names},
        frac_bp_associated=aggr_n_bp_associated,
        frac_bp_heterologous=aggr_n_bp_heterologous,
    )

    np.savez_compressed(
        join(aggr_dir, f"{filament_name}_bins_aggr.npz"),
        contacts=aggr_bins_contacts,
        contacts_dloops_only=aggr_bins_contacts_dloops_only,
    )

    np.savez_compressed(
        join(aggr_dir, f"{filament_name}_dloops_aggr.npz"),
        sizes=dloops_sizes,
        period=dloops_period,
        bins=dloops_bins,
    )

    np.savez_compressed(
        join(aggr_dir, f"{filament_name}_4c_profiles_aggr.npz"),
        profiles_4c=aggr_4c_profiles,
    )

    np.savez_compressed(
        join(aggr_dir, f"{filament_name}_ecdf_aggr.npz"),
        **{k: np.asarray(v, dtype=np.float64) for k, v in ecdf_dict.items()},
    )
    
    ##########
    # Plotting
    ##########
    # Generate plots if requested
    if not plots_list:
        return

    # DLC aggregated plots
    if "dlc_aggregated" in plots_list:
        if verbose:
            print(f"[AGG] :: [INFO ] : Plotting population-level DLC", flush=True)
            print(f"[AGG] :: [INFO ] : Crosslinker densities: {crosslinkers}", flush=True)

        for donor in donors_names:
            mat2d = aggr_dlc_dict[donor]
            mat1d_cache = np.zeros((len(crosslinkers), timepoints), dtype=np.float32)
            for ii_xc, xc in enumerate(crosslinkers):
                mat1d: np.ndarray = utils.apply_crosslink(mat2d, xc, n_cells)
                mat1d_cache[ii_xc] = mat1d

                plot.plot_aggregated_dlc(
                    arr             = mat1d,
                    donor           = donor,
                    filament_name   = filament_name,
                    crosslinker     = xc,
                    n_cells         = n_cells,
                    n_hours         = n_hours,
                    outdir          = plots_dir,
                    plot_format     = plot_format,
                )

            np.savez_compressed(
                join(aggr_dir, f"{filament_name}_{donor}_dlc_crosslinked_aggr.npz"),
                **{f"arr{xc}": mat1d_cache[ii_xc] for ii_xc, xc in enumerate(crosslinkers)}
            )

    # Fraction of bp plots aggregated
    if 'fraction_bp_associated' in plots_list:
        frac_bp_pairs = [
            (f"frac_bp_{d}", aggr_n_bp_homologous_dict[d]) for d in donors_names
        ] + [
            ("frac_bp_associated",   aggr_n_bp_associated),
            ("frac_bp_heterologous", aggr_n_bp_heterologous),
        ]

        for attr, vec in frac_bp_pairs:
            plot.plot_aggregated_frac_bp(
                mat             = vec,
                attr            = attr,
                filament_name   = filament_name,
                filament_size   = filament_size,
                n_hours         = n_hours,
                outdir          = plots_dir,
                plot_format     = plot_format,
            )


    # Heatmaps
    heatmap_pairs = [
        (aggr_bins_contacts, "bins_contacts_aggregated"),
        (aggr_bins_contacts_dloops_only, "bins_contacts_dloops_aggregated"),
    ]
    for mat, attr in heatmap_pairs:
        if attr in plots_list:
            if verbose:
                print(f"[AGG] :: [INFO ] : Plotting {attr}", flush=True)
            plot.plot_bins_heatmap(
                mat             = mat,
                attr            = attr,
                bins            = bins_names,
                filament_name   = filament_name,
                plots_dir       = plots_dir,
                capture_every   = capture_every,
                timepoints      = timepoints,
                n_hours         = n_hours,
                log_scale       = False if "dloops" in attr else log_scale,
                plot_format     = plot_format,
            )

    # 4C profiles plots
    if "4c_profiles" in plots_list:
        if verbose:
            print(f"[AGG] :: [INFO ] : Plotting 4C-like profiles", flush=True)
            plot.plot_4c_profiles(
                profiles_arr    =   aggr_4c_profiles,
                cis_ratio_arr   =   aggr_4c_cis_ratio,
                hours           =   meta["step_4c_hour"],
                bins            =   bins_names,
                filament_name   =   filament_name,
                n_cells         =   n_cells,
                outdir          =   plots_dir,
                plot_format     =   plot_format,
                show_points     =   False,
            )

    # D-loops histograms
    histogram_triples = [
        (dloops_sizes,  "dloops_sizes_hist",  "sizes",  "bp"),
        (dloops_period, "dloops_period_hist", "period", "time units"),
        (dloops_bins,   "dloops_bins_hist",   "bins",   "chr:bin"),
    ]
    for m, a, s, u in histogram_triples:
        if a in plots_list:
            if verbose:
                print(f"[AGG] :: [INFO ] : Plotting {a}", flush=True)
            plot.plot_dloops_specs_histogram(
                mat             = m,
                spec            = s,
                unit            = u,
                n_cells         = n_cells,
                filament_name   = filament_name,
                plots_dir       = plots_dir,
                plot_format     = plot_format,
            )

    # ECDF plots: one global + one per donor
    if "ecdf" in plots_list:
        # Global events
        plot.plot_ecdf_events(
            ecdf_dict       = ecdf_dict,
            filament_name   = filament_name,
            outdir          = plots_dir,
            donor           = None,
            n_hours         = n_hours,
            plot_format     = plot_format,
        )

        # Per-donor events
        for donor in donors_names:
            plot.plot_ecdf_events(
                ecdf_dict       = ecdf_dict,
                filament_name   = filament_name,
                outdir          = plots_dir,
                donor           = donor,
                n_hours         = n_hours,
                plot_format     = plot_format,
            )


def main(
    simu_dir    : str,
    plot_format : str = "png",
    log_scale   : bool = True,
    verbose     : bool = True
) -> None:
    """
    Aggregate individual trajectories and statistics from a simulation run.

    Args:
        simu_dir: Path to simulation directory
        plot_format: Output format for plots (png, pdf, svg)
        log_scale: Use log scale for contact heatmaps
        plots_list: List of plots to generate
        verbose: Print progress information
    """
    uid: int = int(os.path.basename(simu_dir))
    start_time = time.time()

    print(f"[AGG] :: [START] : {uid} Running aggregation", flush=True)

    meta = _load_metadata(simu_dir, verbose=verbose)

    cells_list = meta["cells_list"]

    (aggr_dlc_dict,
     aggr_n_bp_homologous_dict,
     aggr_n_bp_associated,
     aggr_n_bp_heterologous,
     aggr_bins_contacts,
     aggr_bins_contacts_dloops_only,
     aggr_4c_profiles,
     aggr_4c_cis_ratio,
     df_stats,
     dloops_sizes,
     dloops_period,
     dloops_bins,
     df_dloops,
     ecdf_dict,
     ) = _process_cells(cells_list, meta)

    _save_and_plot(
        meta        =   meta,
        totals      =   (
            aggr_dlc_dict,
            aggr_n_bp_homologous_dict,
            aggr_n_bp_associated,
            aggr_n_bp_heterologous,
            aggr_bins_contacts,
            aggr_bins_contacts_dloops_only,
            aggr_4c_profiles,
            aggr_4c_cis_ratio,
            df_stats,
            dloops_sizes,
            dloops_period,
            dloops_bins,
            df_dloops,
            ecdf_dict,
        ),
        plot_format = plot_format,
        plots_list  = meta["plots_list"],
        log_scale   = log_scale,
        verbose     = verbose
    )

    elapsed = time.time() - start_time
    print(f"[AGG] :: [DONE ] : {uid} Aggregation completed in {elapsed:.2f} s", flush=True)