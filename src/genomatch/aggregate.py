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
from numpy import uint32, uint16, float64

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
    stats_dir   = join(records_dir, "statistics")
    plots_dir   = join(simu_dir, "plots")

    if not os.path.exists(records_dir):
        raise FileNotFoundError(f"Records directory {records_dir} not found.")
    if not os.path.exists(trajs_dir):
        raise FileNotFoundError(f"Trajectories directory {trajs_dir} not found.")
    if not os.path.exists(stats_dir):
        raise FileNotFoundError(f"Statistics directory {stats_dir} not found.")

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

    with open(join(stats_dir, f"{filament_name}_summary_attributes.yaml"), "r", encoding="utf-8") as f:
        summary_attributes = yaml.safe_load(f)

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
        "stats_dir"             : stats_dir,
        "step_4c_sd"            : step_4c_sd,
        "step_4c_hour"          : step_4c_hour,
        "summary_attributes"    : summary_attributes,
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

def _init_buffers(
        donors              : list[str],
        timepoints          : int,
        capture_every       : int,
        n_bins              : int,
        n_cells             : int,
        n_4c_points         : int,
        summary_attributes  : list[str]
):
    """
    Allocate accumulators for aggregation.
    """

    aggr_dlc_dict                   = {f"{d}": np.zeros((n_cells, timepoints), dtype=uint16) for d in donors}
    aggr_n_bp_homologous_dict       = {f"{d}": np.zeros(timepoints, dtype=float64) for d in donors}
    aggr_n_bp_associated            = np.zeros(timepoints, dtype=float64)
    aggr_n_bp_heterologous          = np.zeros(timepoints, dtype=float64)
    aggr_bins_contacts              = np.zeros((timepoints // capture_every, n_bins), dtype=uint32)
    aggr_bins_contacts_dloops_only  = np.zeros((timepoints // capture_every, n_bins), dtype=uint32)
    aggr_4c_profiles                = np.zeros((n_4c_points, n_bins), dtype=np.float64)
    aggr_4c_cis_ratio               = np.zeros((n_4c_points, n_cells), dtype=np.float64)

    df_stats                        = pd.DataFrame(columns=summary_attributes)

    # D-loops arrays with a conservative initial buffer
    dloops_buffer                   = max(1, (timepoints // capture_every) * max(1, n_cells))
    dloop_idx                       = 0
    dloops_sizes                    = np.zeros(dloops_buffer, dtype=uint32)
    dloops_period                   = np.zeros(dloops_buffer, dtype=uint32)
    dloops_bins                     = np.zeros(dloops_buffer, dtype="<U12")

    df_dloops                       = pd.DataFrame(
        columns=["cell", "size", "period", "bin", "t_creation", "t_recombination", "donor"]
    )

    # Empirical Cumulative Distribution Functions (ECDFs) placeholders
    ecdf_dict                       = {
        "t_1st_association"                 : np.zeros(timepoints, dtype=np.float64),
        "t_1st_dloop"                       : np.zeros(timepoints, dtype=np.float64),
        "t_recombination"                   : np.zeros(timepoints, dtype=np.float64),
    }
    for d in donors:
        ecdf_dict[f"{d}_t_1st_association"] = np.zeros(timepoints, dtype=np.float64)
        ecdf_dict[f"{d}_t_1st_dloop"]       = np.zeros(timepoints, dtype=np.float64)
        ecdf_dict[f"{d}_t_recombination"]   = np.zeros(timepoints, dtype=np.float64)


    return (aggr_dlc_dict,
            aggr_n_bp_homologous_dict,
            aggr_n_bp_associated,
            aggr_n_bp_heterologous,
            aggr_bins_contacts,
            aggr_bins_contacts_dloops_only,
            aggr_4c_profiles,
            aggr_4c_cis_ratio,
            df_stats,
            dloops_buffer,
            dloop_idx,
            dloops_sizes,
            dloops_period,
            dloops_bins,
            df_dloops,
            ecdf_dict
            )


def _process_cells(cells_list, meta, buffers):
    """
    Process all cells and accumulate results into buffers.
    """
    (aggr_dlc_dict,
     aggr_n_bp_homologous_dict,
     aggr_n_bp_associated,
     aggr_n_bp_heterologous,
     aggr_bins_contacts,
     aggr_bins_contacts_dloops_only,
     aggr_4c_profiles,
     aggr_4c_cis_ratio,
     df_stats,
     dloops_buffer,
     dloop_idx,
     dloops_sizes,
     dloops_period,
     dloops_bins,
     df_dloops,
     ecdf_dict,
     ) = buffers

    # NOTE : df_stats and df_dloops will be overwritten at the end

    trajs_dir       = meta["trajs_dir"]
    stats_dir       = meta["stats_dir"]
    donors_names    = meta["donors_names"]
    filament_name   = meta["filament_name"]
    filament_size   = meta["filament_size"]
    n_cells         = meta["n_cells"]
    timepoints      = meta["timepoints"]

    # Accumulators for DataFrames (much faster than df.loc[...] in a loop)
    stats_rows  : list[dict] = []
    stats_index : list[int] = []
    dloops_rows : list[dict] = []

    # Optional: faster YAML loader if available
    try:
        Loader = yaml.CSafeLoader
    except AttributeError:
        Loader = yaml.SafeLoader


    # ---------- 4C profiles & Cis / Trans Pre-compute parameters ----------
    cis_bins_ids        = meta["cis_bins_ids"]
    n_steps             = aggr_bins_contacts.shape[0]
    eight_hours_arr     = np.linspace(0, n_steps - 1, 9, dtype=int)
    step_4c             = list(eight_hours_arr[meta["step_4c_hour"]])
    sd_step_4c          = meta["step_4c_sd"]
    step_4c_span = [
        list(range(max(0, s - sd_step_4c), min(n_steps, s + sd_step_4c + 1)))
        for s in step_4c
    ]

    for c in cells_list:
        # ---------- Load trajectories ----------
        npz_traj_path                       = join(trajs_dir, f"{filament_name}_track_traj_cell_{c}.npz")
        npz_traj                            = np.load(npz_traj_path, allow_pickle=False)

        # DLC + bp occupancies
        for d in donors_names:
            dlc                             = npz_traj[f"{d}_DLC"]
            aggr_dlc_dict[d][c, :]          = dlc
            aggr_n_bp_homologous_dict[d]    += npz_traj[f"{d}_n_bp_associated"]

        aggr_n_bp_associated                += npz_traj["n_bp_associated"]
        aggr_n_bp_heterologous              += npz_traj["n_bp_heterologous"]
        aggr_bins_contacts                  += npz_traj["bins_contacts"]
        aggr_bins_contacts_dloops_only      += npz_traj["bins_contacts_dloops_only"]

        for ii_span, span in enumerate(step_4c_span):
            avg_tot_h                       = npz_traj["bins_contacts"][span, :].mean(axis=0)
            n_tot_h                         = avg_tot_h.sum()
            n_cis_h                         = avg_tot_h[cis_bins_ids].sum()
            rate_cis_h                      = n_cis_h / n_tot_h if n_tot_h > 0 else np.nan
            aggr_4c_cis_ratio[ii_span, c]   = rate_cis_h

        # ---------- Load summary stats ----------
        yaml_stats_path = join(stats_dir, f"{filament_name}_summary_cell_{c}.yaml")
        with open(yaml_stats_path, "r", encoding="utf-8") as f:
            stats_data = yaml.load(f, Loader=Loader)

        stats_rows.append(stats_data)
        stats_index.append(c)

        # ---------- Load D-loops specs ----------
        dloops_specs_path = join(stats_dir, f"{filament_name}_dloops_specs_cell_{c}.yaml")
        with open(dloops_specs_path, "r", encoding="utf-8") as f:
            dloop_data: dict = yaml.load(f, Loader=Loader)

        if dloop_data:
            for _, v in dloop_data.items():
                s           = v["size"]
                p           = v["period"]
                t0          = v["t_creation"]
                b           = f"{v['chr']}:{v['bin']}"
                don         = v["type"]
                m           = v["t_microhomology"]
                time2dloop  = v["time_to_dloop"]
                t_recomb    = v.get("t_recombination")
                if t_recomb == -1:
                    t_recomb = None

                dloops_rows.append({
                    "cell"              : c,
                    "size"              : s,
                    "period"            : p,
                    "bin"               : b,
                    "t_creation"        : t0,
                    "t_recombination"   : t_recomb,
                    "t_microhomology"   : m,
                    "time_to_dloop"     : time2dloop,
                    "donor"             : don,
                })

                # Grow buffers if needed (amortized, rarely triggered)
                if dloop_idx >= dloops_buffer:
                    new_buffer                  = int(dloops_buffer * 1.5)
                    tmp_sizes                   = np.empty(new_buffer, dtype=dloops_sizes.dtype)
                    tmp_period                  = np.empty(new_buffer, dtype=dloops_period.dtype)
                    tmp_bins                    = np.empty(new_buffer, dtype=dloops_bins.dtype)
                    tmp_sizes[:dloops_buffer]   = dloops_sizes
                    tmp_period[:dloops_buffer]  = dloops_period
                    tmp_bins[:dloops_buffer]    = dloops_bins
                    dloops_sizes                = tmp_sizes
                    dloops_period               = tmp_period
                    dloops_bins                 = tmp_bins
                    dloops_buffer               = new_buffer

                dloops_sizes[dloop_idx]  = s
                dloops_period[dloop_idx] = p if p > 0 else timepoints - t0 + 1
                dloops_bins[dloop_idx]   = b
                dloop_idx                += 1

    # ---------- Build DataFrames once ----------
    if stats_rows:
        df_stats = pd.DataFrame.from_records(stats_rows, index=stats_index)
        # ensure sorted by cell index
        df_stats.sort_index(inplace=True)

    cols = [
        "cell",
        "size",
        "period",
        "bin",
        "donor",
        "t_creation",
        "t_recombination",
        "t_microhomology",
        "time_to_dloop"
    ]

    if dloops_rows:
        df_dloops = pd.DataFrame.from_records(dloops_rows,columns=cols,)
    else:
        df_dloops = pd.DataFrame(columns=cols)

    # ---------- Trim D-loops buffers ----------
    dloops_bins   = dloops_bins[:dloop_idx]
    dloops_sizes  = dloops_sizes[:dloop_idx]
    dloops_period = dloops_period[:dloop_idx]

    # ---------- Convert counts to fractions ----------
    aggr_frac_bp_homologous_dict = {}
    norm_factor = n_cells * (filament_size / 100.0)
    for d in donors_names:
        aggr_frac_bp_homologous_dict[d] = aggr_n_bp_homologous_dict[d] / norm_factor

    aggr_frac_bp_associated   = aggr_n_bp_associated   / norm_factor
    aggr_frac_bp_heterologous = aggr_n_bp_heterologous / norm_factor

    # ---------- 4C profiles ----------
    _4c_profile(
        mat                 =   aggr_bins_contacts,
        points              =   step_4c_span,
        profiles_4c         =   aggr_4c_profiles,
        step_4c_hours       =   meta["step_4c_hour"],
        convo               =   meta["convolution_4c"],
        current_bin_size    =   meta["bin_size"],
        target_bin_size     =   meta["bin_size_4c"],
    )

    # ---------- ECDFs ----------
    for attr in ecdf_dict.keys():
        if attr in df_stats.columns:
            times           = _normalize_vec(df_stats[attr], timepoints)
            ecdf_dict[attr] = _compute_ecdf(times, timepoints, normalize=True)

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
     dloops_sizes,
     dloops_period,
     dloops_bins,
     df_stats,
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
    buffers = _init_buffers(
        donors              =   meta["donors_names"],
        timepoints          =   meta["timepoints"],
        capture_every       =   meta["capture_every"],
        n_bins              =   meta["n_bins"],
        n_cells             =   len(cells_list),
        n_4c_points         =   len(meta["step_4c_hour"]),
        summary_attributes  =   meta["summary_attributes"],
    )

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
     ) = _process_cells(cells_list, meta, buffers)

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
            dloops_sizes,
            dloops_period,
            dloops_bins,
            df_stats,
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