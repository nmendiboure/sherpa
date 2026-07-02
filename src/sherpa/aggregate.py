"""
Aggregate the individual trajectories and statistics of a simulation run.
Single-core optimized version (MPI removed).
"""

import json
import os
import re
import time
from os.path import join

import numpy as np
import pandas as pd
import yaml

import sherpa.plot as plot
import sherpa.utils as utils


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


def _parse_donor_ratios(raw, donor_names: list[str]):
    """Parse the optional `plots.aggr.donor_ratios` config into ordered
    (numerator, denominator) donor-name pairs.

    Each entry is a "NUM/DENOM" string naming two donors, e.g. "CAN1/LYS2" or
    "LYS2/L200". The orientation is honoured verbatim (NUM stays on top), so the
    aggregate step no longer auto-picks the higher-mean donor as the numerator.
    Several entries may be given to emit several ratio figures. Matching is
    case-insensitive but the canonical donor_names spelling is preserved for
    labels and filenames.

    Returns None when nothing is configured, in which case callers fall back to
    the legacy behaviour (every donor pair, higher-mean donor auto-numerator).
    """
    if not raw:
        return None
    if isinstance(raw, str):
        raw = [raw]

    lookup = {d.lower(): d for d in donor_names}
    pairs: list[tuple[str, str]] = []
    for entry in raw:
        parts = [p.strip() for p in str(entry).split("/")]
        if len(parts) != 2 or not all(parts):
            raise ValueError(
                f"Invalid donor_ratios entry {entry!r}: expected 'NUM/DENOM' "
                f"with exactly two donor names separated by '/'."
            )
        resolved = []
        for name in parts:
            canonical = lookup.get(name.lower())
            if canonical is None:
                raise ValueError(
                    f"Unknown donor {name!r} in donor_ratios entry {entry!r}. "
                    f"Available donors: {', '.join(donor_names)}."
                )
            resolved.append(canonical)
        num, den = resolved
        if num == den:
            raise ValueError(
                f"donor_ratios entry {entry!r} has identical numerator and "
                f"denominator ({num})."
            )
        pairs.append((num, den))
    return pairs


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
        donor_names    = [d["name"] for d in data["donors"]]
        timepoints      = data["parameters"]["n_timepoints"]
        n_hours         = data["parameters"]["n_hours"]
        cis_window      = data["parameters"]["cis_window"]
        capture_every   = data["parameters"]["capture_every"]
        filament_name   = data_fil["name"]
        filament_size   = len(data_fil["sequence"])
        n_donors        = len(donor_names)

        # aggregate params
        data_aggr           = data["plots"]["aggr"]
        crosslinkers        = data_aggr.get("crosslinkers", [500])
        dlc_smoothing       = data_aggr.get("dlc_smoothing", None)
        step_4c_hour        = data_aggr.get("step_4c_hour", [2, 4, 6])
        step_4c_smoothing   = data_aggr.get("step_4c_smoothing", 3)
        convolution_4c      = data_aggr.get("convolution_4c", 5)
        bin_size_4c         = data_aggr.get("bin_size_4c", 1_000)
        plots_list          = data_aggr.get("list", [])
        donor_ratios        = _parse_donor_ratios(
            data_aggr.get("donor_ratios", None), donor_names
        )


    # ensure the original DLC is included as "crosslinker=1" for reference
    if 1 not in crosslinkers:
        crosslinkers = [1] + crosslinkers

    # load bin info
    if not os.path.exists(join(simu_dir, "bins_meta.yaml")):
        raise FileNotFoundError(f"Bins metadata file not found in {simu_dir}.")
    with open(join(simu_dir, "bins_meta.yaml"), "r", encoding="utf-8") as f:
        bins_meta       = yaml.safe_load(f)
        bin_size        = bins_meta["bin_size"]
        bins_names      = bins_meta["bins_names"]
        n_bins          = len(bins_names)
        dsb_bin_id      = bins_meta["dsb_bin_id"]
        cis_bins_ids    = bins_meta["cis_bins_id"]
        donors_bins     = {d: bins_meta[f"donor_{d}_bins"] for d in donor_names}


    # Discover available cells
    pattern         = re.compile(r"cell_(\d+)")
    all_traj_files  = os.listdir(trajs_dir)
    cells_list      = sorted([int(m.group(1)) for f in all_traj_files if (m := pattern.search(f))])
    n_cells         = len(cells_list)

    if verbose:
        print("[AGG] :: [INFO ] : Importing the individual trajectories", flush=True)
        print(f"[AGG] :: [INFO ] : Found {n_cells} trajectories", flush=True)

    return {
        "bins_names"                : bins_names,
        "bin_size"                  : bin_size,
        "bin_size_4c"               : bin_size_4c,
        "capture_every"             : capture_every,
        "cells_list"                : cells_list,
        "cis_bins_ids"              : cis_bins_ids,
        "cis_window"                : cis_window,
        "convolution_4c"            : convolution_4c,
        "crosslinkers"              : crosslinkers,
        "dlc_smoothing"             : dlc_smoothing,
        "donor_names"              : donor_names,
        "donor_ratios"             : donor_ratios,
        "donors_bins"               : donors_bins,
        "dsb_bin_id"                : dsb_bin_id,
        "filament_name"             : filament_name,
        "filament_size"             : filament_size,
        "plots_dir"                 : plots_dir,
        "plots_list"                : plots_list,
        "n_bins"                    : n_bins,
        "n_cells"                   : n_cells,
        "n_hours"                   : n_hours,
        "n_donors"                  : n_donors,
        "records_dir"               : records_dir,
        "stats_dir"                 : stats_dir,
        "step_4c_smoothing"         : step_4c_smoothing,
        "step_4c_hour"              : step_4c_hour,
        "timepoints"                : timepoints,
        "trajs_dir"                 : trajs_dir,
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

    trajs_dir       = meta["trajs_dir"]
    stats_dir       = meta["stats_dir"]
    dlc_smoothing   = meta["dlc_smoothing"]
    filament_name   = meta["filament_name"]
    filament_size   = meta["filament_size"]
    n_cells         = meta["n_cells"]
    donors          = meta["donor_names"]
    timepoints      = meta["timepoints"]
    capture_every   = meta["capture_every"]
    crosslinkers    = meta["crosslinkers"]
    n_bins          = meta["n_bins"]

    # --- Aggregation arrays ---
    aggr_dlc_dict = {
        d: np.zeros((n_cells, timepoints), dtype=np.uint16)
        for d in donors
    }

    # DLE OCCUPANCY (auxiliary; NOT the calibration target): per-cell extended-
    # D-loop bp present vs t -- bounded, turns over (koff3 frees the ssDNA), so it
    # never reaches the experimental >1 levels. Trajectory / figure display only.
    aggr_dle_dict = {
        d: np.zeros((n_cells, timepoints), dtype=np.uint16)
        for d in donors
    }

    # CUMULATIVE DLE (THE calibration observable, scored in stages.py): per-donor
    # extension-EVENT counts; cumsum / n_cells -> mean extensions per cell. A COUNT,
    # may exceed 1 (SDSA turnover) so its plateau / recomb plateau = 1/f_commit.
    # Built from per-D-loop t_extension timestamps.
    aggr_dle_counts = {
        d: np.zeros(timepoints, dtype=np.float64)
        for d in donors
    }

    aggr_n_bp_homologous_dict = {
        d: np.zeros(timepoints, dtype=np.float64)
        for d in donors
    }

    aggr_n_bp_total = np.zeros(timepoints, dtype=np.float64)
    aggr_n_bp_genome_wide = np.zeros(timepoints, dtype=np.float64)

    aggr_bins_contacts = np.zeros(
        (timepoints // capture_every, n_bins),
        dtype=np.uint32
    )

    aggr_bins_contacts_dloops_only = np.zeros_like(aggr_bins_contacts)

    aggr_4c_profiles = np.zeros(
        (len(meta["step_4c_hour"]), n_bins),
        dtype=np.float64
    )

    aggr_4c_cis_ratio = np.zeros(
        (len(meta["step_4c_hour"]), n_cells),
        dtype=np.float64
    )

    # ECDF placeholders
    ecdf_dict = {
        "t_1st_association": np.zeros(timepoints),
        "t_1st_dloop": np.zeros(timepoints),
        "t_recombination": np.zeros(timepoints),
    }
    for d in donors:
        ecdf_dict[f"{d}_t_1st_association"] = np.zeros(timepoints)
        ecdf_dict[f"{d}_t_1st_dloop"] = np.zeros(timepoints)
        ecdf_dict[f"{d}_t_1st_extension"] = np.zeros(timepoints)
        ecdf_dict[f"{d}_t_recombination"] = np.zeros(timepoints)

    # -------------------------------------------------
    # Precompute 4C windows
    # -------------------------------------------------

    cis_bins_ids = meta["cis_bins_ids"]
    n_steps = aggr_bins_contacts.shape[0]
    eight_hours_arr = np.linspace(0, n_steps - 1, 9, dtype=int)
    step_4c = list(eight_hours_arr[meta["step_4c_hour"]])
    sd = meta["step_4c_smoothing"]

    step_4c_span = [
        np.arange(max(0, s - sd), min(n_steps, s + sd + 1))
        for s in step_4c
    ]

    # ---------- Summary accumulators (column-wise) ----------
    summary_keys_ref = None
    summary_cols: dict[str, list] = {}
    stats_index: list[int] = []

    # ---------- D-loop accumulators (simple lists) ----------
    dloops_rows: list[dict] = []

    # ==========================================================
    # Main loop
    # ==========================================================
    for c in cells_list:
        npz_path  = join(trajs_dir, f"{filament_name}_track_traj_cell_{c}.npz")
        json_path = join(stats_dir, f"{filament_name}_stats_cell_{c}.json")

        npz = np.load(npz_path, allow_pickle=False)
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        summary = payload.get("summary", {})
        dloops  = payload.get("dloops", {})

        # ---- trajectories / matrices ----
        bc = npz["bins_contacts"]

        for d in donors:
            aggr_dlc_dict[d][c, :] = npz[f"{d}_DLC"]
            if f"{d}_DLE" in npz:          # present for runs with the new tracker
                aggr_dle_dict[d][c, :] = npz[f"{d}_DLE"]
            aggr_n_bp_homologous_dict[d] += npz[f"{d}_n_bp_total"]

        aggr_n_bp_total   += npz["n_bp_total"]
        aggr_n_bp_genome_wide += npz["n_bp_genome_wide"]

        aggr_bins_contacts             += bc
        aggr_bins_contacts_dloops_only += npz["bins_contacts_dloops_only"]

        # ---- 4C cis ratio ----
        for i, span in enumerate(step_4c_span):
            avg = bc[span].mean(axis=0)
            tot = float(avg.sum())
            if tot > 0.0:
                aggr_4c_cis_ratio[i, c] = float(avg[cis_bins_ids].sum()) / tot
            else:
                aggr_4c_cis_ratio[i, c] = np.nan

        # ---- summary (column-wise) ----
        if summary_keys_ref is None:
            # lock schema from first cell
            summary_keys_ref = list(summary.keys())
            summary_cols = {k: [] for k in summary_keys_ref}

        for k in summary_keys_ref:
            summary_cols[k].append(summary.get(k, ""))

        stats_index.append(c)

        # ---- dloops (dict-of-dicts -> rows) ----
        # dloops keys may be strings ("8460"); values are dicts
        for _dlid, v in dloops.items():
            # robust defaults
            t_recomb = v.get("t_recombination", None)
            if t_recomb == -1:
                t_recomb = None

            # cumulative-DLE: tally this extension event under its donor
            t_ext = v.get("t_extension", -1)
            dtype = v.get("type", "H")
            if t_ext is not None and dtype in aggr_dle_counts:
                t_ext = int(t_ext)
                if 0 <= t_ext < timepoints:
                    aggr_dle_counts[dtype][t_ext] += 1.0

            dloops_rows.append({
                "cell"              : c,
                "size"              : v.get("size"),
                "period"            : v.get("period"),
                "bin"               : f"{v.get('chr')}:{v.get('bin')}",
                "donor"             : v.get("type", "H"),
                "t_creation"        : v.get("t_creation"),
                "t_recombination"   : t_recomb,
                "t_microhomology"   : v.get("t_microhomology"),
                "time_to_dloop"     : v.get("time_to_dloop"),
            })

    # ==========================================================
    # Finalization
    # ==========================================================
    df_stats = pd.DataFrame({k: summary_cols[k] for k in (summary_keys_ref or [])}, index=stats_index)
    if not df_stats.empty:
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
    df_dloops = pd.DataFrame.from_records(dloops_rows, columns=cols) if dloops_rows else pd.DataFrame(columns=cols)

    # counts -> fractions
    norm = n_cells * (filament_size / 100.0)
    aggr_frac_bp_homologous_dict = {d: aggr_n_bp_homologous_dict[d] / norm for d in donors}
    aggr_frac_bp_associated      = aggr_n_bp_total / norm
    aggr_frac_bp_heterologous    = aggr_n_bp_genome_wide / norm

    # Making the aggr crosslinked dlc profiles for each donor (after finalizing the aggregated DLC matrix)
    aggr_crosslinked_dlc_dict = {}
    print(f"[AGG] :: [INFO ] : Crosslinker densities: {crosslinkers}", flush=True)
    for d in donors:
        mat2d = aggr_dlc_dict[d]
        mat1d_cache = np.zeros((len(crosslinkers), timepoints), dtype=np.float32)
        for ii_xc, xc in enumerate(crosslinkers):
            mat1d: np.ndarray = utils.apply_crosslink(mat2d, xc, n_cells)
            if dlc_smoothing and dlc_smoothing > 1:
                kernel = np.ones(dlc_smoothing, dtype=float) / float(dlc_smoothing)
                mat1d = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=0, arr=mat1d)
            mat1d_cache[ii_xc] = mat1d

        aggr_crosslinked_dlc_dict[d] = mat1d_cache

    # DLE occupancy crosslinked exactly like DLC (same units, same crosslink).
    aggr_crosslinked_dle_dict = {}
    for d in donors:
        mat2d = aggr_dle_dict[d]
        mat1d_cache = np.zeros((len(crosslinkers), timepoints), dtype=np.float32)
        for ii_xc, xc in enumerate(crosslinkers):
            mat1d = utils.apply_crosslink(mat2d, xc, n_cells)
            if dlc_smoothing and dlc_smoothing > 1:
                kernel = np.ones(dlc_smoothing, dtype=float) / float(dlc_smoothing)
                mat1d = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), axis=0, arr=mat1d)
            mat1d_cache[ii_xc] = mat1d
        aggr_crosslinked_dle_dict[d] = mat1d_cache

    # 4C profiles on aggregated matrix
    _4c_profile(
        mat=aggr_bins_contacts,
        points=step_4c_span,
        profiles_4c=aggr_4c_profiles,
        step_4c_hours=meta["step_4c_hour"],
        convo=meta["convolution_4c"],
        current_bin_size=meta["bin_size"],
        target_bin_size=meta["bin_size_4c"],
    )

    # ECDF
    for attr in ecdf_dict.keys():
        if attr in df_stats.columns:
            times           = _normalize_vec(df_stats[attr], timepoints)
            ecdf_dict[attr] = _compute_ecdf(times, timepoints, normalize=True)

    # Cumulative DLE curve(s): mean extensions per cell vs time -- a COUNT, not an
    # ECDF, may exceed 1 (plateau / recomb = 1/f_commit). Stored with the ECDFs.
    inv_ncells = 1.0 / float(max(1, n_cells))
    for d in donors:
        ecdf_dict[f"{d}_dle_cumulative"] = np.cumsum(aggr_dle_counts[d]) * inv_ncells

    # arrays for histograms / saving
    dloops_sizes  = df_dloops["size"].to_numpy(dtype=np.uint32, copy=False) if not df_dloops.empty else np.empty(0, dtype=np.uint32)
    dloops_period = df_dloops["period"].to_numpy(dtype=np.uint32, copy=False) if not df_dloops.empty else np.empty(0, dtype=np.uint32)
    dloops_bins   = df_dloops["bin"].to_numpy(dtype="U", copy=False) if not df_dloops.empty else np.empty(0, dtype="U")

    return (
        aggr_dlc_dict,
        aggr_crosslinked_dlc_dict,
        aggr_dle_dict,
        aggr_crosslinked_dle_dict,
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
    donors_bins     = meta["donors_bins"]
    donor_names    = meta["donor_names"]
    donor_ratios    = meta.get("donor_ratios")
    bins_names      = meta["bins_names"]
    timepoints      = meta["timepoints"]
    n_hours         = meta["n_hours"]
    capture_every   = meta["capture_every"]
    n_cells         = meta["n_cells"]

    aggr_dir = join(records_dir, "aggregated")
    os.makedirs(aggr_dir, exist_ok=True)

    (aggr_dlc_dict,
     aggr_crosslinked_dlc_dict,
     aggr_dle_dict,
     aggr_crosslinked_dle_dict,
     aggr_n_bp_homologous_dict,
     aggr_n_bp_total,
     aggr_n_bp_genome_wide,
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
    for donor in donor_names:
        np.savez_compressed(
            file=join(aggr_dir, f"{filament_name}_{donor}_dlc_raw.npz"),
            arr=aggr_dlc_dict[donor]
        )
        # DLE occupancy (new observable): raw per-cell matrix + crosslinked.
        np.savez_compressed(
            file=join(aggr_dir, f"{filament_name}_{donor}_dle_occ_raw.npz"),
            arr=aggr_dle_dict[donor]
        )
        np.savez_compressed(
            join(aggr_dir, f"{filament_name}_{donor}_dle_occ_crosslinked_aggr.npz"),
            **{f"arr{xc}": aggr_crosslinked_dle_dict[donor][ii_xc]
               for ii_xc, xc in enumerate(crosslinkers)}
        )

    np.savez_compressed(
        join(aggr_dir, f"{filament_name}_frac_bp_aggr.npz"),
        **{f"frac_bp_{d}": aggr_n_bp_homologous_dict[d] for d in donor_names},
        frac_bp_associated=aggr_n_bp_total,
        frac_bp_heterologous=aggr_n_bp_genome_wide,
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

        for donor in donor_names:
            mat2d = aggr_crosslinked_dlc_dict[donor]
            for ii_xc, xc in enumerate(crosslinkers):
                mat1d = mat2d[ii_xc]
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
                **{f"arr{xc}": mat2d[ii_xc] for ii_xc, xc in enumerate(crosslinkers)}
            )

    # DLE cumulative plots (mean extensions per cell, unbounded)
    if "dle_aggregated" in plots_list:
        if verbose:
            print(f"[AGG] :: [INFO ] : Plotting population-level cumulative DLE", flush=True)
        for donor in donor_names:
            curve = ecdf_dict.get(f"{donor}_dle_cumulative")
            if curve is None:
                continue
            plot.plot_aggregated_dle(
                arr             = curve,
                donor           = donor,
                filament_name   = filament_name,
                n_cells         = n_cells,
                n_hours         = n_hours,
                outdir          = plots_dir,
                plot_format     = plot_format,
            )

    # ECDF plots: one global + one per donor
    if "ecdf" in plots_list:
        # Global events
        plot.plot_ecdf_events(
            ecdf_dict=ecdf_dict,
            filament_name=filament_name,
            outdir=plots_dir,
            donor=None,
            n_hours=n_hours,
            plot_format=plot_format,
        )

        # Per-donor events
        for donor in donor_names:
            plot.plot_ecdf_events(
                ecdf_dict=ecdf_dict,
                filament_name=filament_name,
                outdir=plots_dir,
                donor=donor,
                n_hours=n_hours,
                plot_format=plot_format,
            )

    # Inter-donor ratio curves (DLC and DLE), produced whenever more than one
    # donor is present. When the YAML supplies `plots.aggr.donor_ratios`, those
    # NUM/DENOM pairs are honoured verbatim (fixed orientation, one figure per
    # entry -- several allowed), so the numerator is chosen by the user rather
    # than auto-picked. Otherwise we fall back to the legacy behaviour: every
    # donor pair (C(N, 2)), with the higher-mean donor auto-placed on top. DLC
    # uses the raw per-cell occupancy (crosslinker == 1); DLE uses the
    # cumulative-extension curve.
    if len(donor_names) > 1:
        if donor_ratios:
            ratio_pairs = donor_ratios
            auto_orient = False
        else:
            ratio_pairs = [
                (donor_names[i], donor_names[j])
                for i in range(len(donor_names))
                for j in range(i + 1, len(donor_names))
            ]
            auto_orient = True

        if verbose:
            mode = "auto-oriented" if auto_orient else "config-oriented"
            print(f"[AGG] :: [INFO ] : Plotting inter-donor DLC/DLE ratios "
                  f"({len(ratio_pairs)} pair(s), {mode})", flush=True)

        xc1_idx = list(crosslinkers).index(1) if 1 in list(crosslinkers) else 0
        for d1, d2 in ratio_pairs:
            ratio_sources = {
                "DLC": (aggr_crosslinked_dlc_dict[d1][xc1_idx],
                        aggr_crosslinked_dlc_dict[d2][xc1_idx]),
                "DLE": (ecdf_dict.get(f"{d1}_dle_cumulative"),
                        ecdf_dict.get(f"{d2}_dle_cumulative")),
            }
            for agg_type, (arr1, arr2) in ratio_sources.items():
                if arr1 is None or arr2 is None:
                    continue
                plot.plot_inter_donors_ratio(
                    arr1=arr1,
                    arr2=arr2,
                    donor1=d1,
                    donor2=d2,
                    agg_type=agg_type,
                    auto_orient=auto_orient,
                    filament_name=filament_name,
                    n_hours=n_hours,
                    n_cells=n_cells,
                    outdir=plots_dir,
                    plot_format=plot_format,
                )

    # Fraction of bp plots aggregated
    for d in donor_names:
        # Homologous only
        plot.plot_aggregated_frac_bp(
            mat=aggr_n_bp_homologous_dict[d], attr=f"frac_bp_{d}", filament_name=filament_name,
            filament_size=filament_size, n_hours=n_hours, outdir=plots_dir, plot_format=plot_format,
        )

        # Homologous on donor + heterologous on log scale
        plot.plot_aggr_log10_hom_het_frag_bp(
            hom_arr=aggr_n_bp_homologous_dict[d], het_arr=aggr_n_bp_genome_wide, filament_name=filament_name,
            filament_size=filament_size, donor_name=d, n_hours=n_hours, outdir=plots_dir, plot_format=plot_format,
        )

    plot.plot_aggregated_frac_bp(
        mat=aggr_n_bp_total, attr="frac_bp_total", filament_name=filament_name,
        filament_size=filament_size, n_hours=n_hours, outdir=plots_dir, plot_format=plot_format,
    )

    plot.plot_aggregated_frac_bp(
        mat=aggr_n_bp_genome_wide, attr="frac_bp_genome_wide", filament_name=filament_name,
        filament_size=filament_size, n_hours=n_hours, outdir=plots_dir, plot_format=plot_format,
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
    plot.plot_period_histogram(
        mat=dloops_period, unit="minutes", filament_name=filament_name, n_cells=n_cells,
        plots_dir=plots_dir, n_timepoints=timepoints, n_hours=n_hours, plot_format=plot_format
    )

    plot.plot_size_histograms(
        sizes=dloops_sizes, bins=dloops_bins, unit="bp", filament_name=filament_name,
        donor_bins=donors_bins, donor_names=donor_names,
        n_cells=n_cells, plots_dir=plots_dir, plot_format=plot_format
    )

    plot.plot_bins_histogram(
        mat=dloops_bins, unit="bp", filament_name=filament_name,
        n_cells=n_cells, plots_dir=plots_dir, plot_format=plot_format
    )

    plot.plot_bins_grouped_histogram(
        mat=dloops_bins, unit="bp", filament_name=filament_name, n_cells=n_cells,
        donors_bins=donors_bins , plots_dir=plots_dir, plot_format=plot_format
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
    uid: str = str(os.path.basename(simu_dir))
    start_time = time.time()

    print(f"[AGG] :: [START] : {uid} Running aggregation", flush=True)

    meta = _load_metadata(simu_dir, verbose=verbose)

    cells_list = meta["cells_list"]

    processed_data = _process_cells(cells_list, meta)

    _save_and_plot(
        meta        = meta,
        totals      = processed_data,
        plot_format = plot_format,
        plots_list  = meta["plots_list"],
        log_scale   = log_scale,
        verbose     = verbose
    )

    elapsed = time.time() - start_time
    print(f"[AGG] :: [DONE ] : {uid} Aggregation completed in {elapsed:.2f} s", flush=True)