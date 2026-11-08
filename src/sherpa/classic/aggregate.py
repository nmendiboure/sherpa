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

import sherpa.classic.position as position
import sherpa.classic.utils as utils
import sherpa.common.aggr as aggr
from sherpa.common.aggr import _4c_profile, _compute_ecdf, _parse_donor_ratios, multi_invasions  # noqa: F401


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
        plots_list          = data_aggr.get("list") or []     # a fully commented list is YAML null
        donor_ratios        = _parse_donor_ratios(
            data_aggr.get("donor_ratios", None), donor_names
        )
        # position (Lee 2016): competition reference and measured viabilities
        position_reference  = data_aggr.get("position_reference", None)
        donors_measured     = {d["name"]: float(d["viability"]) for d in data["donors"] if "viability" in d}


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
        if "intra_bins_id" not in bins_meta:
            raise KeyError(
                f"{simu_dir}/bins_meta.yaml has no 'intra_bins_id': this archive predates "
                "the intra/inter refactor and its 'cis_bins_id' is a +/-50 kb window, "
                "not the broken chromosome. Re-run rather than re-aggregate."
            )
        intra_bins_ids  = bins_meta["intra_bins_id"]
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
        "intra_bins_ids"            : intra_bins_ids,
        "convolution_4c"            : convolution_4c,
        "crosslinkers"              : crosslinkers,
        "dlc_smoothing"             : dlc_smoothing,
        "donor_names"              : donor_names,
        "donor_ratios"             : donor_ratios,
        "donors_bins"               : donors_bins,
        "donors_measured"           : donors_measured,
        "dsb_bin_id"                : dsb_bin_id,
        "filament_name"             : filament_name,
        "filament_size"             : filament_size,
        "plots_dir"                 : plots_dir,
        "plots_list"                : plots_list,
        "n_bins"                    : n_bins,
        "n_cells"                   : n_cells,
        "n_hours"                   : n_hours,
        "n_donors"                  : n_donors,
        "position_reference"        : position_reference,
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

    aggr_4c_intra_ratio = np.zeros(
        (len(meta["step_4c_hour"]), n_cells),
        dtype=np.float64
    )

    # ECDF placeholders
    # {d}_t_recombination is the first extension on donor d: its ECDF is the
    # DLE, the fraction of broken molecules extended on d (Piazza 2019).
    ecdf_dict = {
        "t_1st_association": np.zeros(timepoints),
        "t_1st_dloop": np.zeros(timepoints),
        "t_recombination": np.zeros(timepoints),
        "t_stop": np.zeros(timepoints),
    }
    for d in donors:
        ecdf_dict[f"{d}_t_1st_association"] = np.zeros(timepoints)
        ecdf_dict[f"{d}_t_1st_dloop"] = np.zeros(timepoints)
        ecdf_dict[f"{d}_t_recombination"] = np.zeros(timepoints)

    # -------------------------------------------------
    # Precompute 4C windows
    # -------------------------------------------------

    intra_bins_ids = meta["intra_bins_ids"]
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

    # ---------- D-loop accumulators (columnar: one array per cell, concatenated
    # once in Finalization -- avoids millions of per-event Python dict/row
    # allocations on dloop-heavy sims) ----------
    _dloop_cols = ("size", "period", "chr", "bin", "type",
                   "t_creation", "t_recombination", "t_microhomology", "time_to_dloop")
    dloops_parts: dict[str, list] = {k: [] for k in _dloop_cols}
    dloops_cell_parts: list = []

    # ==========================================================
    # Main loop
    # ==========================================================
    for c in cells_list:
        npz_path    = join(trajs_dir, f"{filament_name}_track_traj_cell_{c}.npz")
        json_path   = join(stats_dir, f"{filament_name}_stats_cell_{c}.json")
        dloops_path = join(stats_dir, f"{filament_name}_dloops_cell_{c}.npz")

        npz = np.load(npz_path, allow_pickle=False)
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        summary = payload.get("summary", {})

        # ---- trajectories / matrices ----
        bc = npz["bins_contacts"]

        for d in donors:
            aggr_dlc_dict[d][c, :] = npz[f"{d}_DLC"]
            aggr_n_bp_homologous_dict[d] += npz[f"{d}_n_bp_total"]

        aggr_n_bp_total   += npz["n_bp_total"]
        aggr_n_bp_genome_wide += npz["n_bp_genome_wide"]

        aggr_bins_contacts             += bc
        aggr_bins_contacts_dloops_only += npz["bins_contacts_dloops_only"]

        # ---- 4C intra ratio ----
        for i, span in enumerate(step_4c_span):
            avg = bc[span].mean(axis=0)
            tot = float(avg.sum())
            if tot > 0.0:
                aggr_4c_intra_ratio[i, c] = float(avg[intra_bins_ids].sum()) / tot
            else:
                aggr_4c_intra_ratio[i, c] = np.nan

        # ---- summary (column-wise) ----
        if summary_keys_ref is None:
            # lock schema from first cell
            summary_keys_ref = list(summary.keys())
            summary_cols = {k: [] for k in summary_keys_ref}

        for k in summary_keys_ref:
            summary_cols[k].append(summary.get(k, ""))

        stats_index.append(c)

        # ---- dloops (columnar per-cell npz -> append this cell's arrays) ----
        with np.load(dloops_path) as dz:
            n_dl = dz["size"].shape[0]
            if n_dl:
                dloops_cell_parts.append(np.full(n_dl, c, dtype=np.int32))
                for k in _dloop_cols:
                    dloops_parts[k].append(dz[k])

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
    if dloops_cell_parts:
        dloops_cell_arr = np.concatenate(dloops_cell_parts)
        size_arr    = np.concatenate(dloops_parts["size"])
        period_arr  = np.concatenate(dloops_parts["period"])
        chr_arr     = np.concatenate(dloops_parts["chr"])
        bin_arr     = np.concatenate(dloops_parts["bin"])
        donor_arr   = np.concatenate(dloops_parts["type"])
        tcreat_arr  = np.concatenate(dloops_parts["t_creation"])
        trecomb_arr = np.concatenate(dloops_parts["t_recombination"])
        tmicro_arr  = np.concatenate(dloops_parts["t_microhomology"])
        ttodl_arr   = np.concatenate(dloops_parts["time_to_dloop"])

        # "chr:bin" key as a categorical: some sims carry tens of millions of
        # D-loop rows but only a few thousand distinct bins, so the strings are
        # built once per bin (not per row) and counting / masking downstream
        # works on integer codes. The TSV text is unchanged.
        bin_key = (chr_arr.astype(np.int64) << 32) | bin_arr.astype(np.int64)
        uniq_keys, bin_codes = np.unique(bin_key, return_inverse=True)
        bin_cat = pd.Categorical.from_codes(
            bin_codes.astype(np.int32),
            categories=[f"{k >> 32}:{k & 0xFFFFFFFF}" for k in uniq_keys.tolist()],
        )
        # -1 sentinel ("never recombined") -> missing. The legacy list of ints and
        # None became float64 (written "123.0"), or int64 when nothing was missing.
        never = trecomb_arr == -1
        trecomb_col = np.where(never, np.nan, trecomb_arr) if never.any() else trecomb_arr.astype(np.int64)

        df_dloops = pd.DataFrame({
            "cell"              : dloops_cell_arr,
            "size"              : size_arr,
            "period"            : period_arr,
            "bin"               : bin_cat,
            "donor"             : donor_arr.tolist(),
            "t_creation"        : tcreat_arr,
            "t_recombination"   : trecomb_col,
            "t_microhomology"   : tmicro_arr,
            "time_to_dloop"     : ttodl_arr,
        })[cols]
    else:
        df_dloops = pd.DataFrame(columns=cols)

    # counts -> fractions
    norm = n_cells * (filament_size / 100.0)
    aggr_frac_bp_homologous_dict = {d: aggr_n_bp_homologous_dict[d] / norm for d in donors}
    aggr_frac_bp_associated      = aggr_n_bp_total / norm
    aggr_frac_bp_heterologous    = aggr_n_bp_genome_wide / norm

    # Making the aggr crosslinked dlc profiles for each donor (after finalizing the aggregated DLC matrix)
    aggr_crosslinked_dlc_dict = {}
    print(f"[AGG] :: [INFO ] : Crosslinker densities: {crosslinkers}", flush=True)
    for d in donors:
        mat1d_cache = utils.apply_crosslinks(aggr_dlc_dict[d], crosslinkers, n_cells)
        if dlc_smoothing and dlc_smoothing > 1:
            kernel = np.ones(dlc_smoothing, dtype=float) / float(dlc_smoothing)
            for ii_xc in range(len(crosslinkers)):
                mat1d_cache[ii_xc] = np.convolve(mat1d_cache[ii_xc], kernel, mode="same")

        aggr_crosslinked_dlc_dict[d] = mat1d_cache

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

    # arrays for histograms / saving
    dloops_sizes  = df_dloops["size"].to_numpy(dtype=np.uint32, copy=False) if not df_dloops.empty else np.empty(0, dtype=np.uint32)
    dloops_period = df_dloops["period"].to_numpy(dtype=np.uint32, copy=False) if not df_dloops.empty else np.empty(0, dtype=np.uint32)
    dloops_bins   = df_dloops["bin"] if not df_dloops.empty else pd.Series([], dtype=object)

    return aggr.Totals(
        aggr_dlc_dict,
        aggr_crosslinked_dlc_dict,
        aggr_frac_bp_homologous_dict,
        aggr_frac_bp_associated,
        aggr_frac_bp_heterologous,
        aggr_bins_contacts,
        aggr_bins_contacts_dloops_only,
        aggr_4c_profiles,
        aggr_4c_intra_ratio,
        df_stats,
        dloops_sizes,
        dloops_period,
        dloops_bins,
        df_dloops,
        ecdf_dict,
    )


def _save_and_plot(meta, totals, plots_list, plot_format, log_scale, verbose):
    """Save aggregated data and generate plots, same code as the reduced model."""
    aggr.save_totals(meta, totals)
    if not plots_list:
        return
    aggr.plot_totals(meta, totals, plots_list, plot_format, log_scale, verbose)

    # Donor position against Hi-C contact (Lee 2016 figures and tables):
    # one key per figure (position_contact, position_reference, ...).
    position_plots = [k for k in plots_list if k in position.PLOTS]
    if position_plots:
        position.run(
            meta=meta,
            ecdf_dict=totals.ecdf_dict,
            kmerus_path=meta.get("kmerus_path"),
            aggr_dir=join(meta["records_dir"], "aggregated"),
            plot_format=plot_format,
            plots=position_plots,
            verbose=verbose,
        )


def main(
    simu_dir    : str,
    plot_format : str = "png",
    log_scale   : bool = True,
    verbose     : bool = True,
    kmerus_path : str | None = None,
) -> None:
    """
    Aggregate individual trajectories and statistics from a simulation run.

    Args:
        simu_dir: Path to simulation directory
        plot_format: Output format for plots (png, pdf, svg)
        log_scale: Use log scale for contact heatmaps
        plots_list: List of plots to generate
        verbose: Print progress information
        kmerus_path: kmerus the simulation ran on; only the 'position' plot reads it (its Hi-C)
    """
    uid: str = str(os.path.basename(simu_dir))
    start_time = time.time()

    print(f"[AGG] :: [START] : {uid} Running aggregation", flush=True)

    meta = _load_metadata(simu_dir, verbose=verbose)
    meta["kmerus_path"] = kmerus_path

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