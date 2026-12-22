"""Aggregate the individual trajectories and statistics of a simulation run.
Runs in one process; `sherpa run` queues it on its worker pool once the last cell is back.
"""

import json
import os
import re
import time
from os.path import join

import numpy as np
import pandas as pd
import yaml

import sherpa.model.kinetics as kn
import sherpa.plots.simulation.contacts as contact_plots
import sherpa.plots.simulation.dloops as dloop_plots
import sherpa.plots.simulation.events as event_plots
import sherpa.plots.simulation.occupancy as occupancy_plots
import sherpa.plots.simulation.ratios as ratio_plots
import sherpa.records.position as position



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

    aggr_n_bp_ontarget_dict = {
        d: np.zeros(timepoints, dtype=np.float64)
        for d in donors
    }

    aggr_n_bp_total = np.zeros(timepoints, dtype=np.float64)
    aggr_n_bp_offtarget = np.zeros(timepoints, dtype=np.float64)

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
    # {d}_t_1st_dext is the first extension on donor d: its ECDF is the
    # DLE, the fraction of broken molecules extended on d (Piazza 2019).
    ecdf_dict = {
        "t_1st_association": np.zeros(timepoints),
        "t_1st_dloop": np.zeros(timepoints),
        "t_1st_dext": np.zeros(timepoints),
        "t_stop": np.zeros(timepoints),
    }
    for d in donors:
        ecdf_dict[f"{d}_t_1st_association"] = np.zeros(timepoints)
        ecdf_dict[f"{d}_t_1st_dloop"] = np.zeros(timepoints)
        ecdf_dict[f"{d}_t_1st_dext"] = np.zeros(timepoints)

    # -------------------------------------------------
    # Precompute 4C windows
    # -------------------------------------------------

    intra_bins_ids = meta["intra_bins_ids"]
    is_intra = np.isin(np.arange(n_bins), intra_bins_ids)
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
                   "t_creation", "t_dext", "t_microhomology", "time_to_dloop",
                   "tail_3p", "t_clip")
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
        for d in donors:
            aggr_dlc_dict[d][c, :] = npz[f"{d}_DLC"]
            aggr_n_bp_ontarget_dict[d] += npz[f"{d}_n_bp_total"]

        aggr_n_bp_total   += npz["n_bp_total"]
        aggr_n_bp_offtarget += npz["n_bp_offtarget"]

        # only the contacts that are not 0 are saved (tracker.nonzero); no place comes twice
        at, nt = npz["bins_contacts_at"], npz["bins_contacts_nt"]
        aggr_bins_contacts.ravel()[at] += nt
        aggr_bins_contacts_dloops_only.ravel()[npz["bins_contacts_dloops_only_at"]] += \
            npz["bins_contacts_dloops_only_nt"]

        # ---- 4C intra ratio ----
        snapshot, bin_ = np.divmod(at, n_bins)
        for i, span in enumerate(step_4c_span):
            seen = (snapshot >= span[0]) & (snapshot <= span[-1])
            tot = int(nt[seen].sum())
            intra = int(nt[seen & is_intra[bin_]].sum())
            aggr_4c_intra_ratio[i, c] = intra / tot if tot > 0 else np.nan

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
        df_stats = df_stats.sort_index()

    cols = [
        "cell",
        "size",
        "period",
        "bin",
        "donor",
        "t_creation",
        "t_dext",
        "t_microhomology",
        "time_to_dloop",
        "tail_3p",
        "t_clip",
    ]
    if dloops_cell_parts:
        dloops_cell_arr = np.concatenate(dloops_cell_parts)
        size_arr    = np.concatenate(dloops_parts["size"])
        period_arr  = np.concatenate(dloops_parts["period"])
        chr_arr     = np.concatenate(dloops_parts["chr"])
        bin_arr     = np.concatenate(dloops_parts["bin"])
        donor_arr   = np.concatenate(dloops_parts["type"])
        tcreat_arr  = np.concatenate(dloops_parts["t_creation"])
        tdext_arr   = np.concatenate(dloops_parts["t_dext"])
        tmicro_arr  = np.concatenate(dloops_parts["t_microhomology"])
        ttodl_arr   = np.concatenate(dloops_parts["time_to_dloop"])
        tail_arr    = np.concatenate(dloops_parts["tail_3p"])
        tclip_arr   = np.concatenate(dloops_parts["t_clip"])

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
        # -1 sentinel ("never extended") -> missing. The legacy list of ints and
        # None became float64 (written "123.0"), or int64 when nothing was missing.
        never = tdext_arr == -1
        tdext_col = np.where(never, np.nan, tdext_arr) if never.any() else tdext_arr.astype(np.int64)
        # Same sentinel for t_clip: -1 = never clipped (terminal, or reversed first).
        unclipped = tclip_arr == -1
        tclip_col = np.where(unclipped, np.nan, tclip_arr) if unclipped.any() else tclip_arr.astype(np.int64)

        df_dloops = pd.DataFrame({
            "cell"              : dloops_cell_arr,
            "size"              : size_arr,
            "period"            : period_arr,
            "bin"               : bin_cat,
            "donor"             : donor_arr.tolist(),
            "t_creation"        : tcreat_arr,
            "t_dext"            : tdext_col,
            "t_microhomology"   : tmicro_arr,
            "time_to_dloop"     : ttodl_arr,
            "tail_3p"           : tail_arr,
            "t_clip"            : tclip_col,
        })[cols]
    else:
        df_dloops = pd.DataFrame(columns=cols)

    # counts -> fractions
    norm = n_cells * (filament_size / 100.0)
    aggr_frac_bp_ontarget_dict = {d: aggr_n_bp_ontarget_dict[d] / norm for d in donors}
    aggr_frac_bp_associated      = aggr_n_bp_total / norm
    aggr_frac_bp_offtarget    = aggr_n_bp_offtarget / norm

    # Making the aggr crosslinked dlc profiles for each donor (after finalizing the aggregated DLC matrix)
    aggr_crosslinked_dlc_dict = {}
    print(f"[AGG] :: [INFO ] : Crosslinker densities: {crosslinkers}", flush=True)
    for d in donors:
        mat1d_cache = kn.apply_crosslinks(aggr_dlc_dict[d], crosslinkers, n_cells)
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

    return (
        aggr_dlc_dict,
        aggr_crosslinked_dlc_dict,
        aggr_frac_bp_ontarget_dict,
        aggr_frac_bp_associated,
        aggr_frac_bp_offtarget,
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


MI_CLASSES = ("ontarget", "offtarget", "mixed")


def multi_invasions(cell, t_creation, period, ontarget_flags, timepoints: int) -> dict:
    """Multi-invasions (MI): cells holding >= 2 D-loops at the same time, rebuilt from the D-loop
    records alone (no hot-loop cost). A joint lives on [t_creation, t_creation + period - 1), the
    same span the DLC curve counts it. Each MI stretch is classed by what the cell holds:
    'on-target' (every joint on a donor), 'off-target' (every joint off the donors, 'H'), 'mixed' (some
    of each).

    Returns, all integer and exact:
      n_mi, n_mi_ontarget, n_mi_offtarget, n_mi_mixed  (timepoints,) cells in MI at each step
                                                    (classes sum to n_mi)
      cells_ever_mi[_ontarget|_offtarget|_mixed]       cells that spent >= 1 step in that state
      n_episodes                                    entries into MI (1 -> 2 joints after >= 1
                                                    step below 2)
      mi_cell_steps                                 cell-steps spent in MI
      max_concurrent                                most joints one cell held at once

    A sweep over the joints' start/end events, sorted by cell then time: O(n_dloops log n_dloops)
    and no cells x steps matrix, so it scales to the tens-of-millions-of-joints sims."""
    cell = np.asarray(cell, dtype=np.int64)
    start = np.asarray(t_creation, dtype=np.int64)
    end = np.minimum(start + np.asarray(period, dtype=np.int64) - 1, timepoints)
    ontarget = np.asarray(ontarget_flags, dtype=bool)
    keep = end > start
    cell, start, end, ontarget = cell[keep], start[keep], end[keep], ontarget[keep]

    zeros = np.zeros(timepoints, dtype=np.int32)
    out = {"n_mi": zeros, **{f"n_mi_{c}": zeros for c in MI_CLASSES},
           "cells_ever_mi": 0, **{f"cells_ever_mi_{c}": 0 for c in MI_CLASSES},
           "n_episodes": 0, "mi_cell_steps": 0, "max_concurrent": int(cell.size > 0)}
    if cell.size < 2:
        return out

    # +1 at each start, -1 at each end; a joint that ends at t is gone before one that starts at t
    t = np.concatenate([start, end])
    c = np.concatenate([cell, cell])
    step = np.concatenate([np.ones(cell.size, np.int64), -np.ones(cell.size, np.int64)])
    is_ontarget = np.concatenate([ontarget, ontarget])
    order = np.lexsort((step, t, c))
    t, c, step, is_ontarget = t[order], c[order], step[order], is_ontarget[order]
    # every cell's events net to 0, so one running sum over the cell-sorted events is per-cell
    n_ontarget = np.cumsum(np.where(is_ontarget, step, 0))
    n_offtarget = np.cumsum(np.where(is_ontarget, 0, step))
    n = n_ontarget + n_offtarget

    # the state after event i holds until event i+1 of the same cell; keep the non-empty stretches
    seg = (c[:-1] == c[1:]) & (t[1:] > t[:-1])
    s0, s1, sc = t[:-1][seg], t[1:][seg], c[:-1][seg]
    sn, sh, se = n[:-1][seg], n_ontarget[:-1][seg], n_offtarget[:-1][seg]
    in_mi = sn >= 2
    klass = {"ontarget": in_mi & (se == 0), "offtarget": in_mi & (sh == 0), "mixed": in_mi & (sh > 0) & (se > 0)}

    def occupancy(mask):
        diff = (np.bincount(s0[mask], minlength=timepoints + 1)
                - np.bincount(s1[mask], minlength=timepoints + 1))
        return np.cumsum(diff)[:timepoints].astype(np.int32)

    out["n_mi"] = occupancy(in_mi)
    for k, m in klass.items():
        out[f"n_mi_{k}"] = occupancy(m)
        out[f"cells_ever_mi_{k}"] = int(np.unique(sc[m]).size)
    out["cells_ever_mi"] = int(np.unique(sc[in_mi]).size)
    # a new episode: an MI stretch not continuing one of the same cell that ended where it starts
    cont = np.zeros(in_mi.size, dtype=bool)
    cont[1:] = in_mi[:-1] & (sc[1:] == sc[:-1]) & (s0[1:] == s1[:-1])
    out["n_episodes"] = int((in_mi & ~cont).sum())
    out["mi_cell_steps"] = int((s1 - s0)[in_mi].sum())
    out["max_concurrent"] = int(n.max())
    return out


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
     aggr_n_bp_ontarget_dict,
     aggr_n_bp_total,
     aggr_n_bp_offtarget,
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
     ) = totals

    # Save dataframes. Gzipped: these are plain text and by far the largest files
    # on disk for dloop-heavy sims (a permissive l_commit/k_dloop corner can
    # produce tens of millions of D-loop rows -- hundreds of MB uncompressed).
    # compresslevel=1 keeps the extra aggregation time negligible (a few seconds
    # even on the largest observed files) while still cutting size by 2.5-3x.
    df_stats = df_stats.transpose()
    _gzip_opts = {"method": "gzip", "compresslevel": 1}
    df_stats.to_csv(
        join(aggr_dir, f"{filament_name}_summary_stats.tsv.gz"),
        sep="\t", index=True, header=True, compression=_gzip_opts,
    )
    df_dloops.to_csv(
        join(aggr_dir, f"{filament_name}_dloops.tsv.gz"),
        sep="\t", index=False, header=True, compression=_gzip_opts,
    )

    # Multi-invasions, rebuilt from the D-loop records just written (see multi_invasions)
    mi = multi_invasions(
        df_dloops["cell"].to_numpy(), df_dloops["t_creation"].to_numpy(),
        df_dloops["period"].to_numpy(), (df_dloops["donor"] != "H").to_numpy(), timepoints,
    ) if not df_dloops.empty else multi_invasions([], [], [], [], timepoints)
    np.savez_compressed(join(aggr_dir, f"{filament_name}_mi_aggr.npz"), n_cells=n_cells, **mi)

    # Save npz bundles
    for donor in donor_names:
        np.savez_compressed(
            file=join(aggr_dir, f"{filament_name}_{donor}_dlc_raw.npz"),
            arr=aggr_dlc_dict[donor]
        )

    for donor in donor_names:
        mat2d = aggr_crosslinked_dlc_dict[donor]
        np.savez_compressed(
            join(aggr_dir, f"{filament_name}_{donor}_dlc_crosslinked_aggr.npz"),
            **{f"arr{xc}": mat2d[ii_xc] for ii_xc, xc in enumerate(crosslinkers)}
        )

    np.savez_compressed(
        join(aggr_dir, f"{filament_name}_frac_bp_aggr.npz"),
        **{f"frac_bp_{d}": aggr_n_bp_ontarget_dict[d] for d in donor_names},
        frac_bp_associated=aggr_n_bp_total,
        frac_bp_offtarget=aggr_n_bp_offtarget,
    )

    np.savez_compressed(
        join(aggr_dir, f"{filament_name}_bins_aggr.npz"),
        contacts=aggr_bins_contacts,
        contacts_dloops_only=aggr_bins_contacts_dloops_only,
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
    os.makedirs(plots_dir, exist_ok=True)

    # DLC aggregated plots
    if "dlc_aggregated" in plots_list:
        if verbose:
            print(f"[AGG] :: [INFO ] : Plotting population-level DLC", flush=True)

        for donor in donor_names:
            mat2d = aggr_crosslinked_dlc_dict[donor]
            for ii_xc, xc in enumerate(crosslinkers):
                mat1d = mat2d[ii_xc]
                occupancy_plots.plot_aggregated_dlc(
                    arr             = mat1d,
                    donor           = donor,
                    filament_name   = filament_name,
                    crosslinker     = xc,
                    n_cells         = n_cells,
                    n_hours         = n_hours,
                    outdir          = plots_dir,
                    plot_format     = plot_format,
                )

    # ECDF plots: one global + one per donor
    if "ecdf" in plots_list:
        # Global events
        event_plots.plot_ecdf_events(
            ecdf_dict=ecdf_dict,
            filament_name=filament_name,
            outdir=plots_dir,
            donor=None,
            n_hours=n_hours,
            plot_format=plot_format,
        )

        # Per-donor events
        for donor in donor_names:
            event_plots.plot_ecdf_events(
                ecdf_dict=ecdf_dict,
                filament_name=filament_name,
                outdir=plots_dir,
                donor=donor,
                n_hours=n_hours,
                plot_format=plot_format,
            )

    # Donor position against Hi-C contact (Lee 2016 figures and tables):
    # one key per figure (position_contact, position_reference, ...).
    position_plots = [k for k in plots_list if k in position.PLOTS]
    if position_plots:
        position.run(
            meta=meta,
            ecdf_dict=ecdf_dict,
            kmerus_path=meta.get("kmerus_path"),
            aggr_dir=aggr_dir,
            plot_format=plot_format,
            plots=position_plots,
            verbose=verbose,
        )

    # Inter-donor ratio curves, keys inter_donors_dlc / inter_donors_dle. When the YAML supplies
    # `plots.aggr.donor_ratios`, those NUM/DENOM pairs are honoured verbatim
    # (fixed orientation, one figure per entry -- several allowed). Without it,
    # the legacy fallback (higher-mean donor auto-placed on top) only runs for
    # two donors: over all pairs it grew as C(N, 2), 552 figures for 24 donors.
    # DLC uses the raw per-cell occupancy (crosslinker == 1); DLE uses the
    # ECDF of the first extension on each donor.
    if donor_ratios:
        ratio_pairs, auto_orient = donor_ratios, False
    elif len(donor_names) == 2:
        ratio_pairs, auto_orient = [(donor_names[0], donor_names[1])], True
    else:
        ratio_pairs, auto_orient = [], True
        if len(donor_names) > 2 and verbose:
            print("[AGG] :: [INFO ] : No donor_ratios given for "
                  f"{len(donor_names)} donors, ratio plots skipped", flush=True)

    ratio_types = [t for t, key in (("DLC", "inter_donors_dlc"), ("DLE", "inter_donors_dle")) if key in plots_list]
    if ratio_pairs and ratio_types:
        if verbose:
            mode = "auto-oriented" if auto_orient else "config-oriented"
            print(f"[AGG] :: [INFO ] : Plotting inter-donor DLC/DLE ratios "
                  f"({len(ratio_pairs)} pair(s), {mode})", flush=True)

        xc1_idx = list(crosslinkers).index(1) if 1 in list(crosslinkers) else 0
        for d1, d2 in ratio_pairs:
            ratio_sources = {
                "DLC": (aggr_crosslinked_dlc_dict[d1][xc1_idx],
                        aggr_crosslinked_dlc_dict[d2][xc1_idx]),
                "DLE": (ecdf_dict.get(f"{d1}_t_1st_dext"),
                        ecdf_dict.get(f"{d2}_t_1st_dext")),
            }
            for agg_type, (arr1, arr2) in ratio_sources.items():
                if agg_type not in ratio_types or arr1 is None or arr2 is None:
                    continue
                ratio_plots.plot_inter_donors_ratio(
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
        # On-target only
        if "fraction_bp_donors" in plots_list:
            occupancy_plots.plot_aggregated_frac_bp(
                mat=aggr_n_bp_ontarget_dict[d], attr=f"frac_bp_{d}", filament_name=filament_name,
                filament_size=filament_size, n_hours=n_hours, outdir=plots_dir, plot_format=plot_format,
            )

        # On-target (on the donor) + off-target on log scale
        if "log10_ontarget_offtarget_frac_bp" in plots_list:
            occupancy_plots.plot_aggr_log10_ontarget_offtarget_frac_bp(
                ontarget_arr=aggr_n_bp_ontarget_dict[d], offtarget_arr=aggr_n_bp_offtarget, filament_name=filament_name,
                filament_size=filament_size, donor_name=d, n_hours=n_hours, outdir=plots_dir, plot_format=plot_format,
            )

    if "fraction_bp_total" in plots_list:
        occupancy_plots.plot_aggregated_frac_bp(
            mat=aggr_n_bp_total, attr="frac_bp_total", filament_name=filament_name,
            filament_size=filament_size, n_hours=n_hours, outdir=plots_dir, plot_format=plot_format,
        )

    if "fraction_bp_offtarget" in plots_list:
        occupancy_plots.plot_aggregated_frac_bp(
            mat=aggr_n_bp_offtarget, attr="frac_bp_offtarget", filament_name=filament_name,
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
            contact_plots.plot_bins_heatmap(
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
        contact_plots.plot_4c_profiles(
            profiles_arr    =   aggr_4c_profiles,
            intra_ratio_arr =   aggr_4c_intra_ratio,
            hours           =   meta["step_4c_hour"],
            bins            =   bins_names,
            filament_name   =   filament_name,
            n_cells         =   n_cells,
            outdir          =   plots_dir,
            plot_format     =   plot_format,
            show_points     =   False,
        )

    # D-loops histograms
    if "dloops_period_hist" in plots_list:
        dloop_plots.plot_period_histogram(
            mat=dloops_period, unit="minutes", filament_name=filament_name, n_cells=n_cells,
            plots_dir=plots_dir, n_timepoints=timepoints, n_hours=n_hours, plot_format=plot_format
        )

    if "dloops_sizes_hist" in plots_list:
        dloop_plots.plot_size_histograms(
            sizes=dloops_sizes, bins=dloops_bins, unit="bp", filament_name=filament_name,
            donor_bins=donors_bins, donor_names=donor_names,
            n_cells=n_cells, plots_dir=plots_dir, plot_format=plot_format
        )

    if "dloops_bins_hist" in plots_list:
        dloop_plots.plot_bins_histogram(
            mat=dloops_bins, unit="bp", filament_name=filament_name,
            n_cells=n_cells, plots_dir=plots_dir, plot_format=plot_format
        )

    if "dloops_bins_grouped_hist" in plots_list:
        dloop_plots.plot_bins_grouped_histogram(
            mat=dloops_bins, unit="bp", filament_name=filament_name, n_cells=n_cells,
            donors_bins=donors_bins , plots_dir=plots_dir, plot_format=plot_format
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
