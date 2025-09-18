"""
Aggregate the individual trajectories and statistics of a simulation run.

Two execution modes:
- aggregate_singlecore(...) : optimized single-core path (no MPI usage).
- aggregate_mpi(...)        : multi-CPU MPI path (same logic as before).

A tiny dispatcher `main(..., use_mpi: bool | None)` is provided:
- use_mpi=True  -> force MPI path
- use_mpi=False -> force single-core
- use_mpi=None  -> auto: MPI if SIZE > 1, else single-core
"""

import os
import re
import time
from os.path import join

import numpy as np
import pandas as pd
import yaml

# MPI is imported but single-core path will not use it.
from mpi4py import MPI
from numpy import float64, uint64, uint32, uint16

import genomatch.plot as plot

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()


# ----------------------------- minimal shared helpers -----------------------------

def _load_metadata_on_root(simu_dir: str, force: bool, verbose: bool) -> dict:
    """
    Read simulation metadata and decide if cells must be (re)loaded.
    Root-only in MPI mode; called directly in single-core mode.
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
        donors_names = [d["name"] for d in data["donors"]]
        timepoints = data["parameters"]["n_timepoints"]
        capture_every = data["parameters"]["capture_every"]
        filament_name = data["filament"]["name"]
        n_donors = len(donors_names)

    with open(join(simu_dir, "bins.yaml"), "r", encoding="utf-8") as f:
        bins_names = yaml.safe_load(f)
        n_bins = len(bins_names)

    with open(join(stats_dir, f"{filament_name}_summary_attributes.yaml"), "r", encoding="utf-8") as f:
        summary_attributes = yaml.safe_load(f)

    # discover available cells
    pattern = re.compile(r"cell_(\d+)")
    all_traj_files = os.listdir(trajs_dir)
    cells_list = sorted([int(m.group(1)) for f in all_traj_files if (m := pattern.search(f))])
    n_cells = len(cells_list)

    if verbose:
        print("[AGG] :: [INFO ] : Importing the individual trajectories", flush=True)
        print(f"[AGG] :: [INFO ] : Found {n_cells} trajectories", flush=True)

    load_cells = not os.path.exists(join(records_dir, f"{filament_name}_aggregated.npz")) or force

    return {
        "records_dir": records_dir,
        "trajs_dir": trajs_dir,
        "stats_dir": stats_dir,
        "plots_dir": plots_dir,
        "filament_name": filament_name,
        "bins_names": bins_names,
        "donors_names": donors_names,
        "timepoints": timepoints,
        "capture_every": capture_every,
        "n_bins": n_bins,
        "n_donors": n_donors,
        "cells_list": cells_list,
        "n_cells": n_cells,
        "load_cells": load_cells,
        "summary_attributes": summary_attributes,
    }


def _init_local_buffers(n_donors: int, timepoints: int, capture_every: int, n_bins: int, n_local_cells: int, summary_attributes):
    """
    Allocate local accumulators. Same shapes for both modes.
    """
    local_aggr_dlc = np.zeros((n_donors, timepoints), dtype=float64)
    local_aggr_bins_contacts = np.zeros((timepoints // capture_every, n_bins), dtype=uint64)
    local_aggr_bins_contacts_dloops_only = np.zeros((timepoints // capture_every, n_bins), dtype=uint64)

    local_df_stats = pd.DataFrame(columns=summary_attributes)

    # dloops arrays with a conservative initial buffer; it can grow if needed
    local_dloops_buffer = max(1, (timepoints // capture_every) * max(1, n_local_cells))
    local_dloop_idx = 0
    local_dloops_sizes = np.zeros(local_dloops_buffer, dtype=uint16)
    local_dloops_period = np.zeros(local_dloops_buffer, dtype=uint32)
    local_dloops_bins = np.zeros(local_dloops_buffer, dtype="<U10")

    local_df_dloops = pd.DataFrame(
        columns=["cell", "size", "period", "bin", "t_creation", "t_recombination", "donor"]
    )

    return (local_aggr_dlc,
            local_aggr_bins_contacts,
            local_aggr_bins_contacts_dloops_only,
            local_df_stats,
            local_dloops_buffer,
            local_dloop_idx,
            local_dloops_sizes,
            local_dloops_period,
            local_dloops_bins,
            local_df_dloops)


def _process_cells(local_cells, meta, buffers):
    """
    Tight inner loop over cells. Mutates the provided buffers in place.
    """
    (local_aggr_dlc,
     local_aggr_bins_contacts,
     local_aggr_bins_contacts_dloops_only,
     local_df_stats,
     local_dloops_buffer,
     local_dloop_idx,
     local_dloops_sizes,
     local_dloops_period,
     local_dloops_bins,
     local_df_dloops) = buffers

    trajs_dir = meta["trajs_dir"]
    stats_dir = meta["stats_dir"]
    donors_names = meta["donors_names"]
    filament_name = meta["filament_name"]
    timepoints = meta["timepoints"]

    for c in local_cells:
        # ---- trajectories / occupancy
        npz_traj_path = join(trajs_dir, f"{filament_name}_track_traj_cell_{c}.npz")
        npz_traj = np.load(npz_traj_path, allow_pickle=True)

        for ii_d, d_name in enumerate(donors_names):
            local_aggr_dlc[ii_d, :] += npz_traj[f"{d_name}_DLC"]

        local_aggr_bins_contacts += npz_traj["bins_contacts"]
        local_aggr_bins_contacts_dloops_only += npz_traj["bins_contacts_dloops_only"]

        # ---- general stats
        yaml_stats_path = join(stats_dir, f"{filament_name}_summary_cell_{c}.yaml")
        with open(yaml_stats_path, "r", encoding="utf-8") as f:
            stats_data = yaml.safe_load(f)
        local_df_stats.loc[c] = pd.Series(stats_data)

        # ---- dloops specific
        dloops_specs_path = join(stats_dir, f"{filament_name}_dloops_specs_cell_{c}.yaml")
        with open(dloops_specs_path, "r", encoding="utf-8") as f:
            dloop_data: dict = yaml.safe_load(f)

        if dloop_data:
            for _, v in dloop_data.items():
                s = v["size"]
                p = v["period"]
                t0 = v["t_creation"]
                b = f"{v['chr']}:{v['bin']}"
                don = v["type"]
                t_recomb = v.get("t_recombination")
                if t_recomb == -1:
                    t_recomb = None

                local_df_dloops.loc[local_dloop_idx] = pd.Series({
                    "cell": c, "size": s, "period": p, "bin": b,
                    "t_creation": t0, "t_recombination": t_recomb, "donor": don
                })

                # grow buffers if needed (amortized)
                if local_dloop_idx >= local_dloops_buffer:
                    new_buffer = int(local_dloops_buffer * 1.5)
                    tmp_sizes = np.empty(new_buffer, dtype=local_dloops_sizes.dtype)
                    tmp_period = np.empty(new_buffer, dtype=local_dloops_period.dtype)
                    tmp_bins = np.empty(new_buffer, dtype=local_dloops_bins.dtype)
                    tmp_sizes[:local_dloops_buffer] = local_dloops_sizes
                    tmp_period[:local_dloops_buffer] = local_dloops_period
                    tmp_bins[:local_dloops_buffer] = local_dloops_bins
                    local_dloops_sizes, local_dloops_period, local_dloops_bins = tmp_sizes, tmp_period, tmp_bins
                    local_dloops_buffer = new_buffer

                # write values
                local_dloops_sizes[local_dloop_idx] = s
                local_dloops_period[local_dloop_idx] = p if p > 0 else timepoints - t0 + 1
                local_dloops_bins[local_dloop_idx] = b
                local_dloop_idx += 1

    # trim
    local_dloops_bins = local_dloops_bins[:local_dloop_idx]
    local_dloops_sizes = local_dloops_sizes[:local_dloop_idx]
    local_dloops_period = local_dloops_period[:local_dloop_idx]

    return (local_aggr_dlc,
            local_aggr_bins_contacts,
            local_aggr_bins_contacts_dloops_only,
            local_df_stats,
            local_dloops_sizes,
            local_dloops_period,
            local_dloops_bins,
            local_df_dloops)


def _save_and_plot(
        meta,
        totals,
        plots_list,
        convolutions,
        plot_format,
        log_scale,
        verbose
):
    """
    Root-only save + plots. Shared by both modes.
    """
    records_dir     = meta["records_dir"]
    plots_dir       = meta["plots_dir"]
    filament_name   = meta["filament_name"]
    donors_names    = meta["donors_names"]
    bins_names      = meta["bins_names"]
    timepoints      = meta["timepoints"]
    capture_every   = meta["capture_every"]
    n_cells         = meta["n_cells"]

    (total_aggr_dlc,
     total_aggr_bins_contacts,
     total_aggr_bins_contacts_dloops_only,
     total_dloops_sizes,
     total_dloops_period,
     total_dloops_bins,
     df_stats,
     df_dloops) = totals

    # normalize aggregated dlc matrix ( percentage over cells )
    total_aggr_dlc = total_aggr_dlc / n_cells

    # save dataframes
    df_stats = df_stats.transpose()
    df_stats.to_csv(join(records_dir, f"{filament_name}_summary_stats.tsv"), sep="\t", index=True, header=True)
    df_dloops.to_csv(join(records_dir, f"{filament_name}_dloops.tsv"), sep="\t", index=False, header=True)

    # save npz bundle
    np.savez_compressed(
        join(records_dir, f"{filament_name}_aggregated.npz"),
        aggr_dlc=total_aggr_dlc,
        bins_contacts=total_aggr_bins_contacts,
        bins_contacts_dloops_only=total_aggr_bins_contacts_dloops_only,
        dloops_sizes=total_dloops_sizes,
        dloops_period=total_dloops_period,
        dloops_bins=total_dloops_bins,
    )

    # optional plots
    if not plots_list:
        return

    # DLC aggregated
    if "dlc_aggregated" in plots_list:
        if convolutions is None:
            convolutions = [0]
        for convo in convolutions:
            if verbose:
                print(f"[AGG] :: [INFO ] : Plotting population-level DLC with sliding window of {convo}", flush=True)
            plot.plot_aggregated_dlc(
                mat=total_aggr_dlc,
                donors=donors_names,
                filament_name=filament_name,
                n_cells=n_cells,
                outdir=plots_dir,
                convolution=convo,
                plot_format=plot_format,
            )

    # Heatmaps
    pairs = [
        (total_aggr_bins_contacts, "bins_contacts_aggregated"),
        (total_aggr_bins_contacts_dloops_only, "bins_contacts_dloops_aggregated"),
    ]
    for mat, attr in pairs:
        if attr in plots_list:
            if verbose:
                print(f"[AGG] :: [INFO ] : Plotting {attr}", flush=True)
            plot.plot_bins_heatmap(
                mat=mat,
                attr=attr,
                bins=bins_names,
                filament_name=filament_name,
                plots_dir=plots_dir,
                capture_every=capture_every,
                timepoints=timepoints,
                log_scale=False if "dloops" in attr else log_scale,
                plot_format=plot_format,
            )

    # Dloops histograms
    triples = [
        (total_dloops_sizes,  "dloops_sizes_hist",  "sizes",  "bp"),
        (total_dloops_period, "dloops_period_hist", "period", "time units"),
        (total_dloops_bins,   "dloops_bins_hist",   "bins",   "chr:bin"),
    ]
    for m, a, s, u in triples:
        if a in plots_list:
            if verbose:
                print(f"[AGG] :: [INFO ] : Plotting {a}", flush=True)
            plot.plot_dloops_specs_histogram(
                mat=m,
                spec=s,
                unit=u,
                n_cells=n_cells,
                filament_name=filament_name,
                plots_dir=plots_dir,
                plot_format=plot_format,
            )


# ----------------------------- single-core path -----------------------------

def aggregate_singlecore(
    simu_dir: str,
    plot_format: str = "png",
    convolutions: list[int] | None = None,
    log_scale: bool = True,
    plots_list: list[str] | None = None,
    force: bool = False,
    verbose: bool = True,
) -> None:
    """
    Single-core execution. Does not use MPI collectives at all.
    Clean and fast for local runs or HT* single task.
    """
    meta = _load_metadata_on_root(simu_dir, force=force, verbose=verbose)

    records_dir   = meta["records_dir"]
    filament_name = meta["filament_name"]

    if not meta["load_cells"]:
        if verbose:
            print("[AGG] :: [INFO ] : Aggregated archive already exists", flush=True)
        aggr_npz = np.load(join(records_dir, f"{filament_name}_aggregated.npz"))
        total_aggr_dlc = aggr_npz["aggr_dlc"]
        total_aggr_bins_contacts = aggr_npz["bins_contacts"]
        total_aggr_bins_contacts_dloops_only = aggr_npz["bins_contacts_dloops_only"]
        total_dloops_sizes = aggr_npz["dloops_sizes"]
        total_dloops_period = aggr_npz["dloops_period"]
        total_dloops_bins = aggr_npz["dloops_bins"]

        # reload dataframes for plotting consistency if needed (lazy: recreate later if plots asked)
        df_stats = pd.read_csv(join(records_dir, f"{filament_name}_summary_stats.tsv"), sep="\t", index_col=0)
        df_dloops = pd.read_csv(join(records_dir, f"{filament_name}_dloops.tsv"), sep="\t")
    else:
        cells_list = meta["cells_list"]
        buffers = _init_local_buffers(
            n_donors=meta["n_donors"],
            timepoints=meta["timepoints"],
            capture_every=meta["capture_every"],
            n_bins=meta["n_bins"],
            n_local_cells=len(cells_list),
            summary_attributes=meta["summary_attributes"],
        )
        (aggr_dlc,
         aggr_bins_contacts,
         aggr_bins_contacts_dloops_only,
         df_stats,
         dloops_sizes,
         dloops_period,
         dloops_bins,
         df_dloops) = _process_cells(cells_list, meta, buffers)

        # totals are the locals in single-core
        total_aggr_dlc = aggr_dlc
        total_aggr_bins_contacts = aggr_bins_contacts
        total_aggr_bins_contacts_dloops_only = aggr_bins_contacts_dloops_only
        total_dloops_sizes = dloops_sizes
        total_dloops_period = dloops_period
        total_dloops_bins = dloops_bins

    _save_and_plot(
        meta=meta,
        totals=(
            total_aggr_dlc,
            total_aggr_bins_contacts,
            total_aggr_bins_contacts_dloops_only,
            total_dloops_sizes,
            total_dloops_period,
            total_dloops_bins,
            df_stats,
            df_dloops,
        ),
        plots_list=plots_list,
        convolutions=convolutions,
        plot_format=plot_format,
        log_scale=log_scale,
        verbose=verbose,
    )


# ----------------------------- MPI path -----------------------------

def aggregate_mpi(
    simu_dir: str,
    plot_format: str = "png",
    convolutions: list[int] | None = None,
    log_scale: bool = True,
    plots_list: list[str] | None = None,
    force: bool = False,
    verbose: bool = True,
) -> None:
    """
    Multi-CPU path with MPI collectives (same outputs as single-core).
    Only rank 0 touches disk for metadata and final outputs; others get broadcasts.
    """
    if RANK == 0:
        meta = _load_metadata_on_root(simu_dir, force=force, verbose=verbose)
    else:
        meta = None

    # broadcast meta dict keys one by one to avoid pickling huge payloads inadvertently
    # (the dict is small, so broadcasting the whole dict is also fine; we stay explicit)
    keys = ["records_dir","trajs_dir","stats_dir","plots_dir","filament_name","bins_names","donors_names",
            "timepoints","capture_every","n_bins","n_donors","cells_list","n_cells","load_cells","summary_attributes"]
    if RANK != 0:
        meta = {}
    for k in keys:
        meta[k] = COMM.bcast(meta.get(k) if RANK == 0 else None, root=0)

    # split cells across ranks (balanced + first ranks get the extras)
    cells_list = meta["cells_list"]
    n_cells = meta["n_cells"]
    cells_per_rank = n_cells // SIZE
    extra = n_cells % SIZE
    start = RANK * cells_per_rank + min(RANK, extra)
    end = start + cells_per_rank + (1 if RANK < extra else 0)
    local_cells = cells_list[start:end]

    # local buffers + processing
    buffers = _init_local_buffers(
        n_donors=meta["n_donors"],
        timepoints=meta["timepoints"],
        capture_every=meta["capture_every"],
        n_bins=meta["n_bins"],
        n_local_cells=len(local_cells),
        summary_attributes=meta["summary_attributes"],
    )
    (local_aggr_dlc,
     local_aggr_bins_contacts,
     local_aggr_bins_contacts_dloops_only,
     local_df_stats,
     local_dloops_sizes,
     local_dloops_period,
     local_dloops_bins,
     local_df_dloops) = _process_cells(local_cells, meta, buffers)

    COMM.Barrier()

    # reductions (sum on mats)
    total_aggr_dlc = np.zeros_like(local_aggr_dlc) if RANK == 0 else None
    total_aggr_bins_contacts = np.zeros_like(local_aggr_bins_contacts) if RANK == 0 else None
    total_aggr_bins_contacts_dloops_only = np.zeros_like(local_aggr_bins_contacts_dloops_only) if RANK == 0 else None

    COMM.Reduce(local_aggr_dlc, total_aggr_dlc, op=MPI.SUM, root=0)
    COMM.Reduce(local_aggr_bins_contacts, total_aggr_bins_contacts, op=MPI.SUM, root=0)
    COMM.Reduce(local_aggr_bins_contacts_dloops_only, total_aggr_bins_contacts_dloops_only, op=MPI.SUM, root=0)

    # gather dataframes + arrays
    gathered_df_stats   = COMM.gather(local_df_stats, root=0)
    gathered_df_dloops  = COMM.gather(local_df_dloops, root=0)
    gathered_sizes      = COMM.gather(local_dloops_sizes, root=0)
    gathered_period     = COMM.gather(local_dloops_period, root=0)
    gathered_bins       = COMM.gather(local_dloops_bins, root=0)

    if RANK == 0:
        if verbose:
            print("[AGG] :: [INFO ] : Aggregating all the trajectories", flush=True)
        df_stats  = pd.concat(gathered_df_stats).transpose()
        df_dloops = pd.concat(gathered_df_dloops)

        total_dloops_sizes = np.concatenate(gathered_sizes) if gathered_sizes else np.array([], dtype=uint16)
        total_dloops_period = np.concatenate(gathered_period) if gathered_period else np.array([], dtype=uint32)
        total_dloops_bins = np.concatenate(gathered_bins) if gathered_bins else np.array([], dtype="<U10")

        _save_and_plot(
            meta=meta,
            totals=(
                total_aggr_dlc,
                total_aggr_bins_contacts,
                total_aggr_bins_contacts_dloops_only,
                total_dloops_sizes,
                total_dloops_period,
                total_dloops_bins,
                df_stats,
                df_dloops,
            ),
            plots_list=plots_list,
            convolutions=convolutions,
            plot_format=plot_format,
            log_scale=log_scale,
            verbose=verbose,
        )


# ----------------------------- tiny dispatcher -----------------------------

def main(
    simu_dir: str,
    plot_format: str = "png",
    convolutions: list[int] | None = None,
    log_scale: bool = True,
    plots_list: list[str] | None = None,
    force: bool = False,
    use_mpi: bool | None = None,  # None -> auto
    verbose: bool = True,
) -> None:
    """
    Minimal front-door. Keeps your previous signature, adds `use_mpi` for clarity.
    """
    uid: int  = int(os.path.basename(simu_dir))

    if use_mpi is None:
        use_mpi = (SIZE > 1)

    if use_mpi:
        if RANK == 0:
            start_time = time.time()
            print(f"[AGG] :: [MPI  ] : {uid} Running aggregation with {SIZE} ranks", flush=True)
        aggregate_mpi(
            simu_dir=simu_dir,
            plot_format=plot_format,
            convolutions=convolutions,
            log_scale=log_scale,
            plots_list=plots_list,
            force=force,
            verbose=verbose,
        )

        if RANK == 0:
            COMM.Barrier()
            end_time = time.time()
            print(f"[AGG] :: [DONE ] : {uid} Aggregation completed in {end_time - start_time:.2f} seconds",
                  flush=True)

    else:
        start_time = time.time()
        print(f"[AGG] :: [START] : {uid} Running aggregation in single-core mode")
        aggregate_singlecore(
            simu_dir=simu_dir,
            plot_format=plot_format,
            convolutions=convolutions,
            log_scale=log_scale,
            plots_list=plots_list,
            force=force,
            verbose=verbose,
        )
        print(f"[AGG] :: [DONE ] : {uid} Aggregation completed in {time.time() - start_time:.2f} seconds")


if __name__ == "__main__":
    # Example (kept minimal; adapt paths to your runtime)
    convolutions_ = [0, 100, 200]
    plots_list_ = [
        "dlc_aggregated",
        "bins_contacts_aggregated",
        "bins_contacts_dloops_aggregated",
        "dloops_sizes_hist", "dloops_period_hist", "dloops_bins_hist",
    ]
    # sim_dir = "/path/to/simulation"
    # main(simu_dir=sim_dir, plot_format="pdf", plots_list=plots_list_, convolutions=convolutions_, force=True, use_mpi=None)
