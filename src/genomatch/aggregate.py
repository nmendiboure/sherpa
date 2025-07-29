"""
Aggregate the individual trajectories and statistics of a simulation run
Possible plots:
- DLC aggregated
- Bins contacts aggregated
- Bins contacts dloops aggregated
- Dloops sizes histogram
- Dloops period histogram
- Dloops bins histogram
"""

import os
import re
from os.path import join

import numpy as np
import pandas as pd
import yaml
from mpi4py import MPI
from numpy import float64, uint64, uint32, uint16

import genomatch.plot as plot

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()


def main(
        simu_dir: str,
        plot_format: str = "png",
        convolutions: list[int] = None,
        log_scale: bool = True,
        plots_list: list[str] = None,
        force: bool = False
) -> None:


    records_dir: str = join(simu_dir,  "records")
    trajs_dir: str = join(records_dir, "trajectories")
    stats_dir: str = join(records_dir, "statistics")
    plots_dir: str = join(simu_dir, "plots")

    if RANK == 0:
        if not os.path.exists(records_dir):
            raise FileNotFoundError(f"Records directory {records_dir} not found.")
        if not os.path.exists(trajs_dir):
            raise FileNotFoundError(f"Trajectories directory {trajs_dir} not found.")
        if not os.path.exists(stats_dir):
            raise FileNotFoundError(f"Statistics directory {stats_dir} not found.")

        simu_hash = os.path.basename(simu_dir)
        with open(join(simu_dir, f"{simu_hash}.yaml"), 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
            donors_names = [d["name"] for d in data["donors"]]
            timepoints = data["parameters"]["n_timepoints"]
            capture_every = data["parameters"]["capture_every"]
            filament_name = data["filament"]["name"]
            n_donors = len(donors_names)


        with open(join(simu_dir, "bins.yaml"), 'r', encoding='utf-8') as f:
            bins_names = yaml.safe_load(f)
            n_bins = len(bins_names)

        with open(join(stats_dir, f"{filament_name}_summary_attributes.yaml"), 'r', encoding='utf-8') as f:
            summary_attributes = yaml.safe_load(f)

        all_traj_files = os.listdir(trajs_dir)

        # use re to extract the cell number from the file name
        pattern = re.compile(r"cell_(\d+)")
        cells_list = sorted([int(m.group(1)) for f in all_traj_files if (m := pattern.search(f))])

        n_cells = len(cells_list)

        print("Importing the individual trajectories", flush=True)
        print(f"Found {n_cells} trajectories", flush=True)

        load_cells = False
        if not os.path.exists(join(records_dir, f"{filament_name}_aggregated.npz")) or force:
            load_cells = True
    else:
        filament_name           = None
        bins_names              = None
        donors_names            = None
        timepoints              = None
        capture_every           = None
        cells_list              = None
        n_bins                  = None
        n_donors                = None
        n_cells                 = None
        load_cells              = None
        summary_attributes      = None

    # Broadcast information from root to all processes
    filament_name       = COMM.bcast(filament_name, root=0)
    bins_names          = COMM.bcast(bins_names, root=0)
    donors_names        = COMM.bcast(donors_names, root=0)
    timepoints          = COMM.bcast(timepoints, root=0)
    capture_every       = COMM.bcast(capture_every, root=0)
    cells_list          = COMM.bcast(cells_list, root=0)
    n_bins              = COMM.bcast(n_bins, root=0)
    n_donors            = COMM.bcast(n_donors, root=0)
    n_cells             = COMM.bcast(n_cells, root=0)
    load_cells          = COMM.bcast(load_cells, root=0)
    summary_attributes  = COMM.bcast(summary_attributes, root=0)

    # Load data from each cell (N cells, multi-processing with MPI)
    if load_cells:
        cells_per_rank = n_cells // SIZE
        extra_cells = n_cells % SIZE
        start_cell = RANK * cells_per_rank + min(RANK, extra_cells)
        end_cell = start_cell + cells_per_rank + (1 if RANK < extra_cells else 0)
        local_cells = cells_list[start_cell:end_cell]
        n_local_cells = len(local_cells)

        # Local data arrays (proper to each process)
        local_aggr_dlc = np.zeros((n_donors, timepoints), dtype=float64)
        local_aggr_bins_contacts = np.zeros((timepoints // capture_every, n_bins), dtype=uint64)
        local_aggr_bins_contacts_dloops_only = np.zeros((timepoints // capture_every, n_bins), dtype=uint64)

        local_df_stats = pd.DataFrame(columns=summary_attributes)

        local_dloops_buffer = timepoints // capture_every * n_local_cells
        local_dloop_idx = 0
        local_dloops_sizes = np.zeros(local_dloops_buffer, dtype=uint16)
        local_dloops_period = np.zeros(local_dloops_buffer, dtype=uint32)
        local_dloops_bins = np.zeros(local_dloops_buffer, dtype="<U10")


        local_df_dloops = pd.DataFrame(columns=[
            "cell", "size", "period", "bin", "t_creation", "t_recombination", "donor"]
        )

        for c in local_cells:
            # ----------- track about trajectory and occupancy -----------------------
            npz_traj_path = join(trajs_dir, f"{filament_name}_track_traj_cell_{c}.npz")
            npz_traj = np.load(npz_traj_path, allow_pickle=True)

            for ii_d, d_name in enumerate(donors_names):
                local_aggr_dlc[ii_d, :] += npz_traj[f"{d_name}_DLC"]

            local_aggr_bins_contacts += npz_traj["bins_contacts"]
            local_aggr_bins_contacts_dloops_only += npz_traj["bins_contacts_dloops_only"]

            # ----------- track about every general statistics ------------------------
            yaml_stats_path = join(stats_dir, f"{filament_name}_summary_cell_{c}.yaml")
            with open(yaml_stats_path, 'r', encoding='utf-8') as f:
                stats_data = yaml.safe_load(f)

            local_df_stats.loc[c] = pd.Series(stats_data)

            # ----------- track about dloops specific measures -------------------------
            dloops_specs_path = join(stats_dir, f"{filament_name}_dloops_specs_cell_{c}.yaml")
            with open(dloops_specs_path, 'r', encoding='utf-8') as f:
                dloop_data: dict = yaml.safe_load(f)

            if dloop_data:
                for k, v in dloop_data.items():
                    s = v["size"]
                    p = v["period"]
                    t0 = v["t_creation"]
                    b = f"{v["chr"]}:{v["bin"]}"
                    don = v["type"]
                    t_recomb = v.get("t_recombination")
                    if t_recomb == -1:
                        t_recomb = None

                    local_df_dloops.loc[local_dloop_idx] = pd.Series({
                        "cell": c,
                        "size": s,
                        "period": p,
                        "bin": b,
                        "t_creation": t0,
                        "t_recombination": t_recomb,
                        "donor": don
                    })

                    local_dloops_sizes[local_dloop_idx] = s
                    local_dloops_period[local_dloop_idx] = p if p > 0 else timepoints - t0 + 1
                    local_dloops_bins[local_dloop_idx] = b

                    local_dloop_idx += 1
                    if local_dloop_idx >= local_dloops_buffer:
                        new_buffer_size = int(local_dloops_buffer * 1.5)

                        tmp_sizes = np.empty(new_buffer_size, dtype=local_dloops_sizes.dtype)
                        tmp_sizes[:local_dloops_buffer] = local_dloops_sizes
                        local_dloops_sizes = tmp_sizes

                        tmp_period = np.empty(new_buffer_size, dtype=local_dloops_period.dtype)
                        tmp_period[:local_dloops_buffer] = local_dloops_period
                        local_dloops_period = tmp_period

                        tmp_bins = np.empty(new_buffer_size, dtype=local_dloops_bins.dtype)
                        tmp_bins[:local_dloops_buffer] = local_dloops_bins
                        local_dloops_bins = tmp_bins

                        local_dloops_buffer = new_buffer_size

        # Resize the dloops arrays to the actual number of dloops
        local_dloops_bins = local_dloops_bins[:local_dloop_idx]
        local_dloops_sizes = local_dloops_sizes[:local_dloop_idx]
        local_dloops_period = local_dloops_period[:local_dloop_idx]

        COMM.Barrier()

        # ------------ Reduce aggr dlc and bin contacts arrays with MPI.SUM
        total_aggr_dlc = np.zeros_like(local_aggr_dlc) if RANK == 0 else None
        total_aggr_bins_contacts = np.zeros_like(local_aggr_bins_contacts) if RANK == 0 else None
        total_aggr_bins_contacts_dloops_only = np.zeros_like(local_aggr_bins_contacts_dloops_only) if RANK == 0 else None

        COMM.Reduce(local_aggr_dlc, total_aggr_dlc, op=MPI.SUM, root=0)
        COMM.Reduce(local_aggr_bins_contacts, total_aggr_bins_contacts, op=MPI.SUM, root=0)
        COMM.Reduce(local_aggr_bins_contacts_dloops_only, total_aggr_bins_contacts_dloops_only, op=MPI.SUM, root=0)


        # ------------ Gather the stats (general stats + dloops related metrics) dataframes
        gathered_df_stats = COMM.gather(local_df_stats, root=0)
        gathered_df_dloops= COMM.gather(local_df_dloops, root=0)

        # ------------ Gather dloops specific measures with MPI.Gather
        gathered_dloops_sizes = COMM.gather(local_dloops_sizes, root=0)
        gathered_dloops_period = COMM.gather(local_dloops_period, root=0)
        gathered_dloops_bins = COMM.gather(local_dloops_bins, root=0)

        # ------------ Concatenate the dloops arrays
        total_dloops_sizes = np.concatenate(gathered_dloops_sizes) if RANK == 0 else None
        total_dloops_period = np.concatenate(gathered_dloops_period) if RANK == 0 else None
        total_dloops_bins = np.concatenate(gathered_dloops_bins) if RANK == 0 else None


        if RANK == 0:
            print("Aggregating all the trajectories", flush=True)

            # Concatenate, transpose and save data frames
            # for general stats
            df_stats = pd.concat(gathered_df_stats)
            df_stats = df_stats.transpose()
            df_stats.to_csv(join(records_dir, f"{filament_name}_summary_stats.tsv"), sep="\t", index=True, header=True)

            # for dloops specific measures
            df_dloops = pd.concat(gathered_df_dloops)
            df_dloops.to_csv(join(records_dir, f"{filament_name}_dloops.tsv"), sep="\t", index=False, header=True)

            # normalize aggregated dlc matrix ( in percentage)
            total_aggr_dlc = total_aggr_dlc / n_cells

            # Save & plot aggregated data
            aggr_args = {
                "aggr_dlc": total_aggr_dlc,
                "bins_contacts": total_aggr_bins_contacts,
                "bins_contacts_dloops_only": total_aggr_bins_contacts_dloops_only,
                "dloops_sizes": total_dloops_sizes,
                "dloops_period": total_dloops_period,
                "dloops_bins": total_dloops_bins,
            }

            np.savez_compressed(join(records_dir, f"{filament_name}_aggregated.npz"), **aggr_args)

    else:
        if RANK == 0:
            print("Aggregated archive already exists", flush=True)
            # Load directly aggregated data
            aggr_npz = np.load(join(records_dir, f"{filament_name}_aggregated.npz"))
            total_aggr_dlc = aggr_npz["aggr_dlc"]
            total_aggr_bins_contacts = aggr_npz["bins_contacts"]
            total_aggr_bins_contacts_dloops_only = aggr_npz["bins_contacts_dloops_only"]
            total_dloops_sizes = aggr_npz["dloops_sizes"]
            total_dloops_period = aggr_npz["dloops_period"]
            total_dloops_bins = aggr_npz["dloops_bins"]

    if RANK == 0:
        if plots_list is None or len(plots_list) == 0:
            return

        # ----- DLC plot ------------------------------------------------
        if "dlc_aggregated" in plots_list:
            if convolutions is None:
                convolutions = [0]
            for convo in convolutions:
                print(f"Plotting population-level DLC with sliding window of {convo}", flush=True)
                plot.plot_aggregated_dlc(
                    mat=total_aggr_dlc,
                    donors=donors_names,
                    filament_name=filament_name,
                    n_cells=n_cells,
                    outdir=plots_dir,
                    convolution=convo,
                    plot_format=plot_format
                )

            # ----Contact maps (binned) heatmap
            mats = [total_aggr_bins_contacts, total_aggr_bins_contacts_dloops_only]
            attrs = ["bins_contacts_aggregated", "bins_contacts_dloops_aggregated"]
            for (mat, attr) in zip(mats, attrs):
                print(f"Plotting {attr}", flush=True)
                if attr in plots_list:
                    plot.plot_bins_heatmap(
                        mat=mat,
                        attr=attr,
                        bins=bins_names,
                        filament_name=filament_name,
                        plots_dir=plots_dir,
                        capture_every=capture_every,
                        timepoints=timepoints,
                        log_scale=False if "dloops" in attr else log_scale,
                        plot_format=plot_format
                    )

            # ---- Dloops size, period and bin histograms
            mat = [total_dloops_sizes, total_dloops_period, total_dloops_bins]
            attr = ["dloops_sizes_hist", "dloops_period_hist", "dloops_bins_hist"]
            specs = ["sizes", "period", "bins"]
            units = ["bp", "time units", "chr:bin"]
            for m, a, s, u in zip(mat, attr, specs, units):
                print(f"Plotting {a}", flush=True)
                if a in plots_list:
                    plot.plot_dloops_specs_histogram(
                        mat=m,
                        spec=s,
                        unit=u,
                        n_cells=n_cells,
                        filament_name=filament_name,
                        plots_dir=plots_dir,
                        plot_format=plot_format
                    )




if __name__ == "__main__":
    convolutions_ = [0, 100, 200, 400, 800]
    plots_list_ = [
        "dlc_aggregated",
        "bins_contacts_aggregated",
        "bins_contacts_dloops_aggregated",
        "dloops_sizes_hist", "dloops_period_hist",
        "dloops_bins_hist"
        ]

    sim_dir = "/home/adminico/Documents/projects-data/genomatch/outputs/archive-190625/2025-06-19-13-34-37/752423788"
    main(
        simu_dir=sim_dir,
        plot_format="pdf",
        plots_list=plots_list_,
        convolutions=convolutions_,
        force=True
    )
