import os
from os.path import join

import numpy as np
import pandas as pd
from mpi4py import MPI
from numpy import float64, uint64

import genomatch.common.log as log
import genomatch.plot as plot
import yaml

logger = log.logger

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
    plots_dir: str = join(simu_dir, "plots")

    if RANK == 0:
        if not os.path.exists(records_dir):
            raise FileNotFoundError(f"Records directory {records_dir} not found.")

        simu_hash = os.path.basename(simu_dir)
        with open(join(simu_dir, f"{simu_hash}.yaml"), 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
            donors_names = [d["name"] for d in data["donors"]]
            timepoints = data["parameters"]["n_timepoints"]
            capture_every = data["parameters"]["capture_every"]
            filament_name = data["filament"]["name"]

        with open(join(simu_dir, "bins.yaml"), 'r', encoding='utf-8') as f:
            bins_names = yaml.safe_load(f)

        cells_list = get_all_cells_ids(records_dir)
        n_bins = len(bins_names)
        n_donors = len(donors_names)
        n_cells = len(cells_list)

        logger.info("Importing the individual trajectories")
        logger.info("Found %d trajectories", n_cells)

        load_cells = False
        if not os.path.exists(join(records_dir, f"{filament_name}_aggregated.npz")) or force:
            load_cells = True
    else:
        filament_name   = None
        bins_names      = None
        donors_names    = None
        timepoints      = None
        capture_every   = None
        cells_list      = None
        n_bins          = None
        n_donors        = None
        n_cells         = None
        load_cells      = None

    # Broadcast information from root to all processes
    filament_name   = COMM.bcast(filament_name, root=0)
    bins_names      = COMM.bcast(bins_names, root=0)
    donors_names    = COMM.bcast(donors_names, root=0)
    timepoints      = COMM.bcast(timepoints, root=0)
    capture_every   = COMM.bcast(capture_every, root=0)
    cells_list      = COMM.bcast(cells_list, root=0)
    n_bins          = COMM.bcast(n_bins, root=0)
    n_donors        = COMM.bcast(n_donors, root=0)
    n_cells         = COMM.bcast(n_cells, root=0)
    load_cells      = COMM.bcast(load_cells, root=0)

    # Load data from each cell (N cells, multi-processing with MPI)
    if load_cells:
        cells_per_rank = n_cells // SIZE
        extra_cells = n_cells % SIZE
        start_cell = RANK * cells_per_rank + min(RANK, extra_cells)
        end_cell = start_cell + cells_per_rank + (1 if RANK < extra_cells else 0)
        local_cells = cells_list[start_cell:end_cell]

        # Local data arrays (proper to each process)
        local_aggr_dlc = np.zeros((n_donors, timepoints), dtype=float64)
        local_aggr_bins_contacts = np.zeros((timepoints // capture_every, n_bins), dtype=uint64)
        local_aggr_bins_contacts_dloops_only = np.zeros((timepoints // capture_every, n_bins), dtype=uint64)

        # Local data frames (proper to each process)
        local_df_actions_stats = pd.DataFrame(columns=get_columns("actions", donors_names))
        local_df_traj_stats = pd.DataFrame(columns=get_columns("trajectories", donors_names))
        local_df_recomb_stats = pd.DataFrame(columns=get_columns("recombination", donors_names))
        local_df_stats = pd.DataFrame()

        for c in local_cells:
            # track about trajectory and occupancy
            npz_traj_path = join(records_dir, f"{filament_name}_track_traj_cell_{c}.npz")
            npz_traj = np.load(npz_traj_path, allow_pickle=True)

            for ii_d, d_name in enumerate(donors_names):
                local_aggr_dlc[ii_d, :] += npz_traj[f"{d_name}_DLC"]

            local_aggr_bins_contacts += npz_traj["bins_contacts"]
            local_aggr_bins_contacts_dloops_only += npz_traj["bins_contacts_dloops_only"]

            # track about recombination and homology search stats
            yaml_stats_path = join(records_dir, f"{filament_name}_track_stats_cell_{c}.yaml")
            with open(yaml_stats_path, 'r', encoding='utf-8') as f:
                stats = yaml.safe_load(f)

            # Homology search stats & Recombination stats (individual cells)
            data_actions_stats = stats.get("actions", {})
            data_traj_stats = stats.get("trajectories", {})
            data_recomb_stats = stats.get("recombination", {})

            local_df_actions_stats.loc[c] = pd.Series(data_actions_stats)
            local_df_traj_stats.loc[c] = pd.Series(data_traj_stats)
            local_df_recomb_stats.loc[c] = pd.Series(data_recomb_stats)

            # concatenate data frames
            local_df_stats: pd.DataFrame = pd.concat([
                local_df_actions_stats, local_df_traj_stats, local_df_recomb_stats
            ])

        COMM.Barrier()

        # Reduce arrays with MPI.SUM (aggregate np data)
        total_aggr_dlc = np.zeros_like(local_aggr_dlc) if RANK == 0 else None
        total_aggr_bins_contacts = np.zeros_like(local_aggr_bins_contacts) if RANK == 0 else None
        total_aggr_bins_contacts_dloops_only = np.zeros_like(local_aggr_bins_contacts_dloops_only) if RANK == 0 else None

        COMM.Reduce(local_aggr_dlc, total_aggr_dlc, op=MPI.SUM, root=0)
        COMM.Reduce(local_aggr_bins_contacts, total_aggr_bins_contacts, op=MPI.SUM, root=0)
        COMM.Reduce(local_aggr_bins_contacts_dloops_only, total_aggr_bins_contacts_dloops_only, op=MPI.SUM, root=0)

        # Gather the stats dataframes
        gathered_df_stats = COMM.gather(local_df_stats, root=0)

        # all_df_actions_stats = COMM.gather(local_df_actions_stats, root=0)
        # all_df_traj_stats = COMM.gather(local_df_traj_stats, root=0)
        # all_df_recomb_stats = COMM.gather(local_df_recomb_stats, root=0)

        if RANK == 0:
            logger.info("Aggregating all the trajectories")

            # Concatenate data frames
            df_stats = pd.concat(gathered_df_stats)
            # df_stats_actions = pd.concat(all_df_actions_stats)
            # df_stats_traj = pd.concat(all_df_traj_stats)
            # df_stats_recomb = pd.concat(all_df_recomb_stats)

            # Process and save stats dataframe
            df_stats = df_stats.transpose()
            df_stats.to_csv(join(records_dir, f"{filament_name}_stats.tsv"), sep="\t", index=True, header=True)


            # attrs = zip([df_stats_actions, df_stats_traj, df_stats_recomb], ["actions", "trajectories", "recombination"])
            # for df, attr in attrs:
            #     df = df.transpose()
            #     df.to_csv(join(records_dir, f"{filament_name}_{attr}_stats.tsv"), sep="\t", index=True, header=True)


            # normalize aggregated dlc matrix ( in percentage)
            total_aggr_dlc = total_aggr_dlc / n_cells

            # Save & plot aggregated data
            aggr_args = {
                "aggr_dlc": total_aggr_dlc,
                "bins_contacts": total_aggr_bins_contacts,
                "bins_contacts_dloops_only": total_aggr_bins_contacts_dloops_only,
            }

            np.savez_compressed(join(records_dir, f"{filament_name}_aggregated.npz"), **aggr_args)

    else:
        if RANK == 0:
            logger.info("Aggregated archive already exists")
            # Load directly aggregated data
            aggr_npz = np.load(join(records_dir, f"{filament_name}_aggregated.npz"))
            total_aggr_dlc = aggr_npz["aggr_dlc"]
            total_aggr_bins_contacts = aggr_npz["bins_contacts"]
            total_aggr_bins_contacts_dloops_only = aggr_npz["bins_contacts_dloops_only"]


    if RANK == 0:
        if plots_list is None or len(plots_list) == 0:
            return

        if "dlc_aggregated" in plots_list:
            if convolutions is None:
                convolutions = [0]
            for convo in convolutions:
                logger.info("Plotting population-level DLC with sliding window of %d", convo)
                plot.plot_aggregated_dlc(
                    mat=total_aggr_dlc,
                    donors=donors_names,
                    filament_name=filament_name,
                    n_cells=n_cells,
                    outdir=plots_dir,
                    convolution=convo,
                    plot_format=plot_format
                )

            mats = [total_aggr_bins_contacts, total_aggr_bins_contacts_dloops_only]
            attrs = ["bins_contacts_aggregated", "bins_contacts_dloops_aggregated"]
            for (mat, attr) in zip(mats, attrs):
                logger.info("Plotting %s", attr)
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


def get_all_cells_ids(records_dir: str) -> list[int]:
    list_files = os.listdir(records_dir)
    yaml_files = [f for f in list_files if f.endswith(".yaml")]
    cells_list = sorted([int(f.split("_")[-1].split(".")[0]) for f in yaml_files])
    return cells_list


def get_columns(attr: str, donors_names: list[str]) -> list[str]:
    if attr == "actions":
        return [
            "n_kon1", 
            "n_koff1", 
            "n_koff2", 
            "n_kext", 
            "n_dloops",
            "n_attempts", 
            "n_moves",
            "n_tp_proximal", 
            "n_tp_distal"
        ]
    elif attr == "trajectories":
        res = [
            "avg_heterologous_dloop_size", 
            "avg_homologous_dloop_size"
        ]
        for d in donors_names:
            res.extend([
                f"{d}_avg_dloop_size", 
                f"{d}_t_10percent_homology", 
                f"{d}_t_1st_dloop",
                f"{d}_t_25percent_homology", 
                f"{d}_t_50percent_homology"
            ])
        return res
    elif attr == "recombination":
        return [
            "t", 
            "donor"
        ]

    else:
        raise ValueError(f"Unknown attribute {attr}")



if __name__ == "__main__":
    convolutions_ = [0, 500, 1000, 1500, 2000]
    plots_list_ = ["dlc_aggregated", "bins_contacts_aggregated", "bins_contacts_dloops_aggregated"]
    simu_dir_ = "/home/adminico/Documents/projects-data/genomatch/outputs/2025-02-28-16-47-34/6526129153"
    main(
        simu_dir=simu_dir_,
        plot_format="png",
        plots_list=plots_list_,
        convolutions=convolutions_,
        force=True
    )
