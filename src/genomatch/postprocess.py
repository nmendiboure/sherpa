import os
import yaml
import numpy as np
import pandas as pd
from mpi4py import MPI
from os.path import join
from numpy import uint64, float64

import genomatch.plot as plot

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

def get_columns(attr: str, donors_names: list[str]) -> list[str]:
    if attr == "actions":
        return [
            "n_kon1", "n_koff1", "n_koff2", "n_kext", "n_dloops", "n_attempts", "n_success", "n_proximal", "n_distal"
        ]
    elif attr == "trajectories":
        res = ["avg_heterologous_dloop_size", "avg_homologous_dloop_size"]
        for d in donors_names:
            res.extend([
                f"{d}_avg_dloop_size", f"{d}_t_10percent_homology", f"{d}_t_1st_dloop",
                f"{d}_t_25percent_homology", f"{d}_t_50percent_homology"
            ])
        return res
    elif attr == "recombination":
        return [
            "recombination_donor", "recombination_location", "t_recombination"
        ]

    else:
        raise ValueError(f"Unknown attribute {attr}")


def get_information_from_records(records_dir: str) -> tuple:
    npz_files = [f for f in sorted(os.listdir(records_dir)) if "track_traj" in f and f.endswith(".npz")]
    if not npz_files:
        raise FileNotFoundError(f"No trajectory files found in {records_dir}")
    one_npz = np.load(join(records_dir, npz_files[0]), allow_pickle=True)

    bins_names = one_npz["bins"]
    donors_names = one_npz["donors"]
    timepoints = one_npz["timepoints"][0]
    capture_every = one_npz["capture_every"][0]
    filament_name = one_npz["filament_name"][0]
    filament_size = one_npz["filament_size"][0]

    return bins_names, donors_names, timepoints, capture_every, filament_name, filament_size


def get_all_cells_ids(records_dir: str) -> tuple:
    list_files = os.listdir(records_dir)
    yaml_files = [f for f in list_files if f.endswith(".yaml")]
    cells_list = sorted([int(f.split("_")[-1].split(".")[0]) for f in yaml_files])
    single_cell_to_plot = sorted([int(f.split("_")[-1].split(".")[0]) for f in list_files if "occupancy_matrix" in f])
    return cells_list, single_cell_to_plot


def aggregate_and_plot(
        records_dir: str,
        plots_dir: str,
        traj_plot_list: list[str],
        plot_format: str = "png",
) -> None:

    if RANK == 0:
        if not os.path.exists(records_dir):
            raise FileNotFoundError(f"Records directory {records_dir} not found.")

        bins_names, donors_names, timepoints, capture_every, filament_name, filament_size = (
            get_information_from_records(records_dir))

        cells_list, single_cell_to_plot = get_all_cells_ids(records_dir)
        n_bins = len(bins_names)
        n_donors = len(donors_names)
        n_cells = len(cells_list)
    else:
        bins_names = donors_names = cells_list = single_cell_to_plot = None
        timepoints = capture_every = filament_name = filament_size = n_bins = n_donors = n_cells = None

    # Broadcast information from root to all processes
    (bins_names, donors_names, timepoints, capture_every, filament_name, filament_size,
     cells_list, single_cell_to_plot, n_bins, n_donors, n_cells) = COMM.bcast(
         (bins_names, donors_names, timepoints, capture_every, filament_name, filament_size,
          cells_list, single_cell_to_plot, n_bins, n_donors, n_cells), root=0)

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

    for c in local_cells:
        # track about trajectory and occupancy
        npz_traj_path = join(records_dir, f"{filament_name}_track_traj_cell_{c}.npz")
        npz_traj = np.load(npz_traj_path, allow_pickle=True)

        for ii_d, d_name in enumerate(donors_names):
            local_aggr_dlc[ii_d, :] += npz_traj[f"{d_name}_DLC"]
        local_aggr_bins_contacts += npz_traj["bins_contacts"]
        local_aggr_bins_contacts_dloops_only += npz_traj["bins_contacts_dloops_only"]

        if c in single_cell_to_plot:
            if traj_plot_list:
                for traj in traj_plot_list:
                    if traj in npz_traj:
                        plot.plot_trajectories(npz_traj, traj, plots_dir, plot_format)
                    else:
                        raise ValueError(f"Trajectory {traj} not found in {npz_traj_path}")

            npz_occu_path = join(records_dir, f"{filament_name}_occupancy_matrix_cell_{c}.npz")
            npz_occu = np.load(npz_occu_path, allow_pickle=True)
            plot.plot_occupancy(npz_occu, plots_dir, plot_format)
            plot.plot_bins_heatmap(
                mat=npz_traj["bins_contacts"],
                attr=f"cell_{c}",
                bins=bins_names,
                filament_name=filament_name,
                plots_dir=plots_dir,
                capture_every=capture_every,
                timepoints=timepoints,
                plot_format=plot_format
            )

        # track about recombination and homology search stats
        yaml_stats_path = join(records_dir, f"{filament_name}_track_stats_cell_{c}.yaml")
        with open(yaml_stats_path, 'r') as f:
            stats = yaml.safe_load(f)

        # Homology search stats & Recombination stats (individual cells)
        data_actions_stats = stats.get("actions", {})
        data_traj_stats = stats.get("trajectories", {})
        data_recomb_stats = stats.get("recombination", {})

        local_df_actions_stats.loc[c] = pd.Series(data_actions_stats)
        local_df_traj_stats.loc[c] = pd.Series(data_traj_stats)
        local_df_recomb_stats.loc[c] = pd.Series(data_recomb_stats)

    COMM.Barrier()

    # Reduce arrays with MPI.SUM (aggregate np data)
    total_aggr_dlc = np.zeros_like(local_aggr_dlc) if RANK == 0 else None
    total_aggr_bins_contacts = np.zeros_like(local_aggr_bins_contacts) if RANK == 0 else None
    total_aggr_bins_contacts_dloops_only = np.zeros_like(local_aggr_bins_contacts_dloops_only) if RANK == 0 else None

    COMM.Reduce(local_aggr_dlc, total_aggr_dlc, op=MPI.SUM, root=0)
    COMM.Reduce(local_aggr_bins_contacts, total_aggr_bins_contacts, op=MPI.SUM, root=0)
    COMM.Reduce(local_aggr_bins_contacts_dloops_only, total_aggr_bins_contacts_dloops_only, op=MPI.SUM, root=0)

    # Gather all data frames
    all_df_actions_stats = COMM.gather(local_df_actions_stats, root=0)
    all_df_traj_stats = COMM.gather(local_df_traj_stats, root=0)
    all_df_recomb_stats = COMM.gather(local_df_recomb_stats, root=0)

    if RANK == 0:
        # Concatenate data frames
        df_stats_actions = pd.concat(all_df_actions_stats)
        df_stats_traj = pd.concat(all_df_traj_stats)
        df_stats_recomb = pd.concat(all_df_recomb_stats)

        # Process and save data frames
        attrs = zip([df_stats_actions, df_stats_traj, df_stats_recomb], ["actions", "trajectories", "recombination"])
        for df, attr in attrs:
            df = df.transpose()
            df.to_csv(join(records_dir, f"{filament_name}_{attr}_stats.tsv"), sep="\t", index=True, header=True)

        # Save & plot aggregated data
        aggr_args = {
            "dloops_dloops": total_aggr_dlc,
            "bins_contacts": total_aggr_bins_contacts,
            "bins_contacts_dloops_only": total_aggr_bins_contacts_dloops_only,
            "filament_name": np.array([filament_name]),
            "capture_every": np.array([capture_every]),
            "timepoints": np.array([timepoints]),
            "bins": np.array([bins_names]),
            "donors": np.array([donors_names])
        }

        np.savez_compressed(join(records_dir, f"{filament_name}_aggregated.npz"), **aggr_args)

        for convo in [0, 500, 1000, 2000, 3000, 4000]:
            plot.plot_aggregated_dlc(
                mat=total_aggr_dlc,
                donors=donors_names,
                filament_name=filament_name,
                outdir=plots_dir,
                convolution=convo,
                plot_format=plot_format
            )

        mats = [total_aggr_bins_contacts, total_aggr_bins_contacts_dloops_only]
        attrs = ["aggregated", "dloops_only"]
        for (mat, attr) in zip(mats, attrs):
            plot.plot_bins_heatmap(
                mat=mat,
                attr=attr,
                bins=bins_names,
                filament_name=filament_name,
                plots_dir=plots_dir,
                capture_every=capture_every,
                timepoints=timepoints,
                log_scale=True if n_cells > 200 else False,
                plot_format=plot_format
            )


if __name__ == "__main__":
    records_dir_ = "/home/nicolas/Documents/data/genomatch/outputs/IFB/LYS2-5625655973/70412816/records"
    plots_dir_ = "/home/nicolas/Documents/data/genomatch/outputs/IFB/LYS2-5625655973/70412816/plots"
    aggregate_and_plot(records_dir_, plots_dir_)
