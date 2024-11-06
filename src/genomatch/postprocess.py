import os
import yaml
import numpy as np
import pandas as pd
from mpi4py import MPI
from os.path import join
import genomatch.plot as plot
from numpy import int64, float64

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

HOMOLOGY_SEARCH_COLS = [
    "associations_count",
    "10%_homologous_timepoint",
    "25%_homologous_timepoint",
    "50%_homologous_timepoint",
    "dloops_count",
    "dloops_homologous_count",
    "1st_dloop_timepoint",
    "1st_dloop_homologous_timepoint",
    "dloops_heterologous_average_size",
    "dloops_homologous_average_size",
    "koff1_disruptions_count",
    "koff2_disruptions_count",
]

RECOMB_COLS = [
    "recombination_trigger_timepoint",
    "recombination_location",
    "recombination_donor"
]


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


def aggregate_and_plot(records_dir: str, plots_dir: str, plot_format: str = "png") -> None:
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
    local_aggr_dlc = np.zeros((n_donors, timepoints // capture_every), dtype=float64)
    local_aggr_bins_contacts = np.zeros((timepoints // capture_every, n_bins), dtype=int64)
    local_aggr_bins_contacts_dloops_only = np.zeros((timepoints // capture_every, n_bins), dtype=int64)

    # Local data frames (proper to each process)
    local_df_stats_hs = pd.DataFrame(columns=HOMOLOGY_SEARCH_COLS)
    local_df_stats_recomb = pd.DataFrame(columns=RECOMB_COLS)

    for c in local_cells:
        # track about trajectory and occupancy
        npz_traj_path = join(records_dir, f"{filament_name}_track_traj_cell_{c}.npz")
        npz_traj = np.load(npz_traj_path, allow_pickle=True)

        local_aggr_dlc += npz_traj["donors_dloops"]
        local_aggr_bins_contacts += npz_traj["bins_contacts"]
        local_aggr_bins_contacts_dloops_only += npz_traj["bins_contacts_dloops_only"]

        if c in single_cell_to_plot:
            plot.plot_trajectories(npz_traj, plots_dir, plot_format)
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
        hs_data_stats = [stats.get(key, np.nan) if stats.get(key) != -1 else np.nan for key in HOMOLOGY_SEARCH_COLS]
        recomb_data_stats = [stats.get(col, np.nan) if stats.get(col) != -1 else np.nan for col in RECOMB_COLS]

        local_df_stats_hs.loc[c] = hs_data_stats
        local_df_stats_recomb.loc[c] = recomb_data_stats

    COMM.Barrier()

    # Reduce arrays with MPI.SUM (aggregate np data)
    total_aggr_dlc = np.zeros_like(local_aggr_dlc) if RANK == 0 else None
    total_aggr_bins_contacts = np.zeros_like(local_aggr_bins_contacts) if RANK == 0 else None
    total_aggr_bins_contacts_dloops_only = np.zeros_like(local_aggr_bins_contacts_dloops_only) if RANK == 0 else None

    COMM.Reduce(local_aggr_dlc, total_aggr_dlc, op=MPI.SUM, root=0)
    COMM.Reduce(local_aggr_bins_contacts, total_aggr_bins_contacts, op=MPI.SUM, root=0)
    COMM.Reduce(local_aggr_bins_contacts_dloops_only, total_aggr_bins_contacts_dloops_only, op=MPI.SUM, root=0)

    # Gather all data frames
    all_df_stats_hs = COMM.gather(local_df_stats_hs, root=0)
    all_df_stats_recomb = COMM.gather(local_df_stats_recomb, root=0)

    if RANK == 0:
        # Concatenate data frames
        df_stats_hs = pd.concat(all_df_stats_hs)
        df_stats_recomb = pd.concat(all_df_stats_recomb)

        # Process and save data frames
        df_stats_t_hs = df_stats_hs.transpose()
        df_stats_t_hs.to_csv(join(records_dir, f"{filament_name}_homology_search_stats.tsv"), sep="\t", index=True, header=True)

        df_summary = df_stats_hs.describe().transpose()[["mean", "50%", "std"]].rename(columns={"50%": "median"})
        df_summary.to_csv(join(records_dir, f"{filament_name}_homology_search_summary.tsv"), sep="\t", index=True, header=True)

        df_stats_t_recomb = df_stats_recomb.transpose()
        df_stats_t_recomb.to_csv(join(records_dir, f"{filament_name}_recombination_stats.tsv"), sep="\t", index=True, header=True)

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

        for convo in [0, 5, 10, 20, 30, 40]:
            plot.plot_aggregated_dlc(
                mat=total_aggr_dlc,
                donors=donors_names,
                capture_every=capture_every,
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
    records_dir_ = "/home/nicolas/Documents/data/genomatch/outputs/LYS2_18-06-2024_17-15-54/2.0e-02_5.0e-02_1.0e-04_1.0e-05_1.0e-05_2.0e-03_2.0e-03_50_3_1_1/records"
    plots_dir_ = "/home/nicolas/Documents/data/genomatch/outputs/LYS2_18-06-2024_17-15-54/2.0e-02_5.0e-02_1.0e-04_1.0e-05_1.0e-05_2.0e-03_2.0e-03_50_3_1_1/plots"
    aggregate_and_plot(records_dir_, plots_dir_)
