import numpy as np
import pandas as pd
from numpy import int64, float64
from os.path import join
import os
import yaml
import genomatch.plot as plot


def get_information_from_records(records_dir: str) -> tuple[list[str], list[str], int, int, str, int]:
    npz_files = [f for f in sorted(os.listdir(records_dir)) if "track_traj" in f and f.endswith(".npz")]
    if len(npz_files) == 0:
        raise FileNotFoundError(f"No trajectory files found in {records_dir}")
    one_npz = np.load(join(records_dir, npz_files[0]), allow_pickle=True)
    bins_names = one_npz["bins"]
    donors_names = one_npz["donors"]
    timepoints = one_npz["timepoints"][0]
    timestep = one_npz["timestep"][0]
    filament_name = one_npz["filament_name"][0]
    filament_size = one_npz["filament_size"][0]
    return bins_names, donors_names, timepoints, timestep, filament_name, filament_size


def get_all_cells_ids(records_dir: str) -> tuple[list[int], list[int]]:
    list_files = os.listdir(records_dir)
    yaml_files = [f for f in list_files if f.endswith(".yaml")]
    cells_list = sorted([int(f.split("_")[-1].split(".")[0]) for f in yaml_files])
    single_cell_to_plot = sorted([int(f.split("_")[-1].split(".")[0]) for f in list_files if "occupancy_matrix" in f])
    return cells_list, single_cell_to_plot


def aggregate_and_plot(records_dir: str, plots_dir: str):
    if not os.path.exists(records_dir):
        raise FileNotFoundError(f"Records directory {records_dir} not found.")

    bins_names, donors_names, timepoints, timestep, filament_name, filament_size = get_information_from_records(records_dir)
    n_bins = len(bins_names)
    n_donors = len(donors_names)

    cells_list, single_cell_to_plot = get_all_cells_ids(records_dir)
    n_cells = len(cells_list)

    aggr_dlc: np.array(float64) = np.zeros((n_donors, timepoints // timestep), dtype=float64)
    aggr_bins_contacts_all: np.array(int64) = np.zeros((timepoints // timestep, n_bins), dtype=int64)
    aggr_bins_contacts_dloops: np.array(int64) = np.zeros((timepoints // timestep, n_bins), dtype=int64)

    homology_search_cols = [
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

    recomb_cols = [
        "recombination_trigger_timepoint",
        "recombination_location",
        "recombination_donor"
    ]

    df_stats_hs = pd.DataFrame(columns=homology_search_cols)
    df_stats_recomb = pd.DataFrame(index=range(n_cells), columns=recomb_cols)

    for c in cells_list:
        # track about trajectory and occupancy
        npz_traj_path = join(records_dir, f"{filament_name}_track_traj_cell_{c}.npz")
        npz_traj = np.load(npz_traj_path, allow_pickle=True)

        aggr_dlc += npz_traj["donors_dloops"]
        aggr_bins_contacts_all += npz_traj["bins_contacts_all"]
        aggr_bins_contacts_dloops += npz_traj["bins_contacts_dloops"]

        if c in single_cell_to_plot:
            plot.plot_trajectories(npz_traj, plots_dir)
            npz_occu_path = join(records_dir, f"{filament_name}_occupancy_matrix_cell_{c}.npz")
            npz_occu = np.load(npz_occu_path, allow_pickle=True)
            plot.plot_occupancy_npz(npz_occu, plots_dir)
            del npz_occu
        del npz_traj

        # track about recombination and homology search stats
        yaml_stats_path = join(records_dir, f"{filament_name}_track_stats_cell_{c}.yaml")
        stats = yaml.safe_load(open(yaml_stats_path, 'r'))
        data_stats: np.array(float) = np.zeros(len(homology_search_cols), dtype=float64)
        for k, key in enumerate(homology_search_cols):
            value = stats.get(key)
            if value == -1:
                value = np.nan
            data_stats[k] = value
        df_stats_hs.loc[c] = data_stats

        for col in recomb_cols:
            if stats[col] == -1 or stats[col] == "":
                df_stats_recomb.loc[c, col] = np.nan
            else:
                df_stats_recomb.loc[c, col] = stats[col]

    df_stats_t_hs = df_stats_hs.transpose()
    df_stats_t_hs.to_csv(join(records_dir, f"{filament_name}_homology_search_stats.tsv"), sep="\t",
                         index=True, header=True)

    df_summary = pd.DataFrame(index=homology_search_cols, columns=["mean", "median", "std"])
    df_summary["mean"] = df_stats_hs.mean().to_list()
    df_summary["median"] = df_stats_hs.median().to_list()
    df_summary["std"] = df_stats_hs.std().to_list()
    df_summary.to_csv(join(records_dir, f"{filament_name}_homology_search_summary.tsv"), sep="\t",
                      index=True, header=True)

    df_stats_t_recomb = df_stats_recomb.transpose()
    df_stats_t_recomb.to_csv(join(records_dir, f"{filament_name}_recombination_stats.tsv"), sep="\t",
                             index=True, header=True)

    aggr_args = {
        "dloops_dloops": aggr_dlc,
        "bins_contacts_all": aggr_bins_contacts_all,
        "bins_contacts_dloops": aggr_bins_contacts_dloops,
        "filament_name": np.array([filament_name]),
        "timestep": np.array([timestep]),
        "timepoints": np.array([timepoints]),
        "bins": np.array([bins_names]),
        "donors": np.array([donors_names])
    }

    np.savez_compressed(join(records_dir, f"{filament_name}_aggregated.npz"), **aggr_args)

    for convo in [0, 5, 10, 15, 20, 25]:
        plot.plot_aggregated_dlc(
            mat=aggr_dlc,
            donors=donors_names,
            timestep=timestep,
            filament_name=filament_name,
            outdir=plots_dir,
            convolution=convo
        )

    for (mat, attr) in zip([aggr_bins_contacts_all, aggr_bins_contacts_dloops], ["all", "dloops"]):
        plot.plot_bins_heatmap(
            mat=mat,
            attr=attr,
            bins=bins_names,
            filament_name=filament_name,
            plots_dir=plots_dir,
            timestep=timestep,
            timepoints=timepoints,
        )


if __name__ == "__main__":
    records_dir = "/home/nicolas/Documents/data/genomatch/outputs/LYS2_18-06-2024_17-15-54/2.0e-02_5.0e-02_1.0e-04_1.0e-05_1.0e-05_2.0e-03_2.0e-03_50_3_1_1/records"
    plots_dir = "/home/nicolas/Documents/data/genomatch/outputs/LYS2_18-06-2024_17-15-54/2.0e-02_5.0e-02_1.0e-04_1.0e-05_1.0e-05_2.0e-03_2.0e-03_50_3_1_1/plots"
    aggregate_and_plot(records_dir, plots_dir)
