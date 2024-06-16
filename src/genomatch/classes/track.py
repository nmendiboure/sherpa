import numpy as np
from numpy.typing import NDArray
from numpy import int64, float64
from os.path import join
import pandas as pd
import yaml

import pickle


def merge_tracks(
        tracks: dict[int, "SingleTrack"],
        filament_name: str,
        records_dir: str,
        plots_dir: str,
        sieve: float = 0.,
        log_scale: bool = False,
        color_scale: str = "Viridis",
) -> None:

    n_cells = len(tracks)
    donors = tracks[0].donors
    n_donor = len(donors)
    bins = tracks[0].bins
    n_bins = len(bins)
    timepoints = tracks[0].timepoints
    timestep = tracks[0].timestep
    aggr_dlc: NDArray[float64] = np.zeros((n_donor, timepoints // timestep), dtype=float64)
    aggr_bins_contacts_all: NDArray[int64] = np.zeros((timepoints // timestep, n_bins), dtype=int64)
    aggr_bins_contacts_dloops: NDArray[int64] = np.zeros((timepoints // timestep, n_bins), dtype=int64)

    for ii, track in tracks.items():
        aggr_dlc += track.donors_dloops
        aggr_bins_contacts_all += track.bins_contacts_all
        aggr_bins_contacts_dloops += track.bins_contacts_dloops

    # get percentage of detection
    aggr_dlc = aggr_dlc / n_cells * 100

    # save the aggregated dlc matrix
    aggr_dlc_path = join(records_dir, f"{filament_name}_aggregated_dlc.npz")
    aggr_bins_contacts_all_path = join(records_dir, f"{filament_name}_aggregated_bins_contacts_all.npz")
    aggr_bins_contacts_dloops_path = join(records_dir, f"{filament_name}_aggregated_bins_contacts_dloops.npz")
    np.savez_compressed(aggr_dlc_path, matrix=aggr_dlc)
    np.savez_compressed(aggr_bins_contacts_all_path, matrix=aggr_bins_contacts_all)
    np.savez_compressed(aggr_bins_contacts_dloops_path, matrix=aggr_bins_contacts_dloops)

    # plot.plot_aggregated_dlc(
    #     mat_path=aggr_dlc_path, donors=donors, filament_name=filament_name,
    #     plots_dir=plots_dir, timestep=timestep
    # )
    #
    # if n_cells >= 100:
    #     plot.plot_aggregated_dlc(
    #         mat_path=aggr_dlc_path, donors=donors, filament_name=filament_name,
    #         plots_dir=plots_dir, timestep=timestep, convolution=10
    #     )
    #
    # plot.plot_bins_heatmap(
    #     aggr_bins_mat_path=aggr_bins_contacts_all_path, attr="all", bins=bins, filament_name=filament_name,
    #     plots_dir=plots_dir, timestep=timestep, timepoints=timepoints,
    #     log_scale=log_scale, color_scale=color_scale, sieve=sieve
    # )

    # Aggregate and summarize the records
    # homology search relative data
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
    df = pd.DataFrame(columns=homology_search_cols)
    for c, track in tracks.items():
        data: np.array(float) = np.zeros(len(homology_search_cols), dtype=float64)
        for k, key in enumerate(homology_search_cols):
            value = track.record.get(key)
            if value == -1:
                value = np.nan
            data[k] = value
        df.loc[c] = data

    df_t = df.transpose()
    df_t.to_csv(join(records_dir, f"{filament_name}_records.tsv"), sep="\t", index=True, header=True)

    df_summary = pd.DataFrame(index=homology_search_cols, columns=["mean", "median", "std"])
    df_summary["mean"] = df.mean().to_list()
    df_summary["median"] = df.median().to_list()
    df_summary["std"] = df.std().to_list()
    df_summary.to_csv(join(records_dir, f"{filament_name}_records_summary.tsv"), sep="\t", index=True, header=True)

    # Aggregate and summarize the records
    # recombination relative data
    cols = ["recombination_trigger_timepoint", "recombination_location", "recombination_donor"]
    df_recomb = pd.DataFrame(index=range(len(tracks)), columns=cols)

    for c, track in tracks.items():
        for col in cols:
            if track.record[col] == -1 or track.record[col] == "":
                df_recomb.loc[c, col] = np.nan
            else:
                df_recomb.loc[c, col] = track.record[col]

    df_t_recomb = df_recomb.transpose()
    df_t_recomb.to_csv(
        join(records_dir, f"{filament_name}_recombination_records.tsv"), sep="\t", index=True, header=True)


class SingleTrack(object):
    
    def __init__(
            self,
            cell_id: int,
            fil_name: str,
            fil_size: int,
            tp: int,
            ts: int,
            bins: list[str],
            donors: list[str]
    ) -> None:
        self.id: int = cell_id
        self.filament_name: str = fil_name
        self.filament_size: int = fil_size
        self.timepoints: int = tp
        self.timestep: int = ts
        self.bins: list[str] = bins
        self.donors: list[str] = donors

        self.associations: NDArray[int64] = np.zeros(tp // ts, dtype=int64)
        self.heterologies: NDArray[int64] = np.zeros(tp // ts, dtype=int64)
        self.homologies: NDArray[int64] = np.zeros(tp // ts, dtype=int64)
        self.donors_dloops: NDArray[int64] = np.zeros((len(donors), tp // ts), dtype=float64)
        
        self.bins_contacts_all: NDArray[int64] = np.zeros((tp // ts, len(bins)), dtype=int64)
        self.bins_contacts_dloops: NDArray[int64] = np.zeros((tp // ts, len(bins)), dtype=int64)

        # TODO : find a way to records dloop information as matrix

        self.record: dict[str, any] = {
            "associations_count": 0,
            "associations_homologous_count": 0,
            "10%_homologous_timepoint": -1,
            "25%_homologous_timepoint": -1,
            "50%_homologous_timepoint": -1,
            "dloops_count": 0,
            "dloops_homologous_count": 0,
            "1st_dloop_timepoint": -1,
            "1st_dloop_homologous_timepoint": -1,
            "dloops_heterologous_average_size": 0.,
            "dloops_homologous_average_size": 0.,
            "koff1_disruptions_count": 0,
            "koff2_disruptions_count": 0,
            "recombination_trigger_timepoint": -1,
            "recombination_location": "",
            "recombination_donor": "",
        }
        
    def avg_dloops_sizes(self) -> None:
        homologous_count = self.record["dloops_homologous_count"]
        heterologous_count = self.record["dloops_count"] - homologous_count
        avg_homologous_size = self.record["dloops_homologous_average_size"]
        avg_heterologous_size = self.record["dloops_heterologous_average_size"]
        if homologous_count > 0:
            avg_homologous_size /= homologous_count
            self.record["dloops_homologous_average_size"] = round(float(avg_homologous_size), 3)

        if heterologous_count > 0:
            avg_heterologous_size = avg_heterologous_size / heterologous_count
            self.record["dloops_heterologous_average_size"] = round(float(avg_heterologous_size), 3)

    def save(self, out_dir: str) -> None:
        npz_path = join(out_dir, f"{self.filament_name}_track_traj_cell_{self.id}.npz")
        args = {
            "associations": self.associations,
            "heterologies": self.heterologies,
            "homologies": self.homologies,
            "donors_dloops": self.donors_dloops,
            "bins_contacts_all": self.bins_contacts_all,
            "bins_contacts_dloops": self.bins_contacts_dloops,
            "filament_size": np.array([self.filament_size]),
            "filament_name": np.array([self.filament_name]),
            "cell_id": np.array([self.id]),
            "timepoints": np.array([self.timepoints]),
            "timestep": np.array([self.timestep]),
            "bins": np.array(self.bins),
            "donors": np.array(self.donors),
        }

        np.savez_compressed(npz_path, **args)

        # export records as yaml file
        yaml_path = join(out_dir, f"{self.filament_name}_track_stats_cell_{self.id}.yaml")
        with open(yaml_path, "w") as f:
            yaml.dump(self.record, f, default_flow_style=False)


class Occupancy(object):
    @classmethod
    def default(cls):
        return cls(n_tp=1, ts=1, flt_size=1, flt_name="")

    def __init__(
            self,
            n_tp: int,
            ts: int,
            flt_size: int,
            flt_name: str
    ):
        self._n_timepoints: int = n_tp
        self._timestep_capture: int = ts
        self._filament_size: int = flt_size
        self._filament_name: str = flt_name

        self.mat: NDArray[int64] = np.zeros((n_tp // ts, flt_size), dtype=int64)

    def save(self, c_id: int, records_dir: str, rad54mat: NDArray[int64], rdh54mat: NDArray[int64]) -> None:
        # save the occupancy matrix
        npz_name: str = f"{self._filament_name}_occupancy_matrix_cell_{c_id}.npz"
        matrix = {
            "occupancy": self.mat,
            "rad54": rad54mat,
            "rdh54": rdh54mat,
            "filament_size": np.array([self._filament_size]),
            "filament_name": np.array([self._filament_name]),
            "cell_id": np.array([c_id]),
            "timepoints": np.array([self._n_timepoints]),
            "timestep": np.array([self._timestep_capture]),
        }
        npz_path = join(records_dir, npz_name)
        np.savez_compressed(npz_path, **matrix)
