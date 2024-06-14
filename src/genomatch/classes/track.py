import numpy as np
from numpy.typing import NDArray
from numpy import int64, float64
from os.path import join
import plotly.graph_objs as go
import pandas as pd

import genomatch.common.utils as utils
import genomatch.plot as plot


def _plot_aggregated_dlc(
        mat: NDArray[int64],
        donors: list[str],
        filament_name: str,
        plots_dir: str,
        timestep: int,
        width: int,
        height: int,
        convolution: bool = False
) -> None:

    for ii_d, donor in enumerate(donors):
        mat1d = mat[ii_d].astype(float64).copy()
        if convolution:
            mat1d = utils.smooth_data(mat1d, width=10)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(mat1d)) * timestep,
                y=mat1d,
                mode='lines',
                line=dict(color='darkgreen'),  # Setting the line color to dark green
                name=donor
            )
        )

        fig.update_layout(
            title=dict(text=f"Aggregated Dloop Capture on {donor}, "
                            f"probability of experimental detection according to crosslink density"
                            f"{', convoluted ' if convolution else ''} for {filament_name}",
                       font=dict(size=22)),
            xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
            yaxis_title=dict(text="Probability of detection", font=dict(size=22)),
            plot_bgcolor='white',  # Removing the gray background
            xaxis=dict(tickfont=dict(size=18)),
            yaxis=dict(tickfont=dict(size=18), ),
            width=width,
            height=height
        )

        output_path = join(plots_dir, f"{filament_name}_on_{donor}_aggregated.png")
        output_path = output_path.replace('.png', '_convoluted.png') if convolution else output_path
        fig.write_image(output_path, format="png")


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
    width = tracks[0].width
    height = tracks[0].height
    aggr_dlc: NDArray[int64] = np.zeros((n_donor, timepoints // timestep), dtype=float64)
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
    plot.plot_aggregated_dlc(
        mat_path=aggr_dlc_path, donors=donors, filament_name=filament_name,
        plots_dir=plots_dir, timestep=timestep, width=width, height=height
    )

    if n_cells >= 100:
        plot.plot_aggregated_dlc(
            mat_path=aggr_dlc_path, donors=donors, filament_name=filament_name,
            plots_dir=plots_dir, timestep=timestep, width=width, height=height, convolution=10
        )

    plot.plot_bins_heatmap(
        aggr_bins_mat_path=aggr_bins_contacts_all_path, attr="all", bins=bins, filament_name=filament_name,
        plots_dir=plots_dir, timestep=timestep, timepoints=timepoints, width=width,
        height=height, log_scale=log_scale, color_scale=color_scale, sieve=sieve
    )

    plot.plot_bins_heatmap(
        aggr_bins_mat_path=aggr_bins_contacts_dloops_path, attr="dloops", bins=bins, filament_name=filament_name,
        plots_dir=plots_dir, timestep=timestep, timepoints=timepoints, width=width,
        height=height, log_scale=log_scale, color_scale=color_scale, sieve=sieve
    )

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
    
    def __init__(self, cell_id: int, tp: int, ts: int, bins: list[str], donors: list[str]) -> None:
        self.id: int = cell_id
        self.timepoints: int = tp
        self.timestep: int = ts
        self.bins: list[str] = bins
        self.donors: list[str] = donors
        
        self.width: int = 1920
        self.height: int = 1080
        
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

    def set_resolution(self, quality: str, width: int, height: int) -> None:
        if quality is not None:
            if quality == "very_low":
                self.width = 1024
                self.height = 576
            elif quality == "low":
                self.width = 1366
                self.height = 768
            elif quality == "medium":
                self.width = 1600
                self.height = 900
            elif quality == "high":
                self.width = 1920
                self.height = 1080
        else:
            if width is not None:
                self.width = width
            if height is not None:
                self.height = height

    def save_matrix(self, out_dir: str, flt_name: str) -> None:
        path = join(out_dir, f"{flt_name}_track_cell_{self.id}.npz")
        np.savez_compressed(
            path,
            associations=self.associations,
            heterologies=self.heterologies,
            homologies=self.homologies,
            donors_dloops=self.donors_dloops,
            bins_contacts_all=self.bins_contacts_all,
            bins_contacts_dloops=self.bins_contacts_dloops,
        )

    def plot_trajectories(self, plots_dir: str, filament_name: str, filament_size: int) -> None:
        attr_list = ["associations", "heterologies", "homologies"]
        for attr in attr_list:
            plot.plot_trajectory(
                array=getattr(self, attr),
                timestep=self.timestep,
                uid=self.id,
                attr=attr,
                plots_dir=plots_dir,
                name=filament_name,
                size=filament_size,
                height=self.height,
                width=self.width
            )


class Occupancy(object):
    @classmethod
    def default(cls):
        return cls(n_tp=1, ts=1, flt_size=1, flt_name="")

    def __init__(
            self,
            n_tp: int,
            ts: int,
            flt_size: int,
            flt_name: str,
            width: int = 1920,
            height: int = 1080
    ):
        self._n_timepoints: int = n_tp
        self._timestep_capture: int = ts
        self._filament_size: int = flt_size
        self._filament_name: str = flt_name
        self._width: int = width
        self._height: int = height

        self.mat: NDArray[int64] = np.zeros((n_tp // ts, flt_size), dtype=int64)

    def save(self, c_id: int, records_dir: str, rad54mat: NDArray[int64], rdh54mat: NDArray[int64]) -> None:
        # save the occupancy matrix

        mat_name: str = f"{self._filament_name}_occupancy_matrix_cell_{c_id}.npz"
        path = join(records_dir, mat_name)
        np.savez_compressed(path, matrix=self.mat, rad54=rad54mat, rdh54=rdh54mat)

    def plot(self, c_id: int, records_dir: str, plot_dir: str) -> None:
        # plot the occupancy matrix
        mat_name: str = f"{self._filament_name}_occupancy_matrix_cell_{c_id}.npz"
        plot.plot_occupancy(
            mat_path=join(records_dir, mat_name),
            plot_dir=plot_dir,
            flt_name=self._filament_name,
            timestep=self._timestep_capture,
            c_id=c_id,
            height=self._height,
            width=self._width,
        )



