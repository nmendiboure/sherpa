import numpy as np
from numpy.typing import NDArray
from numpy import int64, float64
from os.path import join
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import pandas as pd

import genomatch.common.utils as utils

chr_colors = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
    '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94'
]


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
            xaxis=dict(
                tickfont=dict(size=18),
                showgrid=True,  # Adding a subtle grid
                gridcolor='lightgray'  # Subtle grid color
            ),
            yaxis=dict(
                tickfont=dict(size=18),
                showgrid=True,  # Adding a subtle grid
                gridcolor='lightgray'  # Subtle grid color
            ),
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

    # TODO : save np compressed files

    _plot_aggregated_dlc(aggr_dlc, donors, filament_name, plots_dir, timestep, width, height)
    if len(tracks) >= 10:
        _plot_aggregated_dlc(aggr_dlc, donors, filament_name, plots_dir, timestep, width, height, convolution=True)

    # PLot contacts made by bins over time, all contacts and dloops contacts only
    matrix_list = [aggr_bins_contacts_all, aggr_bins_contacts_dloops]
    modes = ["all", "dloops"]
    for ii, mat in enumerate(matrix_list):
        mat = mat.astype(float64)
        mat[mat <= sieve] = np.nan
        z = mat
        if log_scale:
            z_min = mat.min().min()
            z_max = mat.max().max()
            z = np.log10(mat)
        else:
            z_min = None
            z_max = None

        x = bins
        y = np.arange(0, timepoints, timestep)
        fig = make_subplots(
            rows=2, cols=1, row_heights=[0.97, 0.03], vertical_spacing=0.02,
            specs=[[{'type': 'heatmap'}], [{'type': 'bar'}]]
        )

        heatmap = go.Heatmap(z=z, x=x, y=y, colorscale=color_scale, zmin=z_min, zmax=z_max, showscale=True)

        x_colors = []
        chr_ticks = []
        chr_ticks_pos = []
        prev_chr = None
        chr_start = 0

        for iib_, b in enumerate(bins):
            chr_num = int(b.split(":")[0]) - 1
            x_colors.append(chr_colors[chr_num % len(chr_colors)])
            if prev_chr != chr_num:
                if prev_chr is not None:
                    chr_ticks_pos.append((iib_ + chr_start) / 2)
                chr_ticks.append(chr_num)
                chr_start = iib_
                prev_chr = chr_num
        chr_ticks_pos.append((n_bins + chr_start) / 2)

        color_bar = go.Bar(
            x=bins,
            y=[1] * n_bins,
            marker=dict(color=x_colors, line=dict(width=0)),
            showlegend=False,
            hoverinfo='none'
        )

        fig.add_trace(heatmap, row=1, col=1)
        fig.add_trace(color_bar, row=2, col=1)
        fig['layout']['yaxis']['autorange'] = "reversed"

        fig.update_layout(
            title=dict(text=f"{filament_name} {modes[ii]} contacts per chromosome bins over time", font=dict(size=26)),
            yaxis_title=dict(text="Time (no. unit)", font=dict(size=24)),
            xaxis=dict(
                showticklabels=False,
                tickvals=chr_ticks_pos,
                ticktext=[f"chr{i + 1}" for i in chr_ticks]
            ),
            xaxis2=dict(
                tickmode="array",
                tickvals=chr_ticks_pos,
                ticktext=[f"chr{i + 1}" for i in chr_ticks],
                tickfont=dict(size=16)
            ),
            yaxis=dict(
                tickfont=dict(size=15)
            ),
            yaxis2=dict(
                showticklabels=False,
            ),
            xaxis_showgrid=False,
            yaxis_showgrid=False,
            width=width,
            height=height
        )

        output_path = join(plots_dir, f"{filament_name}_bins_contacts_{modes[ii]}.png")
        fig.write_image(output_path, format="png")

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

    def plot_trajectories(self, plots_dir: str, filament_name: str) -> None:

        self._plot_trajectory("associations", plots_dir, filament_name)
        self._plot_trajectory("heterologies", plots_dir, filament_name)
        self._plot_trajectory("homologies", plots_dir, filament_name)

    def _plot_trajectory(self, attr: str, plots_dir: str, name: str) -> None:
        if not hasattr(self, attr):
            raise AttributeError(f"Timeseries object has no attribute {attr}")

        output_path = join(plots_dir, f"{name}_{attr}_{self.id}.png")
        array = getattr(self, attr)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(array)) * self.timestep,
                y=array,
                mode='lines',
                line=dict(color='blue'),  # Setting the line color to blue
                name=f': {name} cell {self.id}'
            )
        )

        fig.update_layout(
            title=dict(text=f"Trajectory of {name}, cell {self.id}", font=dict(size=24)),
            xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
            yaxis_title=dict(text=f"{attr} count", font=dict(size=22)),
            plot_bgcolor='white',  # Removing the gray background
            xaxis=dict(
                tickfont=dict(size=18),
                showgrid=True,  # Adding a subtle grid
                gridcolor='lightgray'  # Subtle grid color
            ),
            yaxis=dict(
                tickfont=dict(size=18),
                showgrid=True,  # Adding a subtle grid
                gridcolor='lightgray'  # Subtle grid color
            ),
            width=self.width,
            height=self.height
        )

        fig.write_image(output_path, format="png")


class Occupancy(object):
    @classmethod
    def default(cls):
        return cls(n_tp=1, ts=1, size=1)

    def __init__(self, n_tp: int, ts: int, size: int, width: int = 1920, height: int = 1080):
        self._n_timepoints: int = n_tp
        self._timestep_capture: int = ts
        self._filament_size: int = size
        self._width: int = width
        self._height: int = height

        self.mat: NDArray[int64] = np.zeros((n_tp // ts, size), dtype=int64)

    def save(
            self, out_dir: str,
            flt_name: str,
            c_id: int,
            **kwargs
    ) -> None:

        # save the occupancy matrix
        path = join(out_dir, f"{flt_name}_occupancy_matrix_cell_{c_id}.npz")
        np.savez_compressed(path, matrix=self.mat, **kwargs)

    def plot(
            self,
            plot_dir: str,
            flt_name: str,
            c_id: int,
            **kwargs
    ) -> None:

        mat = self.mat

        rad54_positions = kwargs.get("rad54mat", np.array([]))
        rdh54_positions = kwargs.get("rdh54mat", np.array([]))

        prot54_positions = np.zeros(mat.shape[1], dtype="int16")
        prot54_positions[rad54_positions.ravel()] = 5
        prot54_positions[rdh54_positions.ravel()] = 6

        output_path = join(plot_dir, f"{flt_name}_occupancy_states_cell_{c_id}.png")

        colors_mat_all = {
            0: 'rgb(240,240,240)',
            1: 'rgb(135,206,235)',
            2: 'rgb(144,238,144)',
            3: 'rgb(0,0,200)',
            4: 'rgb(0,100,0)'
        }
        colors_prot54 = {
            5: 'rgb(178,34,34)',
            6: 'rgb(255,127,80)'
        }

        colors_mat = {k: v for k, v in colors_mat_all.items() if k in np.unique(mat)}
        heatmap_data = go.Heatmap(
            z=mat,
            colorscale=[[i / np.max(mat), c] for i, c in colors_mat.items()],
            showscale=False
        )

        non_zero_indices = np.nonzero(prot54_positions)[0]
        x_data = non_zero_indices
        y_data = np.full(len(non_zero_indices), 0)
        colors_data = [colors_prot54[pos] for pos in prot54_positions[non_zero_indices]]

        prot54_scatter = go.Scatter(
            x=x_data, y=y_data, mode='markers', marker=dict(color=colors_data, size=14), showlegend=False)

        fig = go.Figure(data=[heatmap_data, prot54_scatter])
        fig.update_layout(
            title='Position state evolution over time',
            xaxis_title='Position',
            yaxis_title='Time',
            width=self._width,
            height=self._height,
            margin=dict(l=60, r=50, t=100, b=50)
        )

        fig.update_xaxes(range=[0, mat.shape[1]], tickfont=dict(size=12))
        y_range = [mat.shape[0], 0]
        y_tickvals = np.arange(0, mat.shape[0], 100)[::-1]
        y_ticktext = np.array([str(i * self._timestep_capture) for i in y_tickvals])
        fig.update_yaxes(
            range=y_range,
            tickmode='array',
            tickvals=y_tickvals,
            ticktext=y_ticktext,
            tickfont=dict(size=12))

        legend_x, legend_y = 0.3, 1.04
        square_size = 0.015
        gap = 0.03

        all_colors = colors_mat | colors_prot54
        for i, (state, color) in enumerate(all_colors.items()):
            fig.add_shape(type="rect",
                          x0=legend_x + i * (square_size + gap + 0.05),
                          x1=legend_x + square_size + i * (square_size + gap + 0.05),
                          y0=legend_y, y1=legend_y + square_size,
                          xref="paper", yref="paper",
                          fillcolor=color,
                          line=dict(width=0))

            fig.add_shape(type="rect",
                          x0=legend_x + i * (square_size + gap + 0.05),
                          x1=legend_x + square_size + i * (square_size + gap + 0.05),
                          y0=legend_y, y1=legend_y + square_size,
                          xref="paper", yref="paper",
                          fillcolor=color,
                          line=dict(color="black", width=1))

            fig.add_annotation(x=legend_x + i * (square_size + gap + 0.05),
                               y=legend_y,
                               xref="paper", yref="paper",
                               text={0: "Free site",
                                     1: "Heterologous, not invaded",
                                     2: "Homologous, not invaded",
                                     3: "Heterologous, invaded",
                                     4: "Homologous, invaded",
                                     5: "RAD54",
                                     6: "RDH54"}[state],
                               showarrow=False,
                               xanchor="left",
                               font=dict(size=14, family="Arial Bold"))

        fig.write_image(output_path, format="png")
