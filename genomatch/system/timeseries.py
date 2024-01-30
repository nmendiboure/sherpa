import numpy as np
from os.path import join
from plotly.subplots import make_subplots
import plotly.graph_objs as go

from typing import List, Optional


class Timeseries(object):

    @classmethod
    def default(cls):
        return cls(n_tp=1, ts=1, n_cells=1, name="", size=1, donors_names=[], bins_names=[])

    def __init__(self, n_tp: int, ts: int, n_cells: int, name: str, size: int, donors_names: List[str], bins_names: List[str]):
        self._n_timepoints: int = n_tp
        self._timestep_capture: int = ts
        self._n_cells: int = n_cells
        self._filament_name: str = name
        self._filament_size: int = size
        self._donors_names: List[str] = donors_names
        self._bins_names: List[str] = bins_names

        self._width: int = 1920
        self._height: int = 1080

        self._associations_matrix: np.ndarray = np.zeros(
            (self._n_cells, self._n_timepoints // self._timestep_capture), dtype=int)

        self._heterologies_matrix: np.ndarray = np.zeros(
            (self._n_cells, self._n_timepoints // self._timestep_capture), dtype=int)

        self._homologies_matrix: np.ndarray = np.zeros(
            (self._n_cells, self._n_timepoints // self._timestep_capture), dtype=int)

        self._population_timeseries: np.ndarray = np.zeros(
            (len(self._donors_names), self._n_timepoints // self._timestep_capture), dtype=float)

        self._bins_contacts_all: np.ndarray = np.zeros(
            (self._n_timepoints // self._timestep_capture, len(self._bins_names)), dtype=int)

        self._bins_contacts_dloops: np.ndarray = np.zeros(
            (self._n_timepoints // self._timestep_capture, len(self._bins_names)), dtype=int)

        self._dloops_sizes: np.ndarray = np.zeros(
            (self._n_timepoints // self._timestep_capture, len(self._bins_names)), dtype=float)

        self._dloops_count: np.ndarray = np.zeros(
            (self._n_timepoints // self._timestep_capture, len(self._bins_names)), dtype=float)

        self._occupancy_states: np.ndarray = np.zeros(
            (self._n_timepoints // self._timestep_capture, self._filament_size), dtype=int)

    """
    #############################
    #### Properties getters #####
    #############################
    """

    @property
    def associations(self) -> np.ndarray:
        return self._associations_matrix

    @property
    def heterologies(self) -> np.ndarray:
        return self._heterologies_matrix

    @property
    def homologies(self) -> np.ndarray:
        return self._homologies_matrix

    @property
    def aggregated_series(self) -> np.ndarray:
        return self._population_timeseries

    @property
    def bins_contacts_all(self) -> np.ndarray:
        return self._bins_contacts_all

    @property
    def bins_contacts_dloops(self) -> np.ndarray:
        return self._bins_contacts_dloops

    @property
    def dloops_sizes(self) -> np.ndarray:
        return self._dloops_sizes

    @property
    def dloops_count(self) -> np.ndarray:
        return self._dloops_count

    @property
    def occupancy_state(self) -> np.ndarray:
        return self._occupancy_states

    """
    #############################
    #### Properties setters #####
    #############################
    """
    
    @associations.setter
    def associations(self, value: np.ndarray) -> None:
        self._associations_matrix = value
        
    @heterologies.setter
    def heterologies(self, value: np.ndarray) -> None:
        self._heterologies_matrix = value
        
    @homologies.setter
    def homologies(self, value: np.ndarray) -> None:
        self._homologies_matrix = value
        
    @aggregated_series.setter
    def aggregated_series(self, value: np.ndarray) -> None:
        self._population_timeseries = value

    @bins_contacts_all.setter
    def bins_contacts_all(self, value: np.ndarray) -> None:
        self._bins_contacts_all = value
        
    @bins_contacts_dloops.setter
    def bins_contacts_dloops(self, value: np.ndarray) -> None:
        self._bins_contacts_dloops = value
        
    @dloops_sizes.setter
    def dloops_sizes(self, value: np.ndarray) -> None:
        self._dloops_sizes = value
        
    @dloops_count.setter
    def dloops_count(self, value: np.ndarray) -> None:
        self._dloops_count = value

    @occupancy_state.setter
    def occupancy_state(self, value: np.ndarray) -> None:
        self._occupancy_states = value

    """
    #############################
    ########## Methods ##########
    #############################
    """

    def set_resolution(self, quality: Optional[str], width: Optional[int], height: Optional[int]) -> None:
        if quality is not None:
            if quality == "low":
                self._width = 1366
                self._height = 768
            elif quality == "medium":
                self._width = 1600
                self._height = 900
            elif quality == "high":
                self._width = 1920
                self._height = 1080
        else:
            if width is not None:
                self._width = width
            if height is not None:
                self._height = height

    def save(self, attr: str, path: str, **kwargs) -> None:
        if not hasattr(self, attr):
            raise AttributeError(f"Timeseries object has no attribute {attr}")

        np.savez_compressed(path, matrix=getattr(self, attr), **kwargs)

    def reset_occupancy(self) -> None:
        self._occupancy_states = np.zeros(
            (self._n_timepoints // self._timestep_capture, self._filament_size), dtype=int)

    """
    ############################
    ######### Plotting #########
    ############################
    """

    def plot_trajectory(self, attr: str, plots_dir: str, n_plots: Optional[int] = 10):

        if not hasattr(self, attr):
            raise AttributeError(f"Timeseries object has no attribute {attr}")

        matrix = getattr(self, attr)
        matrix = matrix[:n_plots, :]

        for i, row in enumerate(matrix):
            output_path = join(plots_dir, "trajectories", f"{self._filament_name}_{attr}_{i}.html")

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=np.arange(len(row)),
                    y=row,
                    mode='lines',
                    name=f': {self._filament_name} cell {i}'
                )
            )

            fig.update_layout(
                title=dict(text=f"Trajectory of {self._filament_name}, cell {i}", font=dict(size=24)),
                xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
                yaxis_title=dict(text=f"{attr} count", font=dict(size=22)),
                xaxis=dict(
                    tickfont=dict(size=18)
                ),
                yaxis=dict(
                    tickfont=dict(size=18)
                ),
                width=self._width,
                height=self._height
            )

            fig.write_html(
                output_path, auto_open=False,
                include_plotlyjs='cdn', include_mathjax='cdn', full_html=False)

    def plot_aggregate(self, plots_dir: str):
        matrix: np.ndarray = self._population_timeseries
        output_path = join(plots_dir, "trajectories")

        for ii_d, donor in enumerate(self._donors_names):
            output_path = join(output_path, f"{self._filament_name}_on_{donor}_aggregated.html")
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=np.arange(matrix.shape[1]),
                    y=matrix[ii_d, :],
                    mode='lines',
                    name=donor
                )
            )

            fig.update_layout(
                title=dict(text=f"Aggregated Dloop Capture on {donor} for {self._filament_name}, "
                                f"probability of experimental\n detection according to crosslink density",
                           font=dict(size=22)),
                xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
                yaxis_title=dict(text="Probability of detection", font=dict(size=22)),
                xaxis=dict(
                    tickfont=dict(size=18)
                ),
                yaxis=dict(
                    tickfont=dict(size=18)
                ),
                width=self._width,
                height=self._height
            )

            fig.write_html(
                output_path, auto_open=False, include_plotlyjs='cdn', include_mathjax='cdn', full_html=False)

    def plot_occupancy_states(self, plots_dir: str, cell: int,  **kwargs):

        rad54_positions = kwargs.get("rad54_positions", np.array([]))
        rdh54_positions = kwargs.get("rdh54_positions", np.array([]))
        mat = self._occupancy_states

        prot54_positions = np.zeros(mat.shape[1], dtype="int16")
        prot54_positions[rad54_positions.ravel()] = 5
        prot54_positions[rdh54_positions.ravel()] = 6

        output_path = join(plots_dir, "traces", f"{self._filament_name}_occupancy_states_{cell}.html")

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
        y_data = np.full(len(non_zero_indices), 20)
        colors_data = [colors_prot54[pos] for pos in prot54_positions[non_zero_indices]]

        prot54_scatter = go.Scatter(
            x=x_data, y=y_data, mode='markers', marker=dict(color=colors_data, size=10), showlegend=False)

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

        fig.write_html(
            output_path, auto_open=False, include_plotlyjs='cdn', include_mathjax='cdn', full_html=False)

    def bins_heatmap(self, plots_dir: str, contact_type: str, color_scale: str,
                     sieve: Optional[float] = 0., log_scale: Optional[bool] = False):

        if contact_type == "all":
            file_pattern = "filament_bins_contacts_matrix"
            matrix = self._bins_contacts_all
            output_path = join(plots_dir, "heatmaps", f"{self._filament_name}_bins_contacts_all.html")

        elif contact_type == "dloop":
            file_pattern = "dloops_bins_contacts_matrix"
            matrix = self._bins_contacts_dloops
            output_path = join(plots_dir, "heatmaps", f"{self._filament_name}_bins_contacts_dloops.html")

        else:
            raise ValueError("Invalid contact_type. Choose either 'all' or 'dloop'.")

        matrix = matrix.astype(float)

        chr_colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
            '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94']

        f_name = self._filament_name
        matrix[matrix <= sieve] = np.nan
        z = matrix
        if log_scale:
            z_min = matrix.min().min()
            z_max = matrix.max().max()
            z = np.log10(matrix)
        else:
            z_min = None
            z_max = None

        x = self._bins_names
        y = np.arange(0, self._n_timepoints, self._timestep_capture)
        fig = make_subplots(
            rows=2, cols=1, row_heights=[0.97, 0.03], vertical_spacing=0.02,
            specs=[[{'type': 'heatmap'}], [{'type': 'bar'}]])

        heatmap = go.Heatmap(z=z, x=x, y=y, colorscale=color_scale, zmin=z_min, zmax=z_max, showscale=True)

        x_colors = []
        chr_ticks = []
        chr_ticks_pos = []
        prev_chr = None
        chr_start = 0

        for iib_, b in enumerate(self._bins_names):
            chr_num = int(b.split(":")[0]) - 1
            x_colors.append(chr_colors[chr_num % len(chr_colors)])
            if prev_chr != chr_num:
                if prev_chr is not None:
                    chr_ticks_pos.append((iib_ + chr_start) / 2)
                chr_ticks.append(chr_num)
                chr_start = iib_
                prev_chr = chr_num
        chr_ticks_pos.append((len(self._bins_names) + chr_start) / 2)

        color_bar = go.Bar(
            x=self._bins_names,
            y=[1] * len(self._bins_names),
            marker=dict(color=x_colors, line=dict(width=0)),
            showlegend=False,
            hoverinfo='none'
        )

        fig.add_trace(heatmap, row=1, col=1)
        fig.add_trace(color_bar, row=2, col=1)
        fig['layout']['yaxis']['autorange'] = "reversed"

        fig.update_layout(
            title=dict(text=f"{f_name} {contact_type} contacts per chromosome bins over time", font=dict(size=42)),
            yaxis_title=dict(text="Time (no. unit)", font=dict(size=36)),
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
            width=self._width,
            height=self._height,)

        fig.write_html(
            output_path, auto_open=False, include_plotlyjs='cdn', include_mathjax='cdn', full_html=False)

    def dloops_barplots(self, plots_dir: str, sieve: Optional[float] = 0.):
        chr_colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
            '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94']

        counts = self._dloops_count.astype(float)
        sizes = self._dloops_sizes.astype(float)
        counts[counts <= sieve] = np.nan
        sizes[sizes <= sieve] = np.nan

        fig1 = go.Figure()
        fig2 = go.Figure()

        output_path1 = join(plots_dir, "barplots", f"{self._filament_name}_dloops_count.html")
        output_path2 = join(plots_dir, "barplots", f"{self._filament_name}_dloops_avg_size.html")

        for ii_b, bin_ in enumerate(self._bins_names):
            if counts[:, ii_b].sum() > 0:
                ii_c = int(bin_.split(":")[0]) - 1
                fig1.add_trace(
                    go.Bar(
                        x=np.arange(0, self._n_timepoints, self._timestep_capture),
                        y=counts[:, ii_b],
                        name=bin_,
                        marker_color=chr_colors[ii_c % len(chr_colors)]))

                fig2.add_trace(
                    go.Bar(
                        x=np.arange(0, self._n_timepoints, self._timestep_capture),
                        y=sizes[:, ii_b],
                        name=bin_,
                        marker_color=chr_colors[ii_c % len(chr_colors)]))

        fig1.update_layout(
            title=f'{self._filament_name} count of dloops made per bin',
            xaxis_title='Bins',
            yaxis_title="Count",
            barmode='group',
            height=self._height,
            width=self._width)

        fig2.update_layout(
            title=f'{self._filament_name} average size of dloops made per bin',
            xaxis_title='Bins',
            yaxis_title="avg size (bp)",
            barmode='group',
            height=self._height,
            width=self._width)

        fig1.write_html(
            output_path1, auto_open=False, include_plotlyjs='cdn', include_mathjax='cdn', full_html=False)
        fig2.write_html(
            output_path2, auto_open=False, include_plotlyjs='cdn', include_mathjax='cdn', full_html=False)
