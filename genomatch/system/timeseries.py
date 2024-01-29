import re
import numpy as np
import pandas as pd
from os import listdir
from os.path import join
from plotly.subplots import make_subplots
from collections import defaultdict
from itertools import islice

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

        self._associations_matrix: np.ndarray = np.zeros(
            (self._n_cells, self._n_timepoints // self._timestep_capture), dtype=int)
        self._heterologies_matrix: np.ndarray = np.zeros(
            (self._n_cells, self._n_timepoints // self._timestep_capture), dtype=int)
        self._homologies_matrix: np.ndarray = np.zeros(
            (self._n_cells, self._n_timepoints // self._timestep_capture), dtype=int)
        self._population_timeseries: np.ndarray = np.zeros(
            (len(self._donors_names), self._n_timepoints // self._timestep_capture), dtype=int)
        self._occupancy_states: np.ndarray = np.zeros(
            (self._n_timepoints // self._timestep_capture, self._filament_size), dtype=int)
        self._bins_contacts_all: np.ndarray = np.zeros(
            (len(self._bins_names), self._n_timepoints // self._timestep_capture), dtype=int)
        self._bins_contacts_dloops: np.ndarray = np.zeros(
            (len(self._bins_names), self._n_timepoints // self._timestep_capture), dtype=int)
        self._dloops_sizes: np.ndarray = np.zeros(
            (self._n_timepoints // self._timestep_capture, len(self._bins_names)), dtype=int)
        self._dloops_count: np.ndarray = np.zeros(
            (self._n_timepoints // self._timestep_capture, len(self._bins_names)), dtype=int)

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
    def occupancy_state(self) -> np.ndarray:
        return self._occupancy_states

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

    @occupancy_state.setter
    def occupancy_state(self, value: np.ndarray) -> None:
        self._occupancy_states = value
        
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

    """
    #############################
    ########## Methods ##########
    #############################
    """

    def reset_occupancy(self) -> None:
        self._occupancy_states = np.zeros(
            (self._n_timepoints // self._timestep_capture, self._filament_size), dtype=int)

    def save(self, attr: str, path: str, **kwargs) -> None:
        if not hasattr(self, attr):
            raise AttributeError(f"Timeseries object has no attribute {attr}")

        np.savez_compressed(path, matrix=getattr(self, attr), **kwargs)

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

        w = 3200
        h = 1700
        s = 1.17
        outputs_path = join(plots_dir, "trajectories") + f"{attr}.png"

        for i, row in enumerate(matrix):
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
                yaxis_title=dict(text="NPFs", font=dict(size=22)),
                xaxis=dict(
                    tickfont=dict(size=18)
                ),
                yaxis=dict(
                    tickfont=dict(size=18)
                ),
                width=w,
                height=h
            )

            fig.write_image(outputs_path, scale=s, format='png')

    def plot_aggregate(self):
        pass

    def contacts_heatmap(self, inputs_dir: str, outputs_dir: str, contact_type: str, sieve: float = 0., log_scale: bool = False, color_scale: str = None):

        if contact_type == "filament":
            file_pattern = "filament_bins_contacts_matrix"
            if color_scale is None:
                color_scale = "Aggrnyl"
        elif contact_type == "dloop":
            file_pattern = "dloops_bins_contacts_matrix"
            if color_scale is None:
                color_scale = "Oryel"
        else:
            raise ValueError("Invalid contact_type. Choose either 'filament' or 'dloop'.")

        contacts_bins_files = [f for f in listdir(inputs_dir) if file_pattern in f]
        contacts_bins_dict = {
            file.split(".")[0]: pd.read_csv(join(inputs_dir, file), sep='\t', index_col=0)
            for file in contacts_bins_files
        }

        chr_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
                      '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94']

        for mat, df in contacts_bins_dict.items():
            f_name = mat.split("_")[0]
            df[df <= sieve] = np.nan
            if log_scale:
                z_min = df.min().min()
                z_max = df.max().max()
                z = np.log10(df.to_numpy())
            else:
                z_min = None
                z_max = None
                z = df.to_numpy()

            fig = make_subplots(rows=2, cols=1, row_heights=[0.97, 0.03],
                                vertical_spacing=0.02, specs=[[{'type': 'heatmap'}], [{'type': 'bar'}]])

            heatmap = go.Heatmap(
                z=z,
                x=df.columns.values,
                y=df.index.values,
                colorscale=color_scale,
                zmin=z_min,
                zmax=z_max,
                showscale=True
            )

            x_colors = []
            chr_ticks = []
            chr_ticks_pos = []
            prev_chr = None
            chr_start = 0
            for i, col in enumerate(df.columns):
                chr_num = int(col.split("_")[0][3:]) - 1
                x_colors.append(chr_colors[chr_num % len(chr_colors)])
                if prev_chr != chr_num:
                    if prev_chr is not None:
                        chr_ticks_pos.append((i + chr_start) / 2)
                    chr_ticks.append(chr_num)
                    chr_start = i
                    prev_chr = chr_num
            chr_ticks_pos.append((len(df.columns) + chr_start) / 2)

            color_bar = go.Bar(
                x=df.columns,
                y=[1] * len(df.columns),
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
                width=2900,
                height=1400)

            fig.write_image(join(outputs_dir, f"{mat}_heatmap.png"))

    def load_data(self, file_path):
        data = np.load(file_path)
        return data["matrix"], data["rad54"], data["rdh54"]

    def get_protein_scatter_data(self, proteins_positions, y_value, colors):
        non_zero_indices = np.nonzero(proteins_positions)[0]
        x_data = non_zero_indices
        y_data = np.full(len(non_zero_indices), y_value)
        colors_data = [colors[pos] for pos in proteins_positions[non_zero_indices]]

        return go.Scatter(
            x=x_data,
            y=y_data,
            mode='markers',
            marker=dict(color=colors_data, size=10),
            showlegend=False
        )

    def filament_view(self, inputs_dir: str, outputs_dir: str, timestep=1, how_many: int = 25):
        data_dict: dict = defaultdict(list)

        for filename in listdir(inputs_dir):
            match = re.match(r"(.+)_trace_cell_(\d+)\.npz", filename)
            if match:
                prefix, cell_num = match.groups()
                cell_num = int(cell_num)
                data_dict[prefix].append((filename, cell_num))

        for prefix, file_list in data_dict.items():
            file_list.sort(key=lambda x: x[1])
            matrices, rad54s, rdh54s = \
                zip(*[self.load_data(join(inputs_dir, f[0])) for f in islice(file_list, how_many)])
            data_dict[prefix] = {
                "matrix": list(matrices),
                "rad54": list(rad54s),
                "rdh54": list(rdh54s)
            }

        for filament in data_dict:
            for ii_cell, mat in enumerate(data_dict[filament]["matrix"]):
                colors_heatmap_full = {
                    0: 'rgb(240,240,240)',
                    1: 'rgb(135,206,235)',
                    2: 'rgb(144,238,144)',
                    3: 'rgb(0,0,200)',
                    4: 'rgb(0,100,0)'
                }

                colors_heatmap = {k: v for k, v in colors_heatmap_full.items() if k in np.unique(mat)}

                colors_rad54_rdh54 = {
                    5: 'rgb(178,34,34)',
                    6: 'rgb(255,127,80)'
                }

                heatmap_data = go.Heatmap(
                    z=mat,
                    colorscale=[[i / np.max(mat), c] for i, c in colors_heatmap.items()],
                    showscale=False
                )

                rad54_pos = data_dict[filament]['rad54'][ii_cell]
                rdh54_pos = data_dict[filament]['rdh54'][ii_cell]
                rad54_rdh54_positions = np.zeros(mat.shape[1], dtype="int16")
                rad54_rdh54_positions[rad54_pos.ravel()] = 5
                rad54_rdh54_positions[rdh54_pos.ravel()] = 6

                protein_scatter = self.get_protein_scatter_data(rad54_rdh54_positions, 20, colors_rad54_rdh54)
                fig = go.Figure(data=[heatmap_data, protein_scatter])
                w, h = 2100, 950
                fig.update_layout(
                    title='Position state evolution over time',
                    xaxis_title='Position',
                    yaxis_title='Time',
                    width=w,
                    height=h,
                    margin=dict(l=60, r=50, t=100, b=50)
                )

                fig.update_xaxes(range=[0, mat.shape[1]], tickfont=dict(size=12))
                y_range = [mat.shape[0], 0]
                y_tickvals = np.arange(0, mat.shape[0], 100)[::-1]
                y_ticktext = np.array([str(i * timestep) for i in y_tickvals])
                fig.update_yaxes(
                    range=y_range,
                    tickmode='array',
                    tickvals=y_tickvals,
                    ticktext=y_ticktext,
                    tickfont=dict(size=12))

                legend_x, legend_y = 0.3, 1.04
                square_size = 0.015
                gap = 0.03

                all_colors = colors_heatmap | colors_rad54_rdh54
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

                fig.write_image(join(outputs_dir, f"{filament}_occupancy_view_cell_{ii_cell}.png"))
