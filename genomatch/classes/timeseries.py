import numpy as np
from os.path import join
from plotly.subplots import make_subplots
import plotly.graph_objs as go
import seaborn as sns
import matplotlib.pyplot as plt

from typing import List, Optional


class Timeseries(object):

    @classmethod
    def default(cls):
        return cls(n_tp=1, ts=1, n_cells=1, name="", size=1, donors_names=[], bins_names=[])

    def __init__(self, n_tp: int, ts: int, n_cells: int, name: str, size: int, donors_names: List[str], bins_names: List[str]):
        # private :
        self.n_timepoints: int = n_tp
        self.timestep_capture: int = ts
        self.n_cells: int = n_cells
        self.filament_name: str = name
        self.filament_size: int = size
        self.donors_names: List[str] = donors_names
        self.bins_names: List[str] = bins_names

        self.width: int = 1920
        self.height: int = 1080

        # public :
        self.associations_matrix: np.ndarray = np.zeros(
            (self.n_cells, self.n_timepoints // self.timestep_capture), dtype=int)

        self.heterologies_matrix: np.ndarray = np.zeros(
            (self.n_cells, self.n_timepoints // self.timestep_capture), dtype=int)

        self.homologies_matrix: np.ndarray = np.zeros(
            (self.n_cells, self.n_timepoints // self.timestep_capture), dtype=int)

        self.population_timeseries: np.ndarray = np.zeros(
            (len(self.donors_names), self.n_timepoints // self.timestep_capture), dtype=float)

        self.bins_contacts_all: np.ndarray = np.zeros(
            (self.n_timepoints // self.timestep_capture, len(self.bins_names)), dtype=int)

        self.bins_contacts_dloops: np.ndarray = np.zeros(
            (self.n_timepoints // self.timestep_capture, len(self.bins_names)), dtype=int)

        self.dloops_sizes: np.ndarray = np.zeros(len(self.bins_names), dtype=float)

        self.dloops_count: np.ndarray = np.zeros(len(self.bins_names), dtype=float)

        self.occupancy_states: np.ndarray = np.zeros(
            (self.n_timepoints // self.timestep_capture, self.filament_size), dtype=int)

    def set_resolution(self, quality: Optional[str], width: Optional[int], height: Optional[int]) -> None:
        if quality is not None:
            if quality == "low":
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

    def save(self, attr: str, path: str, **kwargs) -> None:
        if not hasattr(self, attr):
            raise AttributeError(f"Timeseries object has no attribute {attr}")

        np.savez_compressed(path, matrix=getattr(self, attr), **kwargs)

    def reset_occupancy(self) -> None:
        self.occupancy_states = np.zeros(
            (self.n_timepoints // self.timestep_capture, self.filament_size), dtype=int)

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
            output_path = join(plots_dir, "trajectories", f"{self.filament_name}_{attr}_{i}.png")

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=np.arange(len(row)),
                    y=row,
                    mode='lines',
                    name=f': {self.filament_name} cell {i}'
                )
            )

            fig.update_layout(
                title=dict(text=f"Trajectory of {self.filament_name}, cell {i}", font=dict(size=24)),
                xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
                yaxis_title=dict(text=f"{attr} count", font=dict(size=22)),
                xaxis=dict(
                    tickfont=dict(size=18)
                ),
                yaxis=dict(
                    tickfont=dict(size=18)
                ),
                width=self.width,
                height=self.height
            )

            fig.write_image(output_path, format="png")

    def plot_aggregate(self, plots_dir: str):
        matrix: np.ndarray = self.population_timeseries
        output_path = join(plots_dir, "trajectories")

        for ii_d, donor in enumerate(self.donors_names):
            output_path = join(output_path, f"{self.filament_name}_on_{donor}_aggregated.png")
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
                title=dict(text=f"Aggregated Dloop Capture on {donor} for {self.filament_name}, "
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
                width=self.width,
                height=self.height
            )

            fig.write_image(output_path, format="png")

    def plot_occupancy_states(self, plots_dir: str, cell: int, **kwargs):
        rad54_positions = kwargs.get("rad54_positions", np.array([]))
        rdh54_positions = kwargs.get("rdh54_positions", np.array([]))
        mat = self.occupancy_states

        prot54_positions = np.zeros(mat.shape[1], dtype="int16")
        prot54_positions[rad54_positions.ravel()] = 5
        prot54_positions[rdh54_positions.ravel()] = 6

        output_path = join(plots_dir, "traces", f"{self.filament_name}_occupancy_states_{cell}.png")

        colors_mat_all = {
            0: 'whitesmoke',
            1: 'lightskyblue',
            2: 'lightgreen',
            3: 'blue',
            4: 'green',
            5: 'firebrick',  # RAD54
            6: 'coral'  # RDH54
        }

        # Create a custom colormap
        unique_states = np.unique(mat)
        cmap = sns.color_palette([colors_mat_all[i] for i in unique_states])
        norm = plt.Normalize(vmin=min(unique_states), vmax=max(unique_states))

        plt.figure(figsize=(self.width / 80, self.height / 90))
        sns.heatmap(mat, cmap=cmap, norm=norm, cbar=False)

        # Scatter plot for RAD54 and RDH54 positions
        non_zero_indices = np.nonzero(prot54_positions)[0]
        colors_data = [colors_mat_all[pos] for pos in prot54_positions[non_zero_indices]]
        plt.scatter(non_zero_indices, np.full(len(non_zero_indices), 10), c=colors_data, s=50, edgecolor='none')

        plt.title('Position state evolution over time')
        plt.xlabel('Position')
        plt.ylabel('Time')
        plt.xticks(fontsize=10)
        plt.yticks(fontsize=10)

        # Adjust y-axis range and labels
        plt.ylim(mat.shape[0], 0)
        x_tickvals = np.arange(0, mat.shape[1], 50)
        x_ticklabels = x_tickvals * self.timestep_capture
        y_tickvals = np.arange(0, mat.shape[0], 100)[::-1]
        y_ticklabels = [str(i * self.timestep_capture) for i in y_tickvals]
        plt.xticks(ticks=x_tickvals, labels=x_ticklabels)
        plt.yticks(ticks=y_tickvals, labels=y_ticklabels)

        # Legend
        for i, (state, color) in enumerate(colors_mat_all.items()):
            plt.scatter([], [], color=color, label="{0}: {1}".format(state, {
                0: "Free site",
                1: "Heterologous, not invaded",
                2: "Homologous, not invaded",
                3: "Heterologous, invaded",
                4: "Homologous, invaded",
                5: "RAD54",
                6: "RDH54"
            }[state]))
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=3, fontsize=9, frameon=False, columnspacing=1.0)

        plt.savefig(output_path, format='png')
        plt.close()

    def bins_heatmap(self, plots_dir: str, contact_type: str, color_scale: str,
                     sieve: Optional[float] = 0., log_scale: Optional[bool] = False):

        if contact_type == "all":
            file_pattern = "filament_bins_contacts_matrix"
            matrix = self.bins_contacts_all
            output_path = join(plots_dir, "heatmaps", f"{self.filament_name}_bins_contacts_all.png")

        elif contact_type == "dloop":
            file_pattern = "dloops_bins_contacts_matrix"
            matrix = self.bins_contacts_dloops
            output_path = join(plots_dir, "heatmaps", f"{self.filament_name}_bins_contacts_dloops.png")

        else:
            raise ValueError("Invalid contact_type. Choose either 'all' or 'dloop'.")

        matrix = matrix.astype(float)

        chr_colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
            '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94']

        f_name = self.filament_name
        matrix[matrix <= sieve] = np.nan
        z = matrix
        if log_scale:
            z_min = matrix.min().min()
            z_max = matrix.max().max()
            z = np.log10(matrix)
        else:
            z_min = None
            z_max = None

        x = self.bins_names
        y = np.arange(0, self.n_timepoints, self.timestep_capture)
        fig = make_subplots(
            rows=2, cols=1, row_heights=[0.97, 0.03], vertical_spacing=0.02,
            specs=[[{'type': 'heatmap'}], [{'type': 'bar'}]])

        heatmap = go.Heatmap(z=z, x=x, y=y, colorscale=color_scale, zmin=z_min, zmax=z_max, showscale=True)

        x_colors = []
        chr_ticks = []
        chr_ticks_pos = []
        prev_chr = None
        chr_start = 0

        for iib_, b in enumerate(self.bins_names):
            chr_num = int(b.split(":")[0]) - 1
            x_colors.append(chr_colors[chr_num % len(chr_colors)])
            if prev_chr != chr_num:
                if prev_chr is not None:
                    chr_ticks_pos.append((iib_ + chr_start) / 2)
                chr_ticks.append(chr_num)
                chr_start = iib_
                prev_chr = chr_num
        chr_ticks_pos.append((len(self.bins_names) + chr_start) / 2)

        color_bar = go.Bar(
            x=self.bins_names,
            y=[1] * len(self.bins_names),
            marker=dict(color=x_colors, line=dict(width=0)),
            showlegend=False,
            hoverinfo='none'
        )

        fig.add_trace(heatmap, row=1, col=1)
        fig.add_trace(color_bar, row=2, col=1)
        fig['layout']['yaxis']['autorange'] = "reversed"

        fig.update_layout(
            title=dict(text=f"{f_name} {contact_type} contacts per chromosome bins over time", font=dict(size=26)),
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
            width=self.width,
            height=self.height,)

        fig.write_image(output_path, format="png")

    def dloops_barplots(self, plots_dir: str, sieve: Optional[float] = 0.):
        chr_colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
            '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94']

        counts = self.dloops_count.astype(float)
        sizes = self.dloops_sizes.astype(float)

        valid_indices = np.where(counts > sieve)[0]
        counts = counts[valid_indices]
        sizes = sizes[valid_indices]
        bins = np.array(self.bins_names)[valid_indices]
        avg_sizes = sizes / counts

        fig1 = go.Figure()
        fig2 = go.Figure()

        output_path1 = join(plots_dir, "barplots", f"{self.filament_name}_dloops_count.png")
        output_path2 = join(plots_dir, "barplots", f"{self.filament_name}_dloops_avg_size.png")

        legend_added = {}
        for c, s, b in zip(counts, avg_sizes, bins):
            chromosome = int(b.split(":")[0])
            chr_color = chr_colors[chromosome - 1 % len(chr_colors)]
            show_legend = chromosome not in legend_added
            legend_added[chromosome] = True

            fig1.add_trace(
                go.Bar(
                    x=[b],
                    y=[c],
                    name=f'chr{chromosome}',
                    marker_color=chr_color,
                    showlegend=show_legend))

            fig2.add_trace(
                go.Bar(
                    x=[b],
                    y=[s],
                    name=f'chr{chromosome}',
                    marker_color=chr_color,
                    showlegend=show_legend))

        fig1.update_layout(
            title=f'{self.filament_name} count of dloops made per bin',
            xaxis_title='Bins',
            yaxis_title="Count",
            barmode='group',
            height=self.height,
            width=self.width)

        fig2.update_layout(
            title=f'{self.filament_name} average size of dloops made per bin',
            xaxis_title='Bins',
            yaxis_title="avg size (bp)",
            barmode='group',
            height=self.height,
            width=self.width)

        fig1.write_image(output_path1, format="png")
        fig2.write_image(output_path2, format="png")
