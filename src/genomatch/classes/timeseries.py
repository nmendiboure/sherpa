import numpy as np
import pickle
from os.path import join
from plotly.subplots import make_subplots
import plotly.graph_objs as go


class Timeseries(object):

    @classmethod
    def default(cls):
        return cls(n_tp=1, ts=1, n_cells=1, name="", size=1, donors_names=[], bins_names=[])

    def __init__(
            self,
            n_tp: int,
            ts: int,
            n_cells: int,
            name: str,
            size: int,
            donors_names: list[str],
            bins_names: list[str]
    ) -> None:

        # private :
        self.n_timepoints: int = n_tp
        self.timestep_capture: int = ts
        self.n_cells: int = n_cells
        self.filament_name: str = name
        self.filament_size: int = size
        self.donors_names: list[str] = donors_names
        self.bins_names: list[str] = bins_names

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

        self.dloops_sizes: dict[str, list[int]] = {b: [] for b in self.bins_names}

        self.occupancy_states: np.ndarray = np.zeros(
            (self.n_timepoints // self.timestep_capture, self.filament_size), dtype=int)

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

    def save(self, attr: str, path: str, **kwargs) -> None:
        if not hasattr(self, attr):
            raise AttributeError(f"Timeseries object has no attribute {attr}")

        if not isinstance(getattr(self, attr), np.ndarray):
            # use pickle
            with open(path, "wb") as f:
                pickle.dump(getattr(self, attr), f, **kwargs)
        else:
            # use numpy
            np.savez_compressed(path, matrix=getattr(self, attr), **kwargs)

    def reset_occupancy(self) -> None:
        self.occupancy_states = np.zeros(
            (self.n_timepoints // self.timestep_capture, self.filament_size), dtype=int)

    """
    ############################
    ######### Plotting #########
    ############################
    """

    def plot_trajectory(self, attr: str, plots_dir: str, n_plots: int = 10) -> None:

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
                    x=np.arange(matrix.shape[1]) * self.timestep_capture,
                    y=matrix[ii_d, :],
                    mode='lines',
                    name=donor
                )
            )

            fig.update_layout(
                title=dict(text=f"Aggregated Dloop Capture on {donor} for {self.filament_name}, "
                                f"probability of experimental detection according to crosslink density",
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

    def plot_occupancy_states(self, plots_dir: str, cell: int,  **kwargs):

        rad54_positions = kwargs.get("rad54_positions", np.array([]))
        rdh54_positions = kwargs.get("rdh54_positions", np.array([]))
        mat = self.occupancy_states

        prot54_positions = np.zeros(mat.shape[1], dtype="int16")
        prot54_positions[rad54_positions.ravel()] = 5
        prot54_positions[rdh54_positions.ravel()] = 6

        output_path = join(plots_dir, "kymographes", f"{self.filament_name}_occupancy_states_{cell}.png")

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
            width=self.width,
            height=self.height,
            margin=dict(l=60, r=50, t=100, b=50)
        )

        fig.update_xaxes(range=[0, mat.shape[1]], tickfont=dict(size=12))
        y_range = [mat.shape[0], 0]
        y_tickvals = np.arange(0, mat.shape[0], 100)[::-1]
        y_ticktext = np.array([str(i * self.timestep_capture) for i in y_tickvals])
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

    def bins_heatmap(
            self,
            plots_dir: str,
            contact_type: str,
            color_scale: str,
            sieve: float = 0.,
            log_scale: bool = False
    ) -> None:

        if contact_type == "all":
            matrix = self.bins_contacts_all
            output_path = join(plots_dir, "heatmaps", f"{self.filament_name}_bins_contacts_all.png")

        elif contact_type == "dloop":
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

    def dloops_barplots(self, plots_dir: str, sieve: float = 0.) -> None:
        # TODO : find a better and clearer representation

        # Define chromosome colors
        chr_colors = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b',
            '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#aec7e8', '#ffbb78',
            '#98df8a', '#ff9896', '#c5b0d5', '#c49c94']

        sizes: dict[str, list[int]] = {k: sorted(v) for k, v in self.dloops_sizes.items() if len(v) > 0}
        output_path = join(plots_dir, "barplots", f"{self.filament_name}_dloops_sizes.png")

        # Initialize the figure
        fig = go.Figure()

        legend_added = {}
        for bin_, size_list in sizes.items():
            chromosome = int(bin_.split(":")[0])
            chr_color = chr_colors[chromosome - 1 % len(chr_colors)]
            show_legend = chromosome not in legend_added

            total_dloops = len(size_list)
            avg_size = sum(size_list) / total_dloops if total_dloops else 0
            text_annotation = f"{total_dloops}<br>{avg_size:.2f}"

            # For each size in a bin, add a bar to the plot
            for i, size in enumerate(size_list):
                fig.add_trace(
                    go.Bar(
                        x=[bin_],
                        y=[size],
                        marker_color=chr_color,
                        name=f"chr{chromosome}",
                        showlegend=show_legend,
                        offsetgroup=bin_,
                        base=sum(size_list[:i]),
                        text=text_annotation if i == len(size_list) - 1 else "",
                        textposition="outside",
                        textfont=dict(size=13)
                    )
                )
                if show_legend:
                    legend_added[chromosome] = True
                    show_legend = False

        fig.update_layout(
            barmode='stack',
            title=f"Sizes of D-loops by Bin for {self.filament_name}",
            xaxis_title="Bin",
            yaxis_title="Cumulative size of D-loops",
            legend_title="Chromosome",
            width=self.width,
            height=self.height
        )

        fig.write_image(output_path, scale=1.77, format="png")
