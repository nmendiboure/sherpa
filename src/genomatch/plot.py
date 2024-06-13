import numpy as np
from numpy import ndarray as NDArray
from numpy import int64, float64
from os.path import join

from plotly import graph_objects as go
from plotly.subplots import make_subplots
import genomatch.common.utils as utils


chr_colors = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
    '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94'
]


def plot_aggregated_dlc(
        mat_path: str,
        donors: list[str],
        filament_name: str,
        plots_dir: str,
        timestep: int,
        width: int,
        height: int,
        convolution: int = 0
) -> None:

    npz = np.load(mat_path, allow_pickle=True)
    mat: NDArray[int64] = npz["matrix"]
    for ii_d, donor in enumerate(donors):
        mat1d = mat[ii_d].astype(float64).copy()
        if convolution > 0:
            mat1d = utils.smooth_data(mat1d, width=convolution)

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


def plot_bins_heatmap(
        aggr_bins_mat_path: str,
        attr: str,
        bins: list[str],
        timepoints: int,
        filament_name: str,
        plots_dir: str,
        timestep: int,
        width: int,
        height: int,
        sieve: int | float,
        log_scale: bool,
        color_scale: str,
) -> None:
    # PLot contacts made by bins over time, all contacts and dloops contacts only
    npz = np.load(aggr_bins_mat_path, allow_pickle=True)
    mat = npz["matrix"]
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
    n_bins = len(bins)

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
        title=dict(text=f"{filament_name} {attr} contacts per chromosome bins over time", font=dict(size=26)),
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
        yaxis=dict(tickfont=dict(size=15)),
        yaxis2=dict(showticklabels=False, ),
        xaxis_showgrid=False,
        yaxis_showgrid=False,
        width=width,
        height=height,
        plot_bgcolor='rgb(255,255,255)'
    )

    output_path = join(plots_dir, f"{filament_name}_bins_contacts_{attr}.png")
    fig.write_image(output_path, format="png")


def plot_trajectory(
        array: NDArray[int64],
        timestep: int,
        uid: int,
        attr: str,
        plots_dir: str,
        name: str,
        height: int,
        width: int,
        size: int
) -> None:

    output_path = join(plots_dir, f"{name}_{attr}_{uid}.png")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.arange(len(array)) * timestep,
            y=array,
            mode='lines',
            line=dict(color='blue'),
            name=f': {name} cell {uid}'
        )
    )

    fig.update_layout(
        title=dict(text=f"Trajectory of {name}, cell {uid}", font=dict(size=24)),
        xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
        yaxis_title=dict(text=f"{attr} count", font=dict(size=22)),
        plot_bgcolor='white',
        xaxis=dict(tickfont=dict(size=18)),
        yaxis=dict(tickfont=dict(size=18)),
        yaxis_range=[0, size],
        width=width,
        height=height
    )

    fig.write_image(output_path, format="png")


def plot_occupancy(
        mat_path: str,
        plot_dir: str,
        flt_name: str,
        timestep: int,
        c_id: int,
        height: int,
        width: int,
) -> None:

    npz = np.load(mat_path, allow_pickle=True)
    mat = npz["matrix"]
    rad54_positions = npz["rad54"]
    rdh54_positions = npz["rdh54"]

    prot54_positions = np.zeros(mat.shape[1], dtype="int16")
    prot54_positions[rad54_positions.ravel()] = 5
    prot54_positions[rdh54_positions.ravel()] = 6

    output_path = join(plot_dir, f"{flt_name}_occupancy_states_cell_{c_id}.png")

    colors_mat_all = {
        0: 'rgb(255,255,255)',  # White for free site
        1: 'rgb(135,206,250)',  # Light blue for heterologous, not invaded
        2: 'rgb(144,238,144)',  # Light green for homologous, not invaded
        3: 'rgb(0,0,200)',  # Blue for heterologous, invaded
        4: 'rgb(0,100,0)'  # Dark green for homologous, invaded
    }
    colors_prot54 = {
        5: 'rgb(255,69,0)',  # Red for RAD54
        6: 'rgb(255,165,0)'  # Orange for RDH54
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
        width=width,
        height=height,
        margin=dict(l=60, r=50, t=100, b=50),
        plot_bgcolor='rgb(255,255,255)'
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

