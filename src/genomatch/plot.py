import numpy as np
from numpy import float64
from numpy.lib.npyio import NpzFile
from os.path import join

from plotly import graph_objects as go
from plotly.subplots import make_subplots
import genomatch.common.utils as utils

DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_CONVOLUTION = 10
DEFAULT_COLOR_SCALE = 'viridis'


CHR_COLORS_HEX = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
    '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94'
]

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI"]


def get_color(color, text):
    s = '$\\color{' + str(color) + '}{' + str(text) + '}$'
    return s


def plot_aggregated_dlc(
        mat: np.array(float64),
        donors: list[str],
        filament_name: str,
        outdir: str,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        convolution: int = DEFAULT_CONVOLUTION,
        plot_format: str = "png"
) -> None:

    for ii_d, donor in enumerate(donors):
        mat1d = mat[ii_d, :].copy()
        if convolution > 0:
            mat1d = utils.smooth_data(mat1d, width=convolution)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(mat1d)),
                y=mat1d,
                mode='lines',
                line=dict(color='darkgreen'),  # Setting the line color to dark green
                name=donor
            )
        )

        title = f"Aggregated Dloop Capture on {donor}, probability of experimental detection over time"
        if convolution > 0:
            title += f", convoluted with a moving average of {convolution} points"

        fig.update_layout(
            title=dict(text=title, font=dict(size=22)),
            xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
            yaxis_title=dict(text="Probability of detection (%)", font=dict(size=22)),
            plot_bgcolor='white',  # Removing the gray background
            xaxis=dict(tickfont=dict(size=18)),
            yaxis=dict(tickfont=dict(size=18), ),
            width=width,
            height=height
        )

        output_path = join(outdir, f"{filament_name}_on_{donor}_aggregated.{plot_format}")
        if convolution > 0:
            output_path = output_path.replace(f'.{plot_format}', f'_convoluted_{convolution}.{plot_format}')
        fig.write_image(output_path, format=plot_format, scale=2)


def plot_bins_heatmap(
        mat: np.ndarray,
        attr: str,
        bins: list[str],
        timepoints: int,
        filament_name: str,
        plots_dir: str,
        capture_every: int,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        sieve: int | float = 0.,
        log_scale: bool = False,
        color_scale: str = DEFAULT_COLOR_SCALE,
        plot_format: str = "png"
) -> None:
    # PLot contacts made by bins over time, all contacts and dloops contacts only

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
    y = np.arange(0, timepoints, capture_every)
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
        x_colors.append(CHR_COLORS_HEX[chr_num % len(CHR_COLORS_HEX)])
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

    keys = dict(zip(ROMAN, CHR_COLORS_HEX))
    ticktext_chr = [get_color(v, k) for k, v in keys.items()]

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
            ticktext=ticktext_chr,
            tickfont=dict(size=16)
        ),
        yaxis=dict(tickfont=dict(size=15)),
        yaxis2=dict(showticklabels=False),
        xaxis_showgrid=False,
        yaxis_showgrid=False,
        width=width,
        height=height,
        plot_bgcolor='rgb(255,255,255)'
    )

    output_path = join(plots_dir, f"{filament_name}_bins_contacts_{attr}.{plot_format}")
    fig.write_image(output_path, format=plot_format, scale=2)


def plot_trajectories(
        track_npz: NpzFile,
        attr: str,
        outdir: str,
        plot_format = "png"
) -> None:

    name = track_npz["filament_name"][0]
    size = track_npz["filament_size"][0]
    cell_id = track_npz["cell_id"][0]
    n_tp = track_npz["timepoints"][0]

    bins_names = track_npz["bins"]
    mobility = track_npz["mobility"]
    mobility_tp = np.where(np.diff(mobility))[0]
    mobility_bins_idx = mobility[mobility_tp+1]
    mobility_bins = bins_names[mobility_bins_idx]

    array = track_npz[attr]
    output_path = join(outdir, f"{name}_{attr}_{cell_id}.{plot_format}")
    y_max = size if "n_bp" in attr else np.max(array)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=np.arange(len(array)),
            y=array,
            mode='lines',
            line=dict(color='blue'),
            name=f': {name} cell {cell_id}'
        )
    )

    for i, x_pos in enumerate(mobility_tp):
        fig.add_shape(
            type="line",
            x0=x_pos, x1=x_pos,
            y0=0, y1=y_max,
            line=dict(color="red", width=0.4, dash="dot")
        )
        fig.add_annotation(
            x=x_pos-0.003*n_tp,
            y=y_max-0.1*y_max,
            text=str(mobility_bins[i]),
            showarrow=False,
            font=dict(size=8, color="black"),
            xanchor="center",
            yanchor="bottom",
            textangle=90
        )

    fig.update_layout(
        title=dict(text=f"Trajectory of {name}, cell {cell_id}", font=dict(size=24)),
        xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
        yaxis_title=dict(text=f"{attr} count", font=dict(size=22)),
        plot_bgcolor='white',
        xaxis=dict(tickfont=dict(size=18)),
        yaxis=dict(tickfont=dict(size=18)),
        yaxis_range=[0, y_max],
        width=DEFAULT_WIDTH,
        height=DEFAULT_HEIGHT
    )

    fig.write_image(output_path, format=plot_format, scale=2)


def plot_occupancy(
        occupancy_npz: NpzFile,
        outdir: str,
        plot_format: str = "png"
) -> None:

    mat = occupancy_npz["occupancy"]
    if np.max(mat) == 0 or np.isnan(np.max(mat)):
        return

    rad54_positions = occupancy_npz["rad54"]
    rdh54_positions = occupancy_npz["rdh54"]

    flt_name = occupancy_npz["filament_name"][0]
    capture_every = occupancy_npz["capture_every"][0]
    c_id = occupancy_npz["cell_id"][0]

    prot54_positions = np.zeros(mat.shape[1], dtype="int16")
    prot54_positions[rad54_positions.ravel()] = 5
    prot54_positions[rdh54_positions.ravel()] = 6

    output_path = join(outdir, f"{flt_name}_occupancy_states_cell_{c_id}.{plot_format}")

    colors_mat_all = {
        0: 'rgb(255,255,255)',  # White for free site
        1: 'rgb(10,130,200)',  # Light blue for heterologous, not invaded
        2: 'rgb(50,200,100)',  # Light green for homologous, not invaded
        3: 'rgb(0,0,255)',  # Blue for heterologous, invaded
        4: 'rgb(60,120,60)'  # Dark green for homologous, invaded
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
        title=dict(text=f"Occupancy matrix of {flt_name}, cell {c_id}", font=dict(size=24)),
        width=DEFAULT_WIDTH,
        height=DEFAULT_HEIGHT,
        margin=dict(l=60, r=50, t=100, b=50),
        plot_bgcolor='rgb(255,255,255)'
    )

    fig.update_xaxes(
        title=dict(text='ssDNA filament length (nt)', font=dict(size=24)),
        range=[0, mat.shape[1]],
        tickfont=dict(size=16)
    )

    y_range = [mat.shape[0], 0]
    y_tickvals = np.arange(0, mat.shape[0], 100)[::-1]
    y_ticktext = np.array([str(i * capture_every) for i in y_tickvals])
    fig.update_yaxes(
        title=dict(text='Time (no. unit)', font=dict(size=24)),
        range=y_range,
        tickmode='array',
        tickvals=y_tickvals,
        ticktext=y_ticktext,
        tickfont=dict(size=16)
    )

    legend_x, legend_y = 0.3, 1.04
    square_size = 0.026
    gap = 0.04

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
                                 1: "Heterologous",
                                 2: "Homologous",
                                 3: "Heterologous D-loop",
                                 4: "Homologous D-loop",
                                 5: "RAD54",
                                 6: "RDH54"}[state],
                           showarrow=False,
                           xanchor="left",
                           font=dict(size=22, family="Arial Bold"))

    fig.write_image(output_path, format=plot_format, scale=2)


def plot_hic_map(
        mat: np.ndarray,
        bins: list[str],
        title: str = "",
        outdir: str = "",
        log_scale: bool = False,
        vmin: float = 0.,
        vmax: float = None,
        width: int = DEFAULT_HEIGHT,
        height: int = DEFAULT_HEIGHT,
        color_scale: str = DEFAULT_COLOR_SCALE,
        plot_format: str = "png"
) -> None:

    def _log10_1p(x):
        return np.log1p(x) / np.log(10)

    z = mat.astype(np.float64)
    if log_scale:
        z = _log10_1p(z)
        if vmin > 0:
            z[z < _log10_1p(vmin)] = np.nan
        if vmax is not None:
            z[z > _log10_1p(vmax)] = _log10_1p(vmax)

    x, y = bins, bins
    fig = make_subplots(
        rows=2, cols=2,
        row_heights=[0.98, 0.02],
        column_widths=[0.02, 0.98],
        vertical_spacing=0.01,
        horizontal_spacing=0.01,
        specs=[[{'type': 'bar'}, {'type': 'heatmap'}], [{}, {'type': 'bar'}]]
    )

    heatmap = go.Heatmap(z=z, x=x, y=y, colorscale=color_scale, zmin=vmin, zmax=vmax, showscale=True)

    x_colors = []
    chr_ticks = []
    chr_ticks_pos = []
    prev_chr = None
    chr_start = 0
    n_bins = len(bins)

    for iib_, b in enumerate(bins):
        chr_num = int(b.split(":")[0]) - 1
        x_colors.append(CHR_COLORS_HEX[chr_num % len(CHR_COLORS_HEX)])
        if prev_chr != chr_num:
            if prev_chr is not None:
                chr_ticks_pos.append((iib_ + chr_start) / 2)
            chr_ticks.append(chr_num)
            chr_start = iib_
            prev_chr = chr_num
    chr_ticks_pos.append((n_bins + chr_start) / 2)

    horizontal_color_bar = go.Bar(
        x=bins,
        y=[1] * n_bins,
        marker=dict(color=x_colors, line=dict(width=0)),
        showlegend=False,
        hoverinfo='none'
    )

    vertical_color_bar = go.Bar(
        y=bins,
        x=[1] * n_bins,
        marker=dict(color=x_colors, line=dict(width=0)),
        showlegend=False,
        hoverinfo='none',
        orientation='h'
    )

    fig.add_trace(vertical_color_bar, row=1, col=1)
    fig.add_trace(heatmap, row=1, col=2)
    fig.add_trace(horizontal_color_bar, row=2, col=2)

    keys = dict(zip(ROMAN, CHR_COLORS_HEX))
    ticktext_chr = [get_color(v, k) for k, v in keys.items()]

    fig.update_layout(
        title=title,
        width=width,
        height=height,
        xaxis=dict(
            showticklabels=False
        ),
        yaxis=dict(
            autorange="reversed",
            tickmode='array',
            tickvals=chr_ticks_pos[::-1],
            ticktext=ticktext_chr[::-1],
            tickfont=dict(size=14)
        ),
        xaxis2=dict(
            autorange=True,
            showticklabels=False
        ),
        yaxis2=dict(
            autorange="reversed",
            showticklabels=False
        ),
        xaxis4=dict(
            tickmode='array',
            tickvals=chr_ticks_pos,
            ticktext=ticktext_chr,
            tickfont=dict(size=14),
            ticks=""
        ),
        yaxis4=dict(
            showticklabels=False
        ),
    )

    if log_scale:
        fig.add_annotation(
            text="Log Scale",
            xref="paper", yref="paper",
            x=1.02, y=0,
            showarrow=False,
            font=dict(size=12),
            xanchor='left',
            yanchor='top'
        )

    output_path = join(outdir, f"hic_map_normalized.{plot_format}")
    fig.write_image(output_path, format=plot_format, scale=2)

