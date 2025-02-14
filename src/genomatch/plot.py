import os
import numpy as np
from os.path import join
from numpy import float64
import matplotlib.pyplot as plt
from numpy.lib.npyio import NpzFile
from plotly import graph_objects as go
from plotly.subplots import make_subplots
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches
from numpy import load as np_load

import genomatch.common.utils as utils

DEFAULT_WIDTH = 1600
DEFAULT_HEIGHT = 1000
DPI = 96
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
    mat: np.array,
    donors: list[str],
    filament_name: str,
    outdir: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    convolution: int = 0,
    plot_format: str = "png",
    dpi: int = DPI
) -> None:

    fig_width_in = width / dpi
    fig_height_in = height / dpi

    left_margin_px = 100
    right_margin_px = 20
    top_margin_px = 100
    bottom_margin_px = 60

    left_frac = left_margin_px / width
    right_frac = 1 - (right_margin_px / width)
    bottom_frac = bottom_margin_px / height
    top_frac = 1 - (top_margin_px / height)

    for ii_d, donor in enumerate(donors):
        mat1d = mat[ii_d, :].copy()
        if convolution > 0:
            mat1d = utils.smooth_data(mat1d, width=convolution)
        fig, ax = plt.subplots(figsize=(fig_width_in, fig_height_in), dpi=dpi)
        x = np.arange(len(mat1d))
        ax.plot(x, mat1d, color='darkgreen', label=donor)
        title = (f"Aggregated Dloop Capture on {donor}, probability of experimental detection over time")
        if convolution > 0:
            title += f"\nconvoluted with a moving average of {convolution} points"
        ax.set_title(title, fontsize=28, pad=20)
        ax.set_xlabel("Time (no. unit)", fontsize=24, labelpad=25)
        ax.set_ylabel("Probability of detection (%)", fontsize=24, labelpad=25)
        ax.tick_params(axis='both', labelsize=22)
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        ax.grid(True, color='lightgray')
        fig.subplots_adjust(left=left_frac, right=right_frac, top=top_frac, bottom=bottom_frac)
        filename = f"{filament_name}_on_{donor}_dlc_aggregated.{plot_format}"
        if convolution > 0:
            filename = filename.replace(f'.{plot_format}', f'_convoluted_{convolution}.{plot_format}')
        output_path = join(outdir, filename)
        plt.savefig(output_path, format=plot_format, bbox_inches='tight')
        plt.close()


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

    colorbar_title = "log10(counts) nts" if log_scale else "counts (nts)"
    heatmap = go.Heatmap(
        z=z,
        x=x,
        y=y,
        colorscale=color_scale,
        zmin=z_min,
        zmax=z_max,
        showscale=True,
        colorbar=dict(tickfont=dict(size=22), title=dict(text=colorbar_title, font=dict(size=22)))
    )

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
        title=dict(text=f"{filament_name} {attr} contacts per chromosome bins over time", font=dict(size=28), x=0.5),
        yaxis_title=dict(text="Time (no. unit)", font=dict(size=24), standoff=25),
        xaxis=dict(
            showticklabels=False,
            tickvals=chr_ticks_pos,
            ticktext=[f"chr{i + 1}" for i in chr_ticks],
            tickfont = dict(size=22)
        ),
        xaxis2=dict(
            tickmode="array",
            tickvals=chr_ticks_pos,
            ticktext=ticktext_chr,
            tickfont=dict(size=28)
        ),
        yaxis=dict(tickfont=dict(size=22)),
        yaxis2=dict(showticklabels=False),
        xaxis_showgrid=False,
        yaxis_showgrid=False,
        width=width,
        height=height,
        plot_bgcolor='rgb(255,255,255)',
        margin=dict(l=100, r=20, t=100, b=20)
    )

    output_path = join(plots_dir, f"{filament_name}_{attr}.{plot_format}")
    fig.write_image(output_path, format=plot_format, scale=1.4)


def plot_trajectories(
        mat: np.ndarray,
        attr: str,
        filament_name: str,
        filament_size: int,
        cell_id: int,
        outdir: str,
        plot_format: str = "png",
        dpi: int = DPI
) -> None:

    output_path = os.path.join(outdir, f"{filament_name}_{attr}_{cell_id}.{plot_format}")
    y_max = filament_size if "n_bp" in attr else np.max(mat)
    fig, ax = plt.subplots(figsize=(DEFAULT_WIDTH/dpi, DEFAULT_HEIGHT/dpi), dpi=dpi)
    ax.plot(np.arange(len(mat)), mat, color='blue', label=f': {filament_name} cell {cell_id}')
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    ax.set_title(f"Trajectory of {filament_name}, cell {cell_id}", fontsize=28, pad=20)
    ax.set_xlabel("Time (no. unit)", fontsize=28, labelpad=25)
    ax.set_ylabel(f"{attr} count", fontsize=28, labelpad=25)
    ax.tick_params(axis='both', labelsize=22)
    ax.grid(True, color='lightgray')
    ax.set_ylim(0, y_max)
    plt.tight_layout()
    plt.savefig(output_path, format=plot_format)
    plt.close()


def plot_occupancy(
    occupancy_npz: NpzFile | str,
    outdir: str,
    plot_format: str = "png",
    dpi: int = DPI
) -> None:


    # Load data from the NPZ file if a file path is provided
    if isinstance(occupancy_npz, str):
        occupancy_npz = np_load(occupancy_npz, allow_pickle=True)

    mat = occupancy_npz["occupancy"]
    # If the matrix is empty or invalid, exit early
    if np.max(mat) == 0 or np.isnan(np.max(mat)):
        return

    rad54_positions = occupancy_npz["rad54"]
    rdh54_positions = occupancy_npz["rdh54"]

    flt_name = occupancy_npz["filament_name"][0]
    capture_every = occupancy_npz["capture_every"][0]
    c_id = occupancy_npz["cell_id"][0]

    # Create a 1D array to mark RAD54 (5) and RDH54 (6) positions along the filament
    prot54_positions = np.zeros(mat.shape[1], dtype="int16")
    prot54_positions[rad54_positions.ravel()] = 5
    prot54_positions[rdh54_positions.ravel()] = 6

    output_path = join(outdir, f"{flt_name}_occupancy_states_cell_{c_id}.{plot_format}")

    # Define colors for the occupancy states (0..4)
    colors_mat_all = {
        0: (1.0, 1.0, 1.0),             # White: "Free site"
        1: (10/255, 130/255, 200/255),  # Light blue: "Heterologous"
        2: (50/255, 200/255, 100/255),  # Light green: "Homologous"
        3: (0.0, 0.0, 1.0),             # Blue: "Hetero D-loop"
        4: (60/255, 120/255, 60/255),   # Dark green: "Homo D-loop"
    }

    # Define colors for RAD54 (5) and RDH54 (6)
    colors_prot54 = {
        5: (1.0, 69/255, 0.0),    # Orange-red: "RAD54"
        6: (1.0, 165/255, 0.0),   # Orange: "RDH54"
    }

    # Text labels for all states
    labels_dict = {
        0: "Free site",
        1: "Heterologous",
        2: "Homologous",
        3: "Hetero D-loop",
        4: "Homo D-loop",
        5: "RAD54",
        6: "RDH54",
    }

    # Determine which occupancy states actually appear in 'mat'
    unique_states_mat = np.unique(mat)
    states_mat_in_data = sorted(s for s in colors_mat_all.keys() if s in unique_states_mat)

    # Determine which protein states (RAD54/RDH54) actually appear
    unique_prot54_states = np.unique(prot54_positions)
    states_prot54_in_data = sorted(s for s in colors_prot54.keys() if s in unique_prot54_states)

    # Build a discrete colormap only for the states that appear in the matrix
    # Example: if mat only has states [0,2,3], then states_mat_in_data = [0,2,3].
    if len(states_mat_in_data) == 0:
        # No valid occupancy states to display; exit to avoid errors
        return

    cmap_list = [colors_mat_all[s] for s in states_mat_in_data]
    # Create boundaries around each integer state: [state-0.5, state+0.5]
    boundaries = [states_mat_in_data[0] - 0.5] + \
                 [s + 0.5 for s in states_mat_in_data]
    # E.g., if states_mat_in_data=[0,1,2,3,4], boundaries=[-0.5,0.5,1.5,2.5,3.5,4.5]
    cmap = ListedColormap(cmap_list)
    norm = BoundaryNorm(boundaries, len(cmap_list))

    # Create the figure and axis
    fig, ax = plt.subplots(figsize=(DEFAULT_WIDTH/dpi, DEFAULT_HEIGHT/dpi), dpi=dpi)

    # Show the occupancy matrix with imshow
    im = ax.imshow(
        mat,
        cmap=cmap,
        norm=norm,
        origin='upper',  # so row 0 is at the top
        aspect='auto',
        interpolation='nearest'
    )

    # Scatter plot for RAD54 / RDH54 positions
    non_zero_indices = np.nonzero(prot54_positions)[0]
    if len(non_zero_indices) > 0:
        x_data = non_zero_indices
        # y=0 means top row in the matrix coordinate system
        y_data = np.zeros_like(x_data)
        # Assign the correct color to each protein state
        colors_data = [colors_prot54[pos] for pos in prot54_positions[non_zero_indices]]
        # Plot them as squares (marker='s')
        ax.scatter(
            x_data, y_data,
            c=colors_data,
            s=100,
            marker='s',
            edgecolors='none',
        )

    # Title
    ax.set_title(
        f"Occupancy matrix of {flt_name}, cell {c_id}",
        fontsize=20,
        pad=20
    )

    # X-axis settings
    ax.set_xlim([0, mat.shape[1]])
    ax.set_xlabel("ssDNA filament length (nt)", fontsize=16)
    ax.tick_params(axis='x', labelsize=12)

    # Invert Y-axis so that 0 is at the top
    ax.set_ylim([mat.shape[0], 0])
    ax.set_ylabel("Time (no. unit)", fontsize=16)

    # Customize Y ticks: a tick every 100 rows, reversed
    y_tickvals = np.arange(0, mat.shape[0], 100)[::-1]
    y_ticktext = [str(i * capture_every) for i in y_tickvals]
    ax.set_yticks(y_tickvals)
    ax.set_yticklabels(y_ticktext, fontsize=12)

    # Build a legend only for the states that appear in the data
    states_all_in_data = states_mat_in_data + states_prot54_in_data
    legend_handles = []
    for state in states_all_in_data:
        # Decide if it's from the occupancy map or from the protein states
        if state in colors_mat_all:
            color = colors_mat_all[state]
        else:
            color = colors_prot54[state]
        label = labels_dict[state]
        patch = mpatches.Patch(color=color, label=label)
        legend_handles.append(patch)

    if len(legend_handles) > 0:
        # Place the legend above the plot
        ax.legend(
            handles=legend_handles,
            loc='upper center',
            bbox_to_anchor=(0.5, 1.15),
            fancybox=True,
            shadow=False,
            ncol=len(legend_handles),  # Or a fixed number if you prefer
            fontsize=12
        )

    # Tight layout to avoid clipping
    plt.tight_layout()

    # Save the figure
    plt.savefig(output_path, format=plot_format, dpi=120)
    plt.close(fig)



def plot_hic_map(
        mat: np.ndarray,
        bins: list[str],
        title: str = "",
        outpath: str = "",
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
    fig.write_image(outpath, format=plot_format, scale=2)

