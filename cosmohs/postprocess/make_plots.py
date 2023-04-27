import os
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
import plotly.graph_objs as go
import plotly.express as px
from plotly.subplots import make_subplots


def plot_timeseries_trajectories(
        timeseries_dir: str,
        plots_dir: str,
        lengths: list,
        how_many: int = 10
):
    timeseries_files = sorted(os.listdir(timeseries_dir))[:how_many]
    timeseries_dict = {
        file.split(".")[0]: pd.read_csv(os.path.join(timeseries_dir, file), sep='\t', index_col=0)
        for file in timeseries_files
    }

    for ts, df in timeseries_dict.items():
        fig1 = go.Figure()
        fig2 = go.Figure()
        fig3 = go.Figure()

        for length, color in zip(lengths, ['green', 'red', 'blue']):
            filtered_df = df[df['length'] == length]
            fig1.add_trace(
                go.Scatter(
                    x=filtered_df['timepoint'],
                    y=filtered_df['bound'],
                    mode='lines',
                    name=f'Length: {length}',
                    line=dict(color=color))
            )

            fig2.add_trace(
                go.Scatter(
                    x=filtered_df['timepoint'],
                    y=filtered_df['heterologies'],
                    mode='lines',
                    name=f'Length: {length}',
                    line=dict(color=color))
            )

            fig3.add_trace(
                go.Scatter(
                    x=filtered_df['timepoint'],
                    y=filtered_df['homologies'],
                    mode='lines',
                    name=f'Length: {length}',
                    line=dict(color=color))
            )

        fig1.update_layout(
            title=dict(text="Filament bounds over time by Length of NPF", font=dict(size=18)),
            xaxis_title=dict(text="Time (no. unit)", font=dict(size=18)),
            yaxis_title=dict(text="Bounds (nts)", font=dict(size=18)),
            width=2000,
            height=1200
        )
        fig2.update_layout(
            title=dict(text="Filament bounds over time by Length of NPF", font=dict(size=18)),
            xaxis_title=dict(text="Time (no. unit)", font=dict(size=18)),
            yaxis_title=dict(text="Heterologies (nts)", font=dict(size=18)),
            width=2000,
            height=1200
        )
        fig3.update_layout(
            title=dict(text="Filament bounds over time by Length of NPF", font=dict(size=18)),
            xaxis_title=dict(text="Time (no. unit)", font=dict(size=18)),
            yaxis_title=dict(text="Homologies (nts)", font=dict(size=18)),
            width=2000,
            height=1200
        )

        fig1.write_image(os.path.join(plots_dir, ts+"_bounds.png"))
        fig2.write_image(os.path.join(plots_dir, ts+"_heterologies.png"))
        fig3.write_image(os.path.join(plots_dir, ts+"_homologies.png"))


def plot_population_timeseries(
        input_dir: str,
        output_dir: str,
        lengths: list
):
    popu_file = [f for f in os.listdir(input_dir) if "population" in f][0]
    df = pd.read_csv(os.path.join(input_dir, popu_file), sep='\t', index_col=0)

    fig = go.Figure()
    for length, color in zip(lengths, ['green', 'red', 'blue']):
        filtered_df = df[df['length'] == length]
        fig.add_trace(
            go.Scatter(
                x=filtered_df['timepoint'],
                y=filtered_df['prob_detect'],
                mode='lines',
                name=f'Length: {length}',
                line=dict(color=color))
        )

    fig.update_layout(
        title=dict(text="Aggregated timeseries for homologies, probability of experimental \n "
                        "detection according to crosslink density", font=dict(size=18)),
        xaxis_title=dict(text="Time (no. unit)", font=dict(size=18)),
        yaxis_title=dict(text="Probability of detection", font=dict(size=18)),
        width=2000,
        height=1200)

    fig.write_image(os.path.join(output_dir, "population_timeseries.png"))


def filament_contacts_heatmap(
        inputs_dir: str,
        outputs_dir: str,
        sieve: float = 0.,
        log_scale: bool = False,
        color_scale: str = "Mint"
):

    contacts_bins_files = [f for f in os.listdir(inputs_dir) if "filament_bins_contacts_matrix" in f]
    contacts_bins_dict = {
        file.split(".")[0]: pd.read_csv(os.path.join(inputs_dir, file), sep='\t')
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
            title=dict(text=f"{f_name} filament contacts per chromosome bins over time", font=dict(size=42)),
            yaxis_title=dict(text="Time (no. unit)", font=dict(size=36)),
            xaxis=dict(
                showticklabels=False,
                tickvals=chr_ticks_pos,
                ticktext=[f"chr{i + 1}" for i in chr_ticks]
            ),
            xaxis2=dict(
                tickmode="array",
                tickvals=chr_ticks_pos,
                ticktext=[f"chr{i+1}" for i in chr_ticks],
                tickfont=dict(size=24)
            ),
            yaxis=dict(
                tickfont=dict(size=22)
            ),
            yaxis2=dict(
                showticklabels=False,
            ),
            xaxis_showgrid=False,
            yaxis_showgrid=False,
            width=4400,
            height=2100)

        fig.write_image(os.path.join(outputs_dir, mat+"_heatmap.png"))


def dloop_contacts_heatmap(
        inputs_dir: str,
        outputs_dir: str,
        sieve: float = 0.,
        log_scale: bool = False,
        color_scale: str = "Oryel"
):

    contacts_bins_files = [f for f in os.listdir(inputs_dir) if "dloops_bins_contacts_matrix" in f]
    contacts_bins_dict = {
        file.split(".")[0]: pd.read_csv(os.path.join(inputs_dir, file), sep='\t')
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
            title=dict(text=f"{f_name} dloops contacts per chromosome bins over time", font=dict(size=42)),
            yaxis_title=dict(text="Time (no. unit)", font=dict(size=36)),
            xaxis=dict(
                showticklabels=False,
                tickvals=chr_ticks_pos,
                ticktext=[f"chr{i + 1}" for i in chr_ticks]
            ),
            xaxis2=dict(
                tickmode="array",
                tickvals=chr_ticks_pos,
                ticktext=[f"chr{i+1}" for i in chr_ticks],
                tickfont=dict(size=24)
            ),
            yaxis=dict(
                tickfont=dict(size=22)
            ),
            yaxis2=dict(
                showticklabels=False,
            ),
            xaxis_showgrid=False,
            yaxis_showgrid=False,
            width=4400,
            height=2100)

        fig.write_image(os.path.join(outputs_dir, mat+"_heatmap.png"))


def dloop_bins_count_barplot(
        inputs_dir: str,
        outputs_dir: str,
        sieve: float = 0.
):
    bins_contacts_count_files = [f for f in os.listdir(inputs_dir) if "dloops_bins_contacts_count" in f]
    bins_contacts_count_dict = {
        file.split(".")[0]: pd.read_csv(os.path.join(inputs_dir, file), sep='\t')
        for file in bins_contacts_count_files
    }

    chr_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
                  '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94']

    for file, df in bins_contacts_count_dict.items():
        f_name = file.split("_")[0]
        df = df.loc[df["contacts"] > sieve]

        fig = go.Figure()
        for i in range(1, 17):
            chr_df = df[df['bins'].str.startswith(f'chr{i}_')]
            if not chr_df.empty:
                fig.add_trace(
                    go.Bar(
                        x=chr_df['bins'],
                        y=chr_df['contacts'],
                        name=f'chr{i}',
                        marker_color=chr_colors[i-1]))

        fig.update_layout(
            title=f'{f_name} dloops make per bin count',
            xaxis_title='Bins',
            yaxis_title='Count',
            barmode='group')
        fig.write_image(os.path.join(outputs_dir, f'{f_name}_bins_contacts_count.png'))


def dloop_bins_avg_size_barplot(
        inputs_dir: str,
        outputs_dir: str,
        sieve: float = 0.
):
    bins_avg_size_files = [f for f in os.listdir(inputs_dir) if "dloops_bins_avg_size" in f]
    bins_avg_size_dict = {
        file.split(".")[0]: pd.read_csv(os.path.join(inputs_dir, file), sep='\t')
        for file in bins_avg_size_files
    }

    chr_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
                  '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94']

    for file, df in bins_avg_size_dict.items():
        f_name = file.split("_")[0]
        df = df.loc[df["average_size"] > sieve]

        fig = go.Figure()
        for i in range(1, 17):
            chr_df = df[df['bins'].str.startswith(f'chr{i}_')]
            if not chr_df.empty:
                fig.add_trace(
                    go.Bar(
                        x=chr_df['bins'],
                        y=chr_df['average_size'],
                        name=f'chr{i}',
                        marker_color=chr_colors[i-1]))

        fig.update_layout(
            title=f'{f_name} Average size of dloops made per bin',
            xaxis_title='Bins',
            yaxis_title='Average Size',
            barmode='group')
        fig.write_image(os.path.join(outputs_dir, f'{f_name}_bins_avg_size.png'))


if __name__ == "__main__":

    # plot_timeseries_trajectories(
    #     timeseries_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/timeseries",
    #     plots_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots",
    #     lengths=["LY", "L", "L500"],
    #     how_many=2
    # )
    #
    # filament_contacts_heatmap(
    #     inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0",
    #     outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots"
    # )
    #
    # dloop_contacts_heatmap(
    #     inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0",
    #     outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots"
    # )
    #
    # plot_population_timeseries(
    #     input_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0",
    #     output_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots",
    #     lengths=["LY", "L", "L500"]
    # )

    dloop_bins_count_barplot(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots"
    )

    dloop_bins_avg_size_barplot(
        inputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0",
        outputs_dir="/home/nicolas/Documents/Projects/dna_repair/data/records/test/simu_0/plots"
    )
