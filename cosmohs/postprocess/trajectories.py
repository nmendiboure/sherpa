import os
import pandas as pd
import plotly.graph_objs as go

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
