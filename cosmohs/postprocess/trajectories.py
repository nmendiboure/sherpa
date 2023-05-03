import os
import re
import numpy as np
import pandas as pd
import plotly.graph_objs as go


def plot_timeseries(
        inputs_dir: str,
        outputs_dir: str,
        plot_type: str,
        how_many: int = 10
):
    if plot_type == "trajectories":
        pattern = re.compile(r'timeseries_cell_(\d+)\.tsv')
        timeseries_files = os.listdir(inputs_dir)
        timeseries_files = [f for f in timeseries_files if pattern.match(f)]
        timeseries_files = sorted(timeseries_files, key=lambda f: int(pattern.match(f).group(1)))
        timeseries_files = timeseries_files[:how_many]

        timeseries_dict = {
            file.split(".")[0]: pd.read_csv(os.path.join(inputs_dir, file), sep='\t', index_col=0)
            for file in timeseries_files
        }
    elif plot_type == "population":
        popu_file = [f for f in os.listdir(inputs_dir) if "population" in f][0]
        timeseries_dict = {
            popu_file.split(".")[0]: pd.read_csv(os.path.join(inputs_dir, popu_file), sep='\t', index_col=0)
        }
    else:
        raise ValueError("Invalid plot_type. Choose either 'trajectories' or 'population'.")

    for ts, df in timeseries_dict.items():
        filament_names = df["filament"].unique()
        if plot_type == "trajectories":
            fig1 = go.Figure()
            fig2 = go.Figure()
            fig3 = go.Figure()
            for length, color in zip(filament_names, ['green', 'red', 'blue']):
                filtered_df = df[df['filament'] == length]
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
                title=dict(text="Filament heterologies over time by Length of NPF", font=dict(size=18)),
                xaxis_title=dict(text="Time (no. unit)", font=dict(size=18)),
                yaxis_title=dict(text="Heterologies (nts)", font=dict(size=18)),
                width=2000,
                height=1200
            )
            fig3.update_layout(
                title=dict(text="Filament homologies over time by Length of NPF", font=dict(size=18)),
                xaxis_title=dict(text="Time (no. unit)", font=dict(size=18)),
                yaxis_title=dict(text="Homologies (nts)", font=dict(size=18)),
                width=2000,
                height=1200
            )

            fig1.write_image(os.path.join(outputs_dir, ts+"_bounds.png"))
            fig2.write_image(os.path.join(outputs_dir, ts+"_heterologies.png"))
            fig3.write_image(os.path.join(outputs_dir, ts+"_homologies.png"))
        elif plot_type == "population":

            fig = go.Figure()
            filament_names = df["filament"].unique()
            for length, color in zip(filament_names, ['green', 'red', 'blue']):
                filtered_df = df[df['filament'] == length]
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
            fig.write_image(os.path.join(outputs_dir, "population_timeseries.png"))


def filament_view(
        inputs_dir: str,
        outputs_dir: str,
        how_many: int = 10
):

    matrices_dict: dict = {}
    for filename in os.listdir(inputs_dir):
        if filename.endswith(".npz"):
            prefix, cell_num = re.match(r"(.+)_footprint_cell_(\d+)\.npz", filename).groups()
            cell_num = int(cell_num)
            if prefix not in matrices_dict:
                matrices_dict[prefix] = []
            matrices_dict[prefix].append((filename, cell_num))

    for prefix, file_list in matrices_dict.items():
        file_list.sort(key=lambda x: x[1])
        matrices_dict[prefix] = [np.load(os.path.join(inputs_dir, f[0]))["data"] for f in file_list[:how_many]]

    for filament in matrices_dict:
        for ii_mat, mat in enumerate(matrices_dict[filament]):
            colors = {
                0: 'rgb(240,240,240)',
                1: 'rgb(135,206,235)',
                2: 'rgb(144,238,144)',
                3: 'rgb(0,0,200)',
                4: 'rgb(0,100,0)'
            }

            heatmap_data = go.Heatmap(
                z=mat,
                colorscale=[[i / 4, c] for i, c in colors.items()],
            )

            fig = go.Figure(data=[heatmap_data])
            fig.update_layout(
                title='Position state evolution over time',
                xaxis_title='Position',
                yaxis_title='Time',
                width=4400,
                height=2100
            )

            fig.write_image(os.path.join(outputs_dir, f"{filament}_occupancy_view_cell_{ii_mat}.png"))
