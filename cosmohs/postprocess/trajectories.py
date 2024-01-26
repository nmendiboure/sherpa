# import os
# from os.path import join
# import re
# import numpy as np
# import pandas as pd
# import plotly.graph_objs as go
# import seaborn as sns
#
#
# def generate_colors(n):
#     colors_in_rgb = sns.color_palette("hls", n)
#     plotly_colors = []
#     for color in colors_in_rgb:
#         scaled_color = [int(x * 255) for x in color]
#         plotly_colors.append('rgb({0}, {1}, {2})'.format(*scaled_color))
#     return plotly_colors
#
#
# def plot_trajectory(
#         input_path: str,
#         outputs_dir: str,
#         how_many: int = 25
# ):
#     w = 3200
#     h = 1700
#     s = 1.17
#
#     filament_names = input_path.split("/")[-1].split("_")[0]
#     timeseries_type = input_path.split("/")[-1].split("_")[1]
#     prefix = filament_names + "_" + timeseries_type
#     outputs_path = join(outputs_dir, prefix) + "_trajectory"
#     file_npz = np.load(input_path)
#     matrix = file_npz["matrix"][:how_many]
#
#     for i, row in enumerate(matrix):
#         fig = go.Figure()
#         fig.add_trace(
#             go.Scatter(
#                 x=np.arange(len(row)),
#                 y=row,
#                 mode='lines',
#                 name=f': {filament_names} cell {i}'
#             )
#         )
#
#         fig.update_layout(
#             title=dict(text=f"Trajectory of {filament_names}, cell {i}", font=dict(size=24)),
#             xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
#             yaxis_title=dict(text="NPFs", font=dict(size=22)),
#             xaxis=dict(
#                 tickfont=dict(size=18)
#             ),
#             yaxis=dict(
#                 tickfont=dict(size=18)
#             ),
#             width=w,
#             height=h
#         )
#
#         fig.write_image(outputs_path, scale=s, format='png')

    # if plot_type == "trajectories":
    #     pattern = re.compile(r'timeseries_cell_(\d+)\.tsv')
    #
    #     timeseries_files = os.listdir(inputs_dir)
    #     timeseries_files = [f for f in timeseries_files if pattern.match(f)]
    #     timeseries_files = sorted(timeseries_files, key=lambda f: int(pattern.match(f).group(1)))
    #     timeseries_files = timeseries_files[:how_many]
    #
    #     timeseries_dict = {
    #         file.split(".")[0]: pd.read_csv(join(inputs_dir, file), sep='\t', index_col=0)
    #         for file in timeseries_files
    #     }
    # elif plot_type == "population":
    #     aggregated_files = [f for f in os.listdir(inputs_dir) if "aggregates" in f]
    #     timeseries_dict = {
    #         file.split("_")[0]: pd.read_csv(join(inputs_dir, file), sep='\t', index_col=0) for file in aggregated_files
    #     }
    # else:
    #     raise ValueError("Invalid plot_type. Choose either 'trajectories' or 'population'.")
    #
    # for key, df in timeseries_dict.items():
    #     filament_names = df["filament"].unique()
    #     colors = generate_colors(n=len(filament_names))
    #     if plot_type == "trajectories":
    #         fig1 = go.Figure()
    #         fig2 = go.Figure()
    #         fig3 = go.Figure()
    #         for name, color in zip(filament_names, colors):
    #             filtered_df = df[df['filament'] == name]
    #             fig1.add_trace(
    #                 go.Scatter(
    #                     x=filtered_df['timepoint'],
    #                     y=filtered_df['bound'],
    #                     mode='lines',
    #                     name=f'Filament: {name}',
    #                     line=dict(color=color))
    #             )
    #
    #             fig2.add_trace(
    #                 go.Scatter(
    #                     x=filtered_df['timepoint'],
    #                     y=filtered_df['heterologies'],
    #                     mode='lines',
    #                     name=f'Filament: {name}',
    #                     line=dict(color=color))
    #             )
    #
    #             fig3.add_trace(
    #                 go.Scatter(
    #                     x=filtered_df['timepoint'],
    #                     y=filtered_df['homologies'],
    #                     mode='lines',
    #                     name=f'Filament: {name}',
    #                     line=dict(color=color))
    #             )
    #
    #         fig1.update_layout(
    #             title=dict(text="Filament bounds over time by NPF", font=dict(size=24)),
    #             xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
    #             yaxis_title=dict(text="Bounds (nts)", font=dict(size=22)),
    #             xaxis=dict(
    #                 tickfont=dict(size=18)
    #             ),
    #             yaxis=dict(
    #                 tickfont=dict(size=18)
    #             ),
    #             width=w,
    #             height=h
    #         )
    #         fig2.update_layout(
    #             title=dict(text="Filament heterologies over time by  NPF", font=dict(size=24)),
    #             xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
    #             yaxis_title=dict(text="Heterologies (nts)", font=dict(size=22)),
    #             xaxis=dict(
    #                 tickfont=dict(size=18)
    #             ),
    #             yaxis=dict(
    #                 tickfont=dict(size=18)
    #             ),
    #             width=w,
    #             height=h
    #         )
    #         fig3.update_layout(
    #             title=dict(text="Filament homologies over time by  NPF", font=dict(size=24)),
    #             xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
    #             yaxis_title=dict(text="Homologies (nts)", font=dict(size=22)),
    #             xaxis=dict(
    #                 tickfont=dict(size=18)
    #             ),
    #             yaxis=dict(
    #                 tickfont=dict(size=18)
    #             ),
    #             width=w,
    #             height=h
    #         )
    #
    #         fig1.write_image(join(outputs_dir, key+"_bounds.png"), scale=s)
    #         fig2.write_image(join(outputs_dir, key+"_heterologies.png"), scale=s)
    #         fig3.write_image(join(outputs_dir, key+"_homologies.png"), scale=s)
    #     elif plot_type == "population":
    #
    #         fig = go.Figure()
    #         filament_names = df["filament"].unique()
    #         colors = generate_colors(n=len(filament_names))
    #         for name, color in zip(filament_names, colors):
    #             filtered_df = df[df['filament'] == name]
    #             fig.add_trace(
    #                 go.Scatter(
    #                     x=filtered_df['timepoint'],
    #                     y=filtered_df['prob_detect'],
    #                     mode='lines',
    #                     name=f'Filament: {name}',
    #                     line=dict(color=color))
    #             )
    #
    #         fig.update_layout(
    #             title=dict(text=f"Aggregated Dloop Capture on {key}, probability of experimental\n "
    #                             "detection according to crosslink density", font=dict(size=24)),
    #             xaxis_title=dict(text="Time (no. unit)", font=dict(size=22)),
    #             yaxis_title=dict(text="Probability of detection", font=dict(size=22)),
    #             xaxis=dict(
    #                 tickfont=dict(size=18)
    #             ),
    #             yaxis=dict(
    #                 tickfont=dict(size=18)
    #             ),
    #             legend=dict(
    #                 font=dict(size=24)
    #             ),
    #             width=w,
    #             height=h)
    #         fig.write_image(join(outputs_dir, f"{key}_DLC_aggregated.png"), scale=s)
