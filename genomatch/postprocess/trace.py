# import os
# import re
# import numpy as np
# import plotly.graph_objs as go
# from collections import defaultdict
# from itertools import islice
#
#
# def load_data(file_path):
#     data = np.load(file_path)
#     return data["matrix"], data["rad54"], data["rdh54"]
#
#
# def get_protein_scatter_data(proteins_positions, y_value, colors):
#     non_zero_indices = np.nonzero(proteins_positions)[0]
#     x_data = non_zero_indices
#     y_data = np.full(len(non_zero_indices), y_value)
#     colors_data = [colors[pos] for pos in proteins_positions[non_zero_indices]]
#
#     return go.Scatter(
#         x=x_data,
#         y=y_data,
#         mode='markers',
#         marker=dict(color=colors_data, size=10),
#         showlegend=False
#     )
#
#
# def filament_view(inputs_dir: str, outputs_dir: str, timestep=1, how_many: int = 25):
#     data_dict: dict = defaultdict(list)
#
#     for filename in os.listdir(inputs_dir):
#         match = re.match(r"(.+)_trace_cell_(\d+)\.npz", filename)
#         if match:
#             prefix, cell_num = match.groups()
#             cell_num = int(cell_num)
#             data_dict[prefix].append((filename, cell_num))
#
#     for prefix, file_list in data_dict.items():
#         file_list.sort(key=lambda x: x[1])
#         matrices, rad54s, rdh54s = \
#             zip(*[load_data(os.path.join(inputs_dir, f[0])) for f in islice(file_list, how_many)])
#         data_dict[prefix] = {
#             "matrix": list(matrices),
#             "rad54": list(rad54s),
#             "rdh54": list(rdh54s)
#         }
#
#     for filament in data_dict:
#         for ii_cell, mat in enumerate(data_dict[filament]["matrix"]):
#             colors_heatmap_full = {
#                 0: 'rgb(240,240,240)',
#                 1: 'rgb(135,206,235)',
#                 2: 'rgb(144,238,144)',
#                 3: 'rgb(0,0,200)',
#                 4: 'rgb(0,100,0)'
#             }
#
#             colors_heatmap = {k: v for k, v in colors_heatmap_full.items() if k in np.unique(mat)}
#
#             colors_rad54_rdh54 = {
#                 5: 'rgb(178,34,34)',
#                 6: 'rgb(255,127,80)'
#             }
#
#             heatmap_data = go.Heatmap(
#                 z=mat,
#                 colorscale=[[i / np.max(mat), c] for i, c in colors_heatmap.items()],
#                 showscale=False
#             )
#
#             rad54_pos = data_dict[filament]['rad54'][ii_cell]
#             rdh54_pos = data_dict[filament]['rdh54'][ii_cell]
#             rad54_rdh54_positions = np.zeros(mat.shape[1], dtype="int16")
#             rad54_rdh54_positions[rad54_pos.ravel()] = 5
#             rad54_rdh54_positions[rdh54_pos.ravel()] = 6
#
#             protein_scatter = get_protein_scatter_data(rad54_rdh54_positions, 20, colors_rad54_rdh54)
#             fig = go.Figure(data=[heatmap_data, protein_scatter])
#             w, h = 2100, 950
#             fig.update_layout(
#                 title='Position state evolution over time',
#                 xaxis_title='Position',
#                 yaxis_title='Time',
#                 width=w,
#                 height=h,
#                 margin=dict(l=60, r=50, t=100, b=50)
#             )
#
#             fig.update_xaxes(range=[0, mat.shape[1]], tickfont=dict(size=12))
#             y_range = [mat.shape[0], 0]
#             y_tickvals = np.arange(0, mat.shape[0], 100)[::-1]
#             y_ticktext = np.array([str(i*timestep) for i in y_tickvals])
#             fig.update_yaxes(
#                 range=y_range,
#                 tickmode='array',
#                 tickvals=y_tickvals,
#                 ticktext=y_ticktext,
#                 tickfont=dict(size=12))
#
#             legend_x, legend_y = 0.3, 1.04
#             square_size = 0.015
#             gap = 0.03
#
#             all_colors = colors_heatmap | colors_rad54_rdh54
#             for i, (state, color) in enumerate(all_colors.items()):
#                 fig.add_shape(type="rect",
#                               x0=legend_x + i * (square_size + gap + 0.05),
#                               x1=legend_x + square_size + i * (square_size + gap + 0.05),
#                               y0=legend_y, y1=legend_y + square_size,
#                               xref="paper", yref="paper",
#                               fillcolor=color,
#                               line=dict(width=0))
#
#                 fig.add_shape(type="rect",
#                               x0=legend_x + i * (square_size + gap + 0.05),
#                               x1=legend_x + square_size + i * (square_size + gap + 0.05),
#                               y0=legend_y, y1=legend_y + square_size,
#                               xref="paper", yref="paper",
#                               fillcolor=color,
#                               line=dict(color="black", width=1))
#
#                 fig.add_annotation(x=legend_x + i * (square_size + gap + 0.05),
#                                    y=legend_y,
#                                    xref="paper", yref="paper",
#                                    text={0: "Free site",
#                                          1: "Heterologous, not invaded",
#                                          2: "Homologous, not invaded",
#                                          3: "Heterologous, invaded",
#                                          4: "Homologous, invaded",
#                                          5: "RAD54",
#                                          6: "RDH54"}[state],
#                                    showarrow=False,
#                                    xanchor="left",
#                                    font=dict(size=14, family="Arial Bold"))
#
#             fig.write_image(os.path.join(outputs_dir, f"{filament}_occupancy_view_cell_{ii_cell}.png"))
