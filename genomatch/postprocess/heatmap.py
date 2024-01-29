# import os
# import pandas as pd
# import numpy as np
# from plotly.subplots import make_subplots
# import plotly.graph_objs as go
#
#
# def contacts_heatmap(
#         inputs_dir: str,
#         outputs_dir: str,
#         contact_type: str,
#         sieve: float = 0.,
#         log_scale: bool = False,
#         color_scale: str = None
# ):
#
#     if contact_type == "filament":
#         file_pattern = "filament_bins_contacts_matrix"
#         if color_scale is None:
#             color_scale = "Aggrnyl"
#     elif contact_type == "dloop":
#         file_pattern = "dloops_bins_contacts_matrix"
#         if color_scale is None:
#             color_scale = "Oryel"
#     else:
#         raise ValueError("Invalid contact_type. Choose either 'filament' or 'dloop'.")
#
#     contacts_bins_files = [f for f in os.listdir(inputs_dir) if file_pattern in f]
#     contacts_bins_dict = {
#         file.split(".")[0]: pd.read_csv(os.path.join(inputs_dir, file), sep='\t', index_col=0)
#         for file in contacts_bins_files
#     }
#
#     chr_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
#                   '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94']
#
#     for mat, df in contacts_bins_dict.items():
#         f_name = mat.split("_")[0]
#         df[df <= sieve] = np.nan
#         if log_scale:
#             z_min = df.min().min()
#             z_max = df.max().max()
#             z = np.log10(df.to_numpy())
#         else:
#             z_min = None
#             z_max = None
#             z = df.to_numpy()
#
#         fig = make_subplots(rows=2, cols=1, row_heights=[0.97, 0.03],
#                             vertical_spacing=0.02, specs=[[{'type': 'heatmap'}], [{'type': 'bar'}]])
#
#         heatmap = go.Heatmap(
#             z=z,
#             x=df.columns.values,
#             y=df.index.values,
#             colorscale=color_scale,
#             zmin=z_min,
#             zmax=z_max,
#             showscale=True
#         )
#
#         x_colors = []
#         chr_ticks = []
#         chr_ticks_pos = []
#         prev_chr = None
#         chr_start = 0
#         for i, col in enumerate(df.columns):
#             chr_num = int(col.split("_")[0][3:]) - 1
#             x_colors.append(chr_colors[chr_num % len(chr_colors)])
#             if prev_chr != chr_num:
#                 if prev_chr is not None:
#                     chr_ticks_pos.append((i + chr_start) / 2)
#                 chr_ticks.append(chr_num)
#                 chr_start = i
#                 prev_chr = chr_num
#         chr_ticks_pos.append((len(df.columns) + chr_start) / 2)
#
#         color_bar = go.Bar(
#             x=df.columns,
#             y=[1] * len(df.columns),
#             marker=dict(color=x_colors, line=dict(width=0)),
#             showlegend=False,
#             hoverinfo='none'
#         )
#
#         fig.add_trace(heatmap, row=1, col=1)
#         fig.add_trace(color_bar, row=2, col=1)
#         fig['layout']['yaxis']['autorange'] = "reversed"
#
#         fig.update_layout(
#             title=dict(text=f"{f_name} {contact_type} contacts per chromosome bins over time", font=dict(size=42)),
#             yaxis_title=dict(text="Time (no. unit)", font=dict(size=36)),
#             xaxis=dict(
#                 showticklabels=False,
#                 tickvals=chr_ticks_pos,
#                 ticktext=[f"chr{i + 1}" for i in chr_ticks]
#             ),
#             xaxis2=dict(
#                 tickmode="array",
#                 tickvals=chr_ticks_pos,
#                 ticktext=[f"chr{i + 1}" for i in chr_ticks],
#                 tickfont=dict(size=16)
#             ),
#             yaxis=dict(
#                 tickfont=dict(size=15)
#             ),
#             yaxis2=dict(
#                 showticklabels=False,
#             ),
#             xaxis_showgrid=False,
#             yaxis_showgrid=False,
#             width=2900,
#             height=1400)
#
#         fig.write_image(os.path.join(outputs_dir, f"{mat}_heatmap.png"))
