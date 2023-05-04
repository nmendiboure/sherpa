import os
import re
import numpy as np
import plotly.graph_objs as go
from collections import defaultdict
from itertools import islice


def load_data(file_path):
    data = np.load(file_path)
    return data["matrix"], data["rad54"], data["rdh54"]


def filament_view(inputs_dir: str, outputs_dir: str, how_many: int = 10):
    data_dict: dict = defaultdict(list)

    for filename in os.listdir(inputs_dir):
        match = re.match(r"(.+)_footprint_cell_(\d+)\.npz", filename)
        if match:
            prefix, cell_num = match.groups()
            cell_num = int(cell_num)
            data_dict[prefix].append((filename, cell_num))

    for prefix, file_list in data_dict.items():
        file_list.sort(key=lambda x: x[1])
        matrices, rad54s, rdh54s = \
            zip(*[load_data(os.path.join(inputs_dir, f[0])) for f in islice(file_list, how_many)])
        data_dict[prefix] = {
            "matrix": list(matrices),
            "rad54": list(rad54s),
            "rdh54": list(rdh54s)
        }

    for filament in data_dict:
        for ii_mat, mat in enumerate(data_dict[filament]["matrix"]):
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
                showscale=False
            )

            fig = go.Figure(data=[heatmap_data])
            fig['layout']['yaxis']['autorange'] = "reversed"
            fig.update_layout(
                title='Position state evolution over time',
                xaxis_title='Position',
                yaxis_title='Time',
                width=2100,
                height=950,
                margin=dict(l=60, r=50, t=75, b=50)
            )

            legend_x, legend_y = 0.5, 1.04
            square_size = 0.015
            gap = 0.03

            for i, (state, color) in enumerate(colors.items()):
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
                                         4: "Homologous, invaded"}[state],
                                   showarrow=False,
                                   xanchor="left",
                                   font=dict(size=14, family="Arial Bold"))

            fig.write_image(os.path.join(outputs_dir, f"{filament}_occupancy_view_cell_{ii_mat}.png"))
