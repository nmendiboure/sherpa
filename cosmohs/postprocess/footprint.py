import os
import re
import numpy as np
import plotly.graph_objs as go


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
