# import os
# import pandas as pd
# import plotly.graph_objs as go
#
#
# def dloop_bins_barplot(
#         inputs_dir: str,
#         outputs_dir: str,
#         plot_type: str = 'count',
#         sieve: float = 0.
# ):
#     if plot_type not in ['count', 'avg_size']:
#         raise ValueError("plot_type must be either 'count' or 'avg_size'.")
#
#     file_prefix = "dloops_bins_count" if plot_type == 'count' else "dloops_bins_avg_size"
#     yaxis_title = 'Count' if plot_type == 'count' else 'Average Size'
#
#     files = [f for f in os.listdir(inputs_dir) if file_prefix in f]
#     data_dict = {
#         file.split(".")[0]: pd.read_csv(os.path.join(inputs_dir, file), sep='\t')
#         for file in files
#     }
#
#     chr_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
#                   '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94']
#
#     w, h = 2200, 1100
#     for file, df in data_dict.items():
#         f_name = file.split("_")[0]
#         df = df.loc[df[plot_type] > sieve]
#
#         fig = go.Figure()
#         for i in range(1, 17):
#             chr_df = df[df['bins'].str.startswith(f'chr{i}_')]
#             if not chr_df.empty:
#                 fig.add_trace(
#                     go.Bar(
#                         x=chr_df['bins'],
#                         y=chr_df[plot_type],
#                         name=f'chr{i}',
#                         marker_color=chr_colors[i-1]))
#
#         fig.update_layout(
#             title=f'{f_name} {yaxis_title} of dloops made per bin',
#             xaxis_title='Bins',
#             yaxis_title=yaxis_title,
#             barmode='group',
#             height=h,
#             width=w)
#
#         fig.write_image(os.path.join(outputs_dir, f'{f_name}_dloops_bins_{plot_type}.png'))
