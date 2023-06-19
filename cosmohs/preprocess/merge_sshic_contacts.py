import os
import pandas as pd
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import plotly.io as pio

from typing import List
from utils.tools import detect_delimiter, sort_by_chr

#   Set as None to avoid SettingWithCopyWarning
pd.options.mode.chained_assignment = None

pio.renderers.default = 'browser'


def display_sshic_contacts(df: pd.DataFrame):
    chr_colors = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
        '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94'
    ]

    # Create the subplot for both the line plot and the color bar
    fig = make_subplots(rows=2, cols=1, row_heights=[0.92, 0.03],
                        vertical_spacing=0.05, specs=[[{'type': 'xy'}], [{'type': 'bar'}]])

    curve = go.Scatter(x=df['genome_bins'], y=df['frequencies'], mode='lines', showlegend=False)

    x_colors = []
    chr_ticks = []
    chr_ticks_pos = []
    prev_chr = None
    chr_start = 0
    for i, chrom in enumerate(df["chr"]):
        chr_num = int(chrom[3:]) - 1
        x_colors.append(chr_colors[chr_num % len(chr_colors)])
        if prev_chr != chr_num:
            if prev_chr is not None:
                chr_ticks_pos.append(df['genome_bins'].iloc[chr_start + ((i - chr_start) // 2)])
            chr_ticks.append(f"chr{chr_num + 1}")
            chr_start = i
            prev_chr = chr_num

    chr_ticks_pos.append(df['genome_bins'].iloc[chr_start + ((len(df["chr"]) - chr_start) // 2)])

    color_bar = go.Bar(
        x=df["genome_bins"],
        y=[1] * len(df["chr"]),
        marker=dict(color=x_colors, line=dict(width=0)),
        showlegend=False,
        hoverinfo='none'
    )

    fig.add_trace(curve, row=1, col=1)
    fig.add_trace(color_bar, row=2, col=1)

    fig.update_layout(
        yaxis_title="Contact Frequencies",
        xaxis=dict(
            tickfont=dict(size=10)
        ),
        xaxis2=dict(
            tickmode="array",
            tickvals=chr_ticks_pos,
            ticktext=chr_ticks,
            tickfont=dict(size=11)
        ),
        yaxis2=dict(
            showticklabels=False,
        ),
        xaxis_showgrid=False,
        yaxis_showgrid=False,
        barmode='stack',
        hovermode='x',
        width=1400,
        height=660
    )

    fig.write_image("../../data/inputs/sshic_contacts_distribution.png")


def merge_contacts(
        inputs_dir: str,
        bins_size: int,
        probes_to_keep: List[str],
):
    """
    Merge and average SSHiC binned contacts.

    Parameters
    ----------
    inputs_dir : str
        Path to the directory containing the SSHiC files.
    bins_size : int
        Size of the bins for averaging.
    probes_to_keep : Optional[List[str]], default=None
        List of probes to keep in the output dataframe. If None, all probes will be used.
    Returns
    -------
    None
    """
    samples = os.listdir(inputs_dir)
    df_merged: pd.DataFrame = pd.DataFrame()
    excluded_chr = ["2_micron", "chr_artificial", "mitochondrion"]
    for samp in samples:
        path = os.path.join(inputs_dir, samp)
        tmp_df: pd.DataFrame = pd.read_csv(path, sep=detect_delimiter(path))
        df_merged = pd.concat((df_merged, tmp_df))

    df_grouped: pd.DataFrame = df_merged.groupby(
        by=["chr", "chr_bins", "genome_bins"], as_index=False).mean(numeric_only=True)

    df_grouped = sort_by_chr(df_grouped, col1='chr', col2='chr_bins')
    df_grouped = df_grouped[~df_grouped["chr"].isin(excluded_chr)]

    df_freq_avg: pd.DataFrame = df_grouped[["chr", "genome_bins", "chr_bins"]]
    df_freq_avg.rename(columns={'chr_bins': 'start_bins'}, inplace=True)
    df_freq_avg['end_bins'] = df_freq_avg['start_bins'] + bins_size
    df_freq_avg[['start_bins', 'end_bins']] = df_freq_avg[['start_bins', 'end_bins']].astype('int64')

    df_freq_avg['frequencies'] = df_grouped[probes_to_keep].sum(axis=1, numeric_only=True)
    df_freq_avg.to_csv(
        os.path.join(inputs_dir, f"LeftDSB_sshic_contacts_{bins_size//1000}kb.tsv"), sep='\t', index=False)

    display_sshic_contacts(df=df_freq_avg)


if __name__ == '__main__':
    merge_contacts(
        inputs_dir="../../data/inputs/sshic/donor_free",
        bins_size=20000,
        probes_to_keep=['18605', '18611', '18614', '18589'],
    )
