from os.path import join, dirname, exists
import pandas as pd
import numpy as np
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import plotly.io as pio

from typing import List
from utils.tools import detect_delimiter, sort_by_chr

#   Set as None to avoid SettingWithCopyWarning
pd.options.mode.chained_assignment = None

pio.renderers.default = 'browser'


def build_bins_from_genome(bin_size: int):

    chr_sizes = {
        "chr1": 230218, "chr2": 813184, "chr3": 316620, "chr4": 1531933, "chr5": 576874, "chr6": 270161,
        "chr7": 1090940, "chr8": 562643, "chr9": 439888, "chr10": 745751, "chr11": 666816, "chr12": 1078177,
        "chr13": 924431, "chr14": 784333, "chr15": 1091291, "chr16": 948066, "2_micron": 6318,
        "mitochondrion": 85779, "chr_artificial": 7828
    }

    chr_list = []
    chr_bins = []
    for c, l in chr_sizes.items():
        chr_list.append([c] * (l // bin_size + 1))
        chr_bins.append(np.arange(0, (l // bin_size + 1) * bin_size, bin_size))
    chr_list = np.concatenate(chr_list)
    chr_bins = np.concatenate(chr_bins)
    df_res = pd.DataFrame({
        'chr': chr_list,
        'chr_bins': chr_bins,
        'genome_bins': np.arange(0, len(chr_bins)*bin_size, bin_size)
    })
    return df_res


def rebin_contacts(df_unbinned: pd.DataFrame, bin_size: int):

    df_binned_template = build_bins_from_genome(bin_size)
    df_unbinned["end"] = df_unbinned["start"] + df_unbinned["sizes"]
    df_unbinned["start_bin"] = df_unbinned["start"] // bin_size * bin_size
    df_unbinned["end_bin"] = df_unbinned["end"] // bin_size * bin_size

    df_cross_bins = df_unbinned[df_unbinned["start_bin"] != df_unbinned["end_bin"]].copy()
    df_in_bin = df_unbinned.drop(df_cross_bins.index)
    df_in_bin["chr_bins"] = df_in_bin["start_bin"]

    df_cross_bins_a = df_cross_bins.copy()
    df_cross_bins_b = df_cross_bins.copy()
    df_cross_bins_a["chr_bins"] = df_cross_bins["start_bin"]
    df_cross_bins_b["chr_bins"] = df_cross_bins["end_bin"]

    fragments_columns = df_unbinned.filter(regex='^\d+$').columns.to_list()
    correction_factors = (df_cross_bins_b["end"] - df_cross_bins_b["chr_bins"]) / df_cross_bins_b["sizes"]
    for c in fragments_columns:
        df_cross_bins_a[c] *= (1 - correction_factors)
        df_cross_bins_b[c] *= correction_factors

    df_binned_contacts = pd.concat([df_cross_bins_a, df_cross_bins_b, df_in_bin])
    df_binned_contacts.drop(columns=["start_bin", "end_bin"], inplace=True)

    df_binned_contacts = df_binned_contacts.groupby(["chr", "chr_bins"]).sum().reset_index()
    df_binned_contacts = sort_by_chr(df_binned_contacts, 'chr_bins')
    df_binned_contacts = pd.merge(df_binned_template, df_binned_contacts,  on=['chr', 'chr_bins'], how='left')
    df_binned_contacts.drop(columns=["start", "end", "sizes"], inplace=True)
    df_binned_contacts.fillna(0, inplace=True)
    return df_binned_contacts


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


def main(
        input_path: str,
        bins_size: int,
        output_name: str,
        probes_to_keep: List[str] = None,
        excluded_chromosomes: List[str] = None,

):

    if not exists(input_path):
        raise FileNotFoundError(f"Input file {input_path} not found.")

    filename: str = input_path.split("/")[-1]
    filedir: str = dirname(input_path)
    samp_id: str = filename.split("_")[0]
    df_unbinned: pd.DataFrame = pd.read_csv(input_path, sep=detect_delimiter(input_path))
    df_unbinned: pd.DataFrame = df_unbinned[["chr", "start", "sizes"] + probes_to_keep]
    df_binned: pd.DataFrame = rebin_contacts(df_unbinned, bin_size=bins_size)

    df_binned = df_binned.groupby(by=["chr", "chr_bins", "genome_bins"], as_index=False).mean(numeric_only=True)
    df_binned = sort_by_chr(df_binned, 'chr_bins')
    df_binned = df_binned[~df_binned["chr"].isin(excluded_chromosomes)]

    df_freq = df_binned[["chr", "genome_bins", "chr_bins"]]
    df_freq.rename(columns={'chr_bins': 'start_bins'}, inplace=True)
    df_freq['end_bins'] = df_freq['start_bins'] + bins_size
    df_freq[['start_bins', 'end_bins']] = df_freq[['start_bins', 'end_bins']].astype('int32')
    df_freq['frequencies'] = df_binned[probes_to_keep].sum(axis=1, numeric_only=True)

    df_freq.to_csv(join(filedir, output_name), sep='\t', index=False)
    display_sshic_contacts(df=df_freq)


if __name__ == '__main__':
    main(
        input_path="../../data/inputs/sshic/AD403_frequencies.tsv",
        bins_size=20000,
        output_name="AD403_20kb.tsv",
        probes_to_keep=['18605', '18611', '18614', '18589'],
        excluded_chromosomes=["2_micron", "chr_artificial", "mitochondrion"]
    )
