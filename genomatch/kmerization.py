import os
from os.path import join, dirname, exists
import pickle
import json
import numpy as np
import pandas as pd
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from itertools import product
from multiprocessing import Pool
from typing import List

from genomatch.classes.genome import Genome
from genomatch.utils.regex import find_kmers_index
from genomatch.utils.tools import sort_by_chr, detect_delimiter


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


def sshic_format(input_path: str, bins_size: int, output_name: str,
                 probes_to_keep: List[str] = None, excluded_chromosomes: List[str] = None):

    if not exists(input_path):
        raise FileNotFoundError(f"Input file {input_path} not found.")

    filename: str = input_path.split("/")[-1]
    filedir: str = dirname(input_path)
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


def split_chr_in_bins(bin_size: int, chr_sizes: dict) -> list:
    chr_bins = []
    for chr_id, size in chr_sizes.items():
        nb_bins = size // bin_size + 1
        for bin_ in range(nb_bins):
            chr_bins.append(f"chr{chr_id}_{bin_*bin_size}_{(bin_ + 1) * bin_size}")
    return chr_bins


def split_sequence(seq: str, kmer: int):
    n = len(seq) - kmer + 1
    return [seq[i:i + kmer].lower() for i in range(n)]


def generate_kmers(kmer_size: int, alphabet: str = "acgt"):
    kmers_list = product(alphabet, repeat=kmer_size)
    return [''.join(kmer) for kmer in kmers_list]


def index_kmer(args):
    ii_k, kmer, ksize, genome, binning = args
    genome_count = 0
    kmer_occ = []
    for chr_id, chr_sequence in genome.chr_sequences.items():
        watson_positions = find_kmers_index(chr_sequence[1], kmer)
        crick_positions = find_kmers_index(chr_sequence[-1], kmer)
        genome_count += len(watson_positions) + len(crick_positions)
        for w_pos in watson_positions:
            binn = w_pos // binning * binning
            kmer_occ.append([chr_id, 1, w_pos, binn])
        for c_pos in crick_positions:
            # bins need to be in the same order as the watson strand
            # we need to reverse the crick position
            # WATSON_START = CHR_SIZE - (CRICK_START + KSIZE)
            # CRICK_START = CHR_SIZE - WATSON_START + KSIZE
            w_pos = len(chr_sequence[1]) - c_pos - ksize
            binn = w_pos // binning * binning
            kmer_occ.append([chr_id, -1, c_pos, binn])

    kmer_occ = np.array(kmer_occ, dtype=np.int64)
    return kmer, kmer_occ


def index_all_kmers(genome: Genome, kmers: list, ksize: int, binning: int, cpu: int = 1):
    args = [(ii_k, kmer, ksize, genome, binning) for ii_k, kmer in enumerate(kmers)]
    if cpu > 1:
        with Pool(cpu) as p:
            results = p.map(index_kmer, args)
            kmers_occ = {kmer: occ for kmer, occ in results}
            kmers_occ = dict(sorted(kmers_occ.items(), key=lambda x: x[0].lower()))
    else:
        kmers_occ = {}
        for arg in args:
            kmer, kmer_occ = index_kmer(arg)
            kmers_occ[kmer] = kmer_occ

    kmers_occ = dict(kmers_occ)
    return kmers_occ


def kmer_bin_count(args):
    chr_bins, kmer, kmer_occ, binning = args
    nb_bins = len(chr_bins)
    counts = np.zeros(nb_bins, dtype=np.int64)
    for ii_c, cb in enumerate(chr_bins):
        chr_id, bin_start, bin_end = cb.split("_")
        chr_id = int(chr_id[3:])
        bin_start = int(bin_start)
        count = np.sum((kmer_occ[:, 0] == chr_id) & (kmer_occ[:, 3] == bin_start))
        counts[ii_c] = count
    return kmer, counts


def count_all_kmers(kmers_occ: dict, chr_bins: list, binning: int, hic: pd.DataFrame, cpu: int = 1):
    args = [(chr_bins, kmer, kmer_occ, binning) for kmer, kmer_occ in kmers_occ.items()]
    if cpu > 1:
        with Pool(cpu) as p:
            results = p.map(kmer_bin_count, args)
            kmers_counts = {kmer: counts for kmer, counts in results}
            kmers_counts = dict(sorted(kmers_counts.items(), key=lambda x: x[0].lower()))
    else:
        kmers_counts = {}
        for arg in args:
            kmer, counts = kmer_bin_count(arg)
            kmers_counts[kmer] = counts

    mat = np.array([counts for counts in kmers_counts.values()])
    hic_mat = hic["frequencies"].to_numpy()
    mat2 = mat * hic_mat
    mat3 = mat2 / np.sum(mat2)
    res_mat = np.cumsum(mat3, axis=1)
    return res_mat


def extract_sub_index(kmers_occ: dict, sub_kmers_list: list):
    sub_kmers_index = {}
    for kmer in sub_kmers_list:
        if kmer in kmers_occ:
            sub_kmers_index[kmer] = kmers_occ[kmer]
    return sub_kmers_index


def extract_sub_mat(mat: np.ndarray, kmers_list: list, sub_kmers_list: list):
    sub_mat = np.zeros((len(sub_kmers_list), mat.shape[1]), dtype=np.float64)
    for i, kmer in enumerate(sub_kmers_list):
        if kmer in kmers_list:
            sub_mat[i] = mat[kmers_list.index(kmer)]
    return sub_mat


def main(n_threads: int, ksize: int, genome_path: str, hic_path: str, filaments_path: str, bin_size: int):
    cpu = n_threads
    kmers_list = sorted(generate_kmers(ksize, "acgt"))
    
    # paths
    cwd = os.getcwd()
    data_dir = join(dirname(cwd), "data")
    inputs_dir = join(data_dir, "inputs")
    index_dir = join(inputs_dir, "index")
    matrix_dir = join(inputs_dir, "matrix")
    if not exists(index_dir):
        os.mkdir(index_dir)
    if not exists(matrix_dir):
        os.mkdir(matrix_dir)

    # genome
    genome_name = genome_path.split("/")[-1].split(".")[0]
    genome = Genome(genome_name)
    genome.read_fasta(genome_path)

    chr_info = {
        1: 230218, 2: 813184, 3: 316620, 4: 1531933, 5: 576874, 6: 270161, 7: 1090940, 8: 562643,
        9: 439888, 10: 745751, 11: 666816, 12: 1078177, 13: 924431, 14: 784333, 15: 1091291, 16: 948066
    }

    chr_bins = split_chr_in_bins(bin_size, chr_info)

    if not exists(hic_path):
        raise FileNotFoundError(f"{hic_path} not found")
    df_hic = pd.read_csv(hic_path, sep="\t")

    if not exists(filaments_path):
        raise FileNotFoundError(f"{filaments_path} not found")

    with open(filaments_path, "r") as f:
        filaments_dict_seq = json.load(f)
    # index kmers
    if exists(join(index_dir, f"{genome_name}_kmersIndex20kb.pkl")):
        with open(join(index_dir, f"{genome_name}_kmersIndex20kb.pkl"), "rb") as f:
            kmers_occ = pickle.load(f)
    else:
        kmers_occ = index_all_kmers(genome, kmers_list, ksize, bin_size, cpu=cpu)

        with open(join(index_dir, f"{genome_name}_kmersIndex20kb.pkl"), "wb") as f:
            pickle.dump(kmers_occ, f)

    # binned kmers matrix
    if exists(join(matrix_dir, f"{genome_name}_kmersMat20kb.pkl")):
        with open(join(matrix_dir, f"{genome_name}_kmersMat20kb.pkl"), "rb") as f:
            kmers_mat = pickle.load(f)
    else:
        kmers_mat = count_all_kmers(kmers_occ, chr_bins, bin_size, df_hic, cpu=cpu)

        with open(join(matrix_dir, f"{genome_name}_kmersMat20kb.pkl"), "wb") as f:
            pickle.dump(kmers_mat, f)

    # extract sub matrix & save
    for fil, seq in filaments_dict_seq.items():
        sub_kmers_list = split_sequence(seq, ksize)
        sub_kmers_occ = extract_sub_index(kmers_occ, sub_kmers_list)
        sub_kmers_mat = extract_sub_mat(kmers_mat, kmers_list, sub_kmers_list)
        with open(join(index_dir, f"{fil}_{genome_name}_kmersIndex20kb.pkl"), "wb") as f:
            pickle.dump(sub_kmers_occ, f)
        np.savez_compressed(join(matrix_dir, f"{fil}_{genome_name}_kmersMat20kb.npz"), mat=sub_kmers_mat)


if __name__ == '__main__':
    main(n_threads=14, ksize=8, genome_path="../data/inputs/S288c-Can1.fa",
         hic_path="../data/inputs/sshic/AD403_20kb.tsv",
         filaments_path="../data/inputs/filaments_sequences.json",
         bin_size=20000)
