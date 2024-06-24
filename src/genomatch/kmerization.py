import os
from os.path import join, dirname, exists
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from itertools import product

from mpi4py import MPI

import genomatch.classes.genome as gn
import genomatch.common.utils as ut
import genomatch.common.regex as rg
import genomatch.common.log as log

logger = log.logger

#   Set as None to avoid SettingWithCopyWarning
pd.options.mode.chained_assignment = None

CHR_LENGTHS = {
    1: 230218, 2: 813184, 3: 316620, 4: 1531933, 5: 576874,
    6: 270161, 7: 1090940, 8: 562643, 9: 439888,
    10: 745751, 11: 666816, 12: 1078177, 13: 924431,
    14: 784333, 15: 1091291, 16: 948066
}

DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_CONVOLUTION = 10
DEFAULT_COLOR_SCALE = 'Viridis'


CHR_COLORS_HEX = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
    '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94'
]

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI"]


def build_bins_from_genome(bin_size: int):

    chr_sizes = {
        "chr1": 230218, "chr2": 813184, "chr3": 316620, "chr4": 1531933, "chr5": 576874, "chr6": 270161,
        "chr7": 1090940, "chr8": 562643, "chr9": 439888, "chr10": 745751, "chr11": 666816, "chr12": 1078177,
        "chr13": 924431, "chr14": 784333, "chr15": 1091291, "chr16": 948066, "2_micron": 6318,
        "mitochondrion": 85779, "chr_artificial": 7828
    }

    chr_list: list[str] = []
    chr_bins: list[int] = []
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
    df_binned_contacts = ut.sort_by_chr(df_binned_contacts, 'chr_bins')
    df_binned_contacts = pd.merge(df_binned_template, df_binned_contacts,  on=['chr', 'chr_bins'], how='left')
    df_binned_contacts.drop(columns=["start", "end", "sizes"], inplace=True)
    df_binned_contacts.fillna(0, inplace=True)
    return df_binned_contacts


def display_sshic_contacts(df: pd.DataFrame, plot_path: str):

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
        x_colors.append(CHR_COLORS_HEX[chr_num % len(CHR_COLORS_HEX)])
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
            tickfont=dict(size=14)
        ),
        xaxis2=dict(
            tickmode="array",
            tickvals=chr_ticks_pos,
            ticktext=chr_ticks,
            tickfont=dict(size=14)
        ),
        yaxis2=dict(
            showticklabels=False,
        ),
        xaxis_showgrid=False,
        yaxis_showgrid=False,
        barmode='stack',
        hovermode='x',
        width=DEFAULT_WIDTH,
        height=DEFAULT_HEIGHT,
        plot_bgcolor='rgb(255,255,255)'
    )

    fig.write_image(plot_path)


def sshic_format(
        input_path: str,
        bins_size: int,
        probes_to_keep: list[str] = None,
        excluded_chromosomes: list[str] = None
) -> pd.DataFrame:

    if not exists(input_path):
        raise FileNotFoundError(f"Input file {input_path} not found.")

    df_unbinned: pd.DataFrame = pd.read_csv(input_path, sep=ut.detect_delimiter(input_path))
    df_unbinned: pd.DataFrame = df_unbinned[["chr", "start", "sizes"] + probes_to_keep]
    df_binned: pd.DataFrame = rebin_contacts(df_unbinned, bin_size=bins_size)

    df_binned = df_binned.groupby(by=["chr", "chr_bins", "genome_bins"], as_index=False).mean(numeric_only=True)
    df_binned = ut.sort_by_chr(df_binned, 'chr_bins')
    df_binned = df_binned[~df_binned["chr"].isin(excluded_chromosomes)]

    df_freq = df_binned[["chr", "genome_bins", "chr_bins"]]
    df_freq.rename(columns={'chr_bins': 'start_bins'}, inplace=True)
    df_freq['end_bins'] = df_freq['start_bins'] + bins_size
    df_freq[['start_bins', 'end_bins']] = df_freq[['start_bins', 'end_bins']].astype('int32')
    df_freq['frequencies'] = df_binned[probes_to_keep].sum(axis=1, numeric_only=True)

    bin_suffix = str(bins_size // 1000) + "kb"

    plot_path: str = input_path.replace(".tsv", f"_sshic_profile_{bin_suffix}_distribution.png")
    display_sshic_contacts(df=df_freq, plot_path=plot_path)

    return df_freq


def split_chr_in_bins(bin_size: int) -> list:
    chr_bins = []
    for chr_id, size in CHR_LENGTHS.items():
        nb_bins = size // bin_size + 1
        for bin_ in range(nb_bins):
            chr_bins.append(f"chr{chr_id}_{bin_*bin_size}_{(bin_ + 1) * bin_size}")
    return chr_bins


def split_sequence(seq: str, kmer: int) -> list[str]:
    n = len(seq) - kmer + 1
    return [seq[i:i + kmer].lower() for i in range(n)]


def generate_kmers(kmer_size: int, alphabet: str = "acgt") -> list[str]:
    kmers_list = product(alphabet, repeat=kmer_size)
    return [''.join(kmer) for kmer in kmers_list]


def index_kmer(args) -> tuple[str, np.ndarray]:
    ii_k, kmer, ksize, genome, binning = args
    genome_count = 0
    kmer_occ = []
    for chr_id, chr_sequence in genome.chr_sequences.items():
        watson_positions = rg.find_kmers_index(chr_sequence[1], kmer)
        crick_positions = rg.find_kmers_index(chr_sequence[-1], kmer)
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


def index_all_kmers(genome: gn.Genome, kmers: list, ksize: int, binning: int) -> dict:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    args = [(ii_k, kmer, ksize, genome, binning) for ii_k, kmer in enumerate(kmers)]
    chunk_size = (len(args) + size - 1) // size  # Determine the chunk size

    # Split the args list into chunks for each process
    chunks = [args[i * chunk_size:(i + 1) * chunk_size] for i in range(size)]
    scattered_args = comm.scatter(chunks, root=0)

    local_results = [index_kmer(arg) for arg in scattered_args]
    gathered_results = comm.gather(local_results, root=0)

    if rank == 0:
        flat_results = [item for sublist in gathered_results for item in sublist]
        kmers_occ = {kmer: occ for kmer, occ in flat_results}
    else:
        kmers_occ = None

    kmers_occ = comm.bcast(kmers_occ, root=0)
    return kmers_occ


def kmer_bin_count(args) -> tuple[str, np.ndarray]:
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


def count_all_kmers(kmers_occ: dict, chr_bins: list, binning: int, hic: pd.DataFrame) -> np.ndarray:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    args = [(chr_bins, kmer, kmer_occ, binning) for kmer, kmer_occ in kmers_occ.items()]
    chunk_size = (len(args) + size - 1) // size  # Determine the chunk size

    # Split the args list into chunks for each process
    chunks = [args[i * chunk_size:(i + 1) * chunk_size] for i in range(size)]
    scattered_args = comm.scatter(chunks, root=0)

    local_results = [kmer_bin_count(arg) for arg in scattered_args]
    gathered_results = comm.gather(local_results, root=0)

    if rank == 0:
        flat_results = [item for sublist in gathered_results for item in sublist]
        kmers_counts = {kmer: counts for kmer, counts in flat_results}
        kmers_counts = dict(sorted(kmers_counts.items(), key=lambda x: x[0].lower()))

        mat = np.array([counts for counts in kmers_counts.values()])
        hic_mat = hic["frequencies"].to_numpy()
        mat2 = mat * hic_mat
        mat3 = mat2 / np.sum(mat2)
        res_mat = np.cumsum(mat3, axis=1)
        return res_mat


def extract_sub_index(kmers_occ: dict[str, np.array], sub_kmers_list: list[str]) -> dict:
    sub_kmers_index = {}
    for kmer in sub_kmers_list:
        if kmer in kmers_occ:
            sub_kmers_index[kmer] = kmers_occ[kmer]
    return sub_kmers_index


def extract_sub_mat(mat: np.ndarray, kmers_list: list[str], sub_kmers_list: list[str]) -> np.ndarray:
    sub_mat = np.zeros((len(sub_kmers_list), mat.shape[1]), dtype=np.float64)
    for i, kmer in enumerate(sub_kmers_list):
        if kmer in kmers_list:
            sub_mat[i] = mat[kmers_list.index(kmer)]
    return sub_mat


def kmerize(
        genome_path: str,
        sshic_path: str,
        probes: list[str],
        ksize: int,
        bin_size: int,
        output_dir: str = None,
        force: bool = False
) -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        logger.info("Kmerization started")
        logger.info(f"Number of processes: {size}")

    kmers_list = generate_kmers(ksize, "acgt")

    if rank == 0:
        logger.info(f"Number of kmers: {4 ** ksize} = {len(kmers_list)}")

        # Imports and paths
        genome_name = genome_path.split("/")[-1].split(".")[0]
        genome = gn.Genome(genome_name)
        genome.read_fasta(genome_path)
        bin_suffix = str(bin_size // 1000) + "kb"

        if not output_dir:
            output_dir = join(dirname(genome_path))

        os.makedirs(output_dir, exist_ok=True)

        df_sshic = sshic_format(
            input_path=sshic_path,
            bins_size=bin_size,
            probes_to_keep=probes,
            excluded_chromosomes=["chr_artificial", "2_micron", "mitochondrion"]
        )
        logger.info(f"ss-HiC contacts formatted for kmerization at {bin_suffix}")

        chr_bins = split_chr_in_bins(bin_size)
        logger.info(f"Number of bins: {len(chr_bins)}")

        # Broadcast the necessary data to all processes
        broadcast_data = (genome, df_sshic, chr_bins, output_dir, genome_name, bin_suffix)
    else:
        broadcast_data = None

    genome, df_sshic, chr_bins, output_dir, genome_name, bin_suffix = comm.bcast(broadcast_data, root=0)
    kmerus_full_path = join(output_dir, f"{genome_name}_kmerus_{bin_suffix}.pkl")

    if rank == 0:
        if not exists(kmerus_full_path) or (exists(kmerus_full_path) and force):
            need_index = True
        else:
            logger.info(f"Full kmerus already exists at {kmerus_full_path}, use --force / -F to overwrite")
            need_index = False
    else:
        need_index = None

    need_index = comm.bcast(need_index, root=0)

    if need_index:
        kmers_index_full = index_all_kmers(genome, kmers_list, ksize, bin_size)
        kmers_mat_full = count_all_kmers(kmers_index_full, chr_bins, bin_size, df_sshic)
        kmerus_full = (kmers_index_full, kmers_mat_full)

        if rank == 0:
            with open(kmerus_full_path, "wb") as f:
                pickle.dump(kmerus_full, f)
            logger.info(f"Full kmerus saved at {kmerus_full_path}")

    if rank == 0:
        logger.info("Kmerization finished")
