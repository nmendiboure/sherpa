import re
from os.path import join, dirname, exists
import pandas as pd
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import product
from mpi4py import MPI

import genomatch.classes.genome as gn
import genomatch.common.regex as rg
import genomatch.common.log as log
from genomatch.plot import plot_hic_map

logger = log.logger

EXCLUDE_CHR = ['mitochondrion', '2_micron']
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_CONVOLUTION = 10
DEFAULT_COLOR_SCALE = 'Viridis'

CHR_LENGTHS = {
    1: 230218, 2: 813184, 3: 316620, 4: 1531933, 5: 576874,
    6: 270161, 7: 1090940, 8: 562643, 9: 439888,
    10: 745751, 11: 666816, 12: 1078177, 13: 924431,
    14: 784333, 15: 1091291, 16: 948066
}

CHR_COLORS_HEX = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
    '#bcbd22', '#17becf', '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94'
]

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()


def split_chr_in_bins(bin_size: int) -> list:
    chr_bins = []
    for chr_id, size in CHR_LENGTHS.items():
        nb_bins = size // bin_size + 1
        for bin_ in range(nb_bins):
            chr_bins.append(f"{chr_id}:{bin_*bin_size}")
    return chr_bins


def split_sequence(seq: str, kmer: int) -> list[str]:
    n = len(seq) - kmer + 1
    return [seq[i:i + kmer].lower() for i in range(n)]


def generate_kmers(kmer_size: int, alphabet: str = "acgt") -> list[str]:
    kmers_list = product(alphabet, repeat=kmer_size)
    return [''.join(kmer) for kmer in kmers_list]


def index_kmer(args) -> tuple[str, np.ndarray]:
    # logger.info(f"Indexing kmer {args[0]} -- {args[1]} -- Rank {RANK}")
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

    kmer_occ = np.array(kmer_occ, dtype=np.int32)
    return kmer, kmer_occ


def index_all_kmers(genome: gn.Genome, kmers: list, ksize: int, binning: int) -> dict:
    args = [(ii_k, kmer, ksize, genome, binning) for ii_k, kmer in enumerate(kmers)]
    chunk_size = (len(args) + SIZE - 1) // SIZE  # Determine the chunk size

    # Split the args list into chunks for each process
    chunks = [args[i * chunk_size:(i + 1) * chunk_size] for i in range(SIZE)]
    scattered_args = COMM.scatter(chunks, root=0)

    local_results = [index_kmer(arg) for arg in scattered_args]
    gathered_results = COMM.gather(local_results, root=0)

    if RANK == 0:
        flat_results = [item for sublist in gathered_results for item in sublist]
        kmers_occ = {kmer: occ for kmer, occ in flat_results}
    else:
        kmers_occ = None

    kmers_occ = COMM.bcast(kmers_occ, root=0)
    return kmers_occ

def kmer_bin_count(args) -> tuple[str, np.ndarray]:
    chr_bins, kmer, kmer_occ, binning = args
    nb_bins = len(chr_bins)
    counts = np.zeros(nb_bins, dtype=np.int32)
    for ii_c, cb in enumerate(chr_bins):
        chr_id, bin_start = cb.split(":")
        chr_id = int(chr_id)
        bin_start = int(bin_start)
        count = np.sum((kmer_occ[:, 0] == chr_id) & (kmer_occ[:, 3] == bin_start))
        counts[ii_c] = count
    return kmer, counts


def count_all_kmers(kmers_occ: dict, chr_bins: list, binning: int) -> np.ndarray:
    args = [(chr_bins, kmer, kmer_occ, binning) for kmer, kmer_occ in kmers_occ.items()]
    chunk_size = (len(args) + SIZE - 1) // SIZE  # Determine the chunk size

    # Split the args list into chunks for each process
    chunks = [args[i * chunk_size:(i + 1) * chunk_size] for i in range(SIZE)]
    scattered_args = COMM.scatter(chunks, root=0)

    local_results = [kmer_bin_count(arg) for arg in scattered_args]
    gathered_results = COMM.gather(local_results, root=0)

    if RANK == 0:
        flat_results = [item for sublist in gathered_results for item in sublist]
        kmers_counts = {kmer: counts for kmer, counts in flat_results}
        kmers_counts = dict(sorted(kmers_counts.items(), key=lambda x: x[0].lower()))

        mat = np.array([counts for counts in kmers_counts.values()])
        return mat


def normalize_scn(M: np.ndarray, iterations: int = 50, keep_symmetry: bool = True, round_decimals: int = None):
    # Sequential Component Normalization
    s = np.array(M, np.float64)

    # Normalize the matrix
    if M.shape[0] == M.shape[1]:
        # if the matrix is square
        for _ in range(0, iterations):
            sum_rows = s.sum(axis=1)
            mask_rows = (sum_rows != 0)[:, None] * (sum_rows != 0)[None, :]
            sums_row = sum_rows[:, None] * np.ones(sum_rows.shape)[None, :]
            s[mask_rows] = 1.0 * s[mask_rows] / sums_row[mask_rows]

            sum_cols = s.sum(axis=0)
            mask_cols = (sum_cols != 0)[:, None] * (sum_cols != 0)[None, :]
            sums_col = sum_cols[None, :] * np.ones(sum_cols.shape)[:, None]
            s[mask_cols] = 1.0 * s[mask_cols] / sums_col[mask_cols]

    else:
        # if the matrix is not square
        for _ in range(0, iterations):
            sum_rows = s.sum(axis=1)
            mask_rows = sum_rows != 0
            s[mask_rows] = s[mask_rows] / sum_rows[mask_rows, None]

            sum_cols = s.sum(axis=0)
            mask_cols = sum_cols != 0
            s[:, mask_cols] = s[:, mask_cols] / sum_cols[None, mask_cols]

    if keep_symmetry:
        s = (s + s.T) / 2

    if round_decimals:
        s = np.round(s, round_decimals)

    return s


def convert_sparse_to_dense(sparse_file_path):
    df_sparse = pd.read_csv(sparse_file_path, sep='\t', header=None)
    df_sparse = df_sparse.astype(int)

    row = df_sparse.iloc[1:, 0].astype(int).values
    col = df_sparse.iloc[1:, 1].astype(int).values
    data = df_sparse.iloc[1:, 2].astype(int).values

    N = df_sparse.iloc[0, 0]

    sparse_matrix = sp.coo_matrix((data, (row, col)), shape=(N, N))
    dense_matrix = sparse_matrix.todense()
    numpy_matrix = np.asarray(np.maximum(dense_matrix, dense_matrix.T))

    return numpy_matrix


def plot_heatmap(matrix, log: bool = False):
    mat = np.log1p(matrix) if log else matrix
    vmin, vmax = mat.min(), np.percentile(mat, 99)

    plt.figure(figsize=(8, 6))
    sns.heatmap(mat, cmap='viridis', vmin=vmin, vmax=vmax)
    plt.title("Hi-C Map")
    plt.xlabel("Col")
    plt.ylabel("Row")
    plt.show()


def kmerize(
        genome_path: str,
        ksize: int,
        binning: str,
        sparse_binned_path: str,
        fragments_binned_path: str,
        output_dir: str,
        force: bool = False,
        plot: bool = False
) -> None:

    if RANK == 0:
        logger.info("Kmerization started")
        logger.info(f"Number of processes: {SIZE}")

        # retrieve bin size and suffix information
        bininfo = re.match(r"(\d+)([kmb])", binning)
        binorder = {"k": 1000, "m": 1000000, "b": 1000000000}
        bin_size = int(bininfo.group(1)) * binorder[bininfo.group(2)]

        logger.info(f"Genome path: {genome_path}")
        logger.info(f"Kmer size: {ksize}")
        logger.info(f"Bin size: {bin_size}")

        chr_bins = split_chr_in_bins(bin_size)

        # Making the binning of the sparse matri²
        if not exists(sparse_binned_path):
            logger.error(f"Hi-C binned matrix not found at {sparse_binned_path}")
            logger.error("Please use hicstuff to create the matrix before kmerization")
            logger.error("Use command as follow :"
                         "hicstuff rebin <sparse_path> <binned_sparse_prefix> -b <binning> -f <frag_path> -c <info_contigs>")
            return
        else:
            logger.info(f"Hi-C matrix path: {sparse_binned_path}")


        hic_mat = convert_sparse_to_dense(sparse_binned_path)
        logger.info(f"Successfully converted sparse matrix to dense matrix of shape {hic_mat.shape}")

        if EXCLUDE_CHR:
            logger.info(f"Excluding chromosomes: {EXCLUDE_CHR}")
            # remove the excluded chromosomes
            df_frags = pd.read_csv(fragments_binned_path, sep='\t', header=0)
            indices_to_remove = df_frags.loc[df_frags["chrom"].isin(EXCLUDE_CHR)].index.values

            if len(indices_to_remove) > 0:
                # Create a mask for rows/columns to keep
                mask = ~np.isin(np.arange(hic_mat.shape[0]), indices_to_remove)

                # Apply the mask to rows and columns
                hic_mat = hic_mat[mask, :][:, mask]


        normed_hic_mat = normalize_scn(hic_mat, keep_symmetry=True, round_decimals=8)
        if plot:
            logger.info("Plotting Hi-C map")
            plot_hic_map(
                hic_mat,
                bins=chr_bins,
                log_scale=True,
                title="Hi-C Map",
                outdir=dirname(sparse_binned_path)
            )

        # Total number of kmers = 4^ksize
        # Example : 4^8 = 65536 possible sequences
        kmers_list = generate_kmers(ksize, "acgt")
        # kmers_list = kmers_list[:4000]

        logger.info(f"Number of kmers: {4} ** {ksize} = {len(kmers_list)}")

        # Import genome fasta
        genome_name = genome_path.split("/")[-1].split(".")[0]
        genome = gn.Genome(name=genome_name, binsize=bin_size)
        genome.read_fasta(genome_path)

        # kmerus path
        kmerus_path = join(output_dir, f"{genome_name}_kmerus_{binning}.npz")

        if exists(kmerus_path) and not force:
            logger.info(f"Kmerus already exists at {kmerus_path}, use --force / -F to overwrite")
            return

        broadcast_data = (genome, chr_bins, output_dir, genome_name, bin_size,
                          binning, kmers_list, hic_mat, normed_hic_mat, kmerus_path)
    else:
        broadcast_data = None

    (genome, chr_bins, output_dir, genome_name, bin_size, binning,
     kmers_list, hic_mat, normed_hic_mat, kmerus_path) = COMM.bcast(broadcast_data, root=0)

    kmers_index = index_all_kmers(genome, kmers_list, ksize, bin_size)
    kmers_mat = count_all_kmers(kmers_index, chr_bins, bin_size)

    # exportation
    if RANK == 0:
        normed_kmers_mat = normalize_scn(kmers_mat, keep_symmetry=False, round_decimals=8)

        logger.info(f"Exporting kmerus at {kmerus_path}")
        logger.info(f"Kmerus will contains : \n"
                    f"{len(kmers_index)} kmers.npy matrix with positions ; \n"
                    f"matrix.npy matrix with kmers frequency per bin of shape {kmers_mat.shape} ; \n"
                    f"Hi-C normalized matrix of shape {normed_hic_mat.shape}; \n")

        np.savez_compressed(kmerus_path, **kmers_index, matrix=normed_kmers_mat, hic=normed_hic_mat)
        logger.info("Kmerization finished")


if __name__ == '__main__':
    binned_sparse_mat_path = "/home/nicolas/Documents/data/genomatch/inputs/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_20kb.mat.tsv"
    frag_path = "/home/nicolas/Documents/data/genomatch/inputs/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_20kb.frags.tsv"
    genome_path = "/home/nicolas/Documents/data/genomatch/inputs/S288c-Can1.fa"

    binning = '20kb'
    kmerize(
        genome_path=genome_path,
        ksize=8,
        binning=binning,
        sparse_binned_path=binned_sparse_mat_path,
        fragments_binned_path=frag_path,
        output_dir="/home/nicolas/Documents/data/genomatch/inputs/",
        force=True,
        plot=True
    )

