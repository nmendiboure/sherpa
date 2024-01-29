import os
from os.path import join, dirname, exists
import pickle
import json
import numpy as np
import pandas as pd
from itertools import product
from multiprocessing import Pool
from classes.genome import Genome
from utils.regex import find_kmers_index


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
    data_dir = join(dirname(dirname(cwd)), "data")
    inputs_dir = join(data_dir, "inputs")
    index_dir = join(inputs_dir, "index")
    matrix_dir = join(inputs_dir, "matrix")
    sshic_dir = join(inputs_dir, "sshic")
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
    if exists(join(index_dir, "kmersIndex20kb.pkl")):
        with open(join(index_dir, "kmersIndex20kb.pkl"), "rb") as f:
            kmers_occ = pickle.load(f)
    else:
        kmers_occ = index_all_kmers(genome, kmers_list, ksize, bin_size, cpu=cpu)

    # binned kmers matrix
    if exists(join(matrix_dir, "kmersMat20kb.pkl")):
        with open(join(matrix_dir, "kmersMat20kb.pkl"), "rb") as f:
            kmers_mat = pickle.load(f)
    else:
        kmers_mat = count_all_kmers(kmers_occ, chr_bins, bin_size, df_hic, cpu=cpu)

    # extract sub matrix & save
    for name, seq in filaments_dict_seq.items():
        sub_kmers_list = split_sequence(seq, ksize)
        sub_kmers_occ = extract_sub_index(kmers_occ, sub_kmers_list)
        sub_kmers_mat = extract_sub_mat(kmers_mat, kmers_list, sub_kmers_list)
        with open(join(index_dir, f"{name}_kmersIndex20kb.pkl"), "wb") as f:
            pickle.dump(sub_kmers_occ, f)
        np.savez_compressed(join(matrix_dir, f"{name}_kmersMat20kb.npz"), mat=sub_kmers_mat)

    with open(join(index_dir, "kmersIndex20kb.pkl"), "wb") as f:
        pickle.dump(kmers_occ, f)

    with open(join(matrix_dir, "kmersMat20kb.pkl"), "wb") as f:
        pickle.dump(kmers_mat, f)


if __name__ == '__main__':
    main(n_threads=14, ksize=8, genome_path="../../data/inputs/S288c.fa",
         hic_path="../../data/inputs/sshic/AD403_20kb.tsv",
         filaments_path="../../data/inputs/filaments_sequences.json",
         bin_size=20000)
