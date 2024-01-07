import os
from os.path import join, dirname, exists
import pickle
import copy
import numpy as np
import pandas as pd
from itertools import product
from multiprocessing import Pool, cpu_count
from classes.genome import Genome
from utils.regex import find_kmers_index
from utils.tools import detect_delimiter

from sshic_manager import format_contacts

# TODO : rewrite everything

def split_chr_in_bins(bin_size: int, chr_sizes: dict) -> list:
    """
    Split chromosome sizes into bins of a specified size.

    Parameters
    ----------
    bin_size : int
        The size of each bin.
    chr_sizes : dict
        A dictionary containing chromosome sizes.

    Returns
    -------
    list
        A list of bin names in the format "chr{chr_id}_{start}_{end}".
    """

    chr_bins = []
    for chr_id, size in chr_sizes.items():
        nb_bins = size // bin_size + 1
        for bin_ in range(nb_bins):
            chr_bins.append(f"chr{chr_id}_{bin_*bin_size}_{(bin_ + 1) * bin_size}")
    return chr_bins


def split_sequence(seq: str, kmer: int):
    """
    Split a DNA sequence into overlapping k-mers.

    Parameters
    ----------
    seq : str
        The input DNA sequence.
    kmer : int
        The size of the k-mers.

    Returns
    -------
    list
        A list of k-mers extracted from the sequence.
    """

    n = len(seq) - kmer + 1
    return [seq[i:i + kmer] for i in range(n)]


def generate_kmers(kmer_size: int, alphabet: str = "acgt"):
    """
    Generate all possible k-mers of a given size.

    Parameters
    ----------
    kmer_size : int
        The size of the k-mers to be generated.
    alphabet : str
        The alphabet to be used when generating the k-mers.

    Returns
    -------
    list
        A list of all possible k-mers of the given size.
    """
    kmers_list = product(alphabet, repeat=kmer_size)
    return [''.join(kmer) for kmer in kmers_list]


def process_kmer(args):
    """
    Process k-mer occurrences in a genome sequence.

    Parameters
    ----------
    args : tuple
        A tuple containing (ii_k, kmer, genome) where:
        - ii_k : int
            The index of the k-mer.
        - kmer : str
            The k-mer sequence to process.
        - genome : Genome
            An instance of the Genome class containing chromosome sequences.

    Returns
    -------
    tuple
        A tuple containing (kmer, kmer_occurrences) where:
        - kmer : str
            The processed k-mer sequence.
        - kmer_occurrences : numpy.ndarray
            An array containing occurrences of the k-mer in the genome.
    """

    ii_k, kmer, genome = args
    print(f"kmer #{ii_k} : {kmer}")

    genome_count = 0
    for chr_name, chr_sequence in genome.chr_sequences.items():
        watson_positions = find_kmers_index(chr_sequence[0], kmer)
        crick_positions = find_kmers_index(chr_sequence[1], kmer)
        genome_count += len(watson_positions) + len(crick_positions)

    counter = 0
    kmer_occurrences = np.zeros((genome_count, 3), dtype=np.int32)
    for chr_name, chr_sequence in genome.chr_sequences.items():
        chr_id = int(chr_name[3:])
        watson_positions = find_kmers_index(chr_sequence[0], kmer)
        crick_positions = find_kmers_index(chr_sequence[1], kmer)
        for w_pos in watson_positions:
            kmer_occurrences[counter] = [chr_id, 1, w_pos]
            counter += 1
        for c_pos in crick_positions:
            w_pos = len(chr_sequence[0]) - c_pos
            kmer_occurrences[counter] = [chr_id, -1, w_pos]
            counter += 1

    return kmer, kmer_occurrences


def process_binning(args):
    """
    Perform binning of k-mer occurrences.

    Parameters
    ----------
    args : tuple
        A tuple containing (ii_kmer, kmer, rad51_kmers_index, chr_bins, bin_) where:
        - ii_kmer: int
            The index of the k-mer.
        - kmer: str
            The k-mer sequence to process.
        - rad51_kmers_index: dict
            A dictionary containing k-mer occurrences.
        - chr_bins: list
            A list of chromosome bins.
        - bin_: int
            The bin size for binning k-mer occurrences.

    Returns
    -------
    tuple
        A tuple containing (ii_kmer, kmer, bins_counts, kmer_bins_pos) where:
        - ii_kmer: int
            The index of the k-mer.
        - kmer: str
            The processed k-mer sequence.
        - bins_counts: numpy.ndarray
            An array containing counts of the k-mer occurrences in chromosome bins.
        - kmer_bins_pos: numpy.ndarray
            An array containing positions of the k-mer occurrences in chromosome bins.
    """
    ii_kmer, kmer, kmers_index, chr_bins, b = args
    # print(f"kmer #{ii_kmer} : {kmer}")
    kmer_mat = kmers_index[kmer]
    kmer_mat_binned = np.concatenate((kmer_mat, np.zeros((kmer_mat.shape[0], 1), dtype=np.int32)), axis=1)
    kmer_mat_binned[:, 3] = kmer_mat_binned[:, 2] // b * b

    bins_counts = np.zeros(len(chr_bins), dtype=np.int32)
    for ii_bin, bin_name in enumerate(chr_bins):
        current_chr = int(bin_name.split('_')[0][3:])
        current_bin = int(bin_name.split('_')[1])
        current_bin_count = np.sum((kmer_mat_binned[:, 0] == current_chr) & (kmer_mat_binned[:, 3] == current_bin))
        bins_counts[ii_bin] = current_bin_count
    return ii_kmer, kmer, bins_counts, kmer_mat_binned


def compute_full_kmers_index(gnm_path: str, k: int, cpu: int, index_dir: str, output_name: str):
    print(f"Creating kmer index table: {output_name} \n")
    print(f"{4 ** k} kmers \n")

    if not exists(index_dir):
        os.makedirs(index_dir)

    gnm_name = gnm_path.split('/')[-1].split('.')[0]
    genome = Genome(gnm_name)
    genome.read_file(gnm_path)

    full_kmers_list = generate_kmers(k)
    cpu = min(cpu, cpu_count())
    with Pool(cpu) as p:
        results = p.map(process_kmer, [(ii_kmer, kmer, genome) for ii_kmer, kmer in enumerate(full_kmers_list)])

    full_kmers_index = {kmer: kmer_occ for kmer, kmer_occ in results}
    full_kmers_index_sorted = dict(sorted(full_kmers_index.items(), key=lambda x: x[0].lower()))
    with open(join(index_dir, f"{output_name}"), "wb") as pickle_file:
        pickle.dump(full_kmers_index_sorted, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)


def compute_full_kmers_binning(
        chr_sizes: dict,
        index_dir: str,
        matrix_dir: str,
        full_kmers_name: str,
        b: int,
        cpu: int
):

    print(f"Creating full kmer binning matrix: {full_kmers_name} \n")
    print(f"Bin size: {b} \n")

    if not exists(matrix_dir):
        os.makedirs(matrix_dir)

    chr_bins_list = list(split_chr_in_bins(b, chr_sizes))
    cpu = min(cpu, cpu_count())

    binned_file_prefix = full_kmers_name.split('.')[0]
    with open(join(index_dir, full_kmers_name), 'rb') as pickle_file:
        kmers_index = pickle.load(pickle_file)

    kmers_list = list(kmers_index.keys())

    kmers_binned_index = copy.deepcopy(kmers_index)
    kmers_binned_mat = np.zeros((len(kmers_list), len(chr_bins_list)), dtype=np.int32)
    
    with (Pool(cpu) as p):
        results = p.map(process_binning, [(ii_kmer, kmer, kmers_index, chr_bins_list, b)
                                          for ii_kmer, kmer in enumerate(kmers_list)])
    
    for ii_kmer, kmer, bin_counts, kmer_mat_pos in results:
        kmers_binned_mat[ii_kmer] = bin_counts
        kmers_binned_index[kmer] = kmer_mat_pos

    np.savez_compressed(
        join(matrix_dir, f"{binned_file_prefix}_{b//1000}kb.npz"),
        matrix=kmers_binned_mat,
        sequences=np.array(kmers_list, dtype='<U8'),
        bins=np.array(chr_bins_list, dtype='<U22')
    )

    with open(join(index_dir, f"{binned_file_prefix}_{b//1000}kb.pkl"), "wb") as pickle_file:
        pickle.dump(kmers_binned_index, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)


def compute_sub_kmers(f: str, seq: str, kmers_index_path: str, kmers_mat_path: str):
    index_dir = dirname(kmers_index_path)
    matrix_dir = dirname(kmers_mat_path)
    filament_index_dir = join(index_dir, f)
    filament_matrix_dir = join(matrix_dir, f)
    if not exists(filament_index_dir):
        os.makedirs(filament_index_dir)
    if not exists(filament_matrix_dir):
        os.makedirs(filament_matrix_dir)

    gnm_name = kmers_index_path.split('/')[-1].split('_')[0]
    k = int(kmers_index_path.split('/')[-1].split('_')[1].split('.')[0][1:])
    bin_suffix = kmers_mat_path.split('/')[-1].split('_')[2].split('.')[0]
    seq = seq.lower()
    with open(kmers_index_path, 'rb') as pickle_file:
        kmers_index = pickle.load(pickle_file)
    kmers_npz = np.load(kmers_mat_path)
    kmers_list = kmers_npz["sequences"]
    kmers_matrix = kmers_npz["matrix"]
    kmers_bins = kmers_npz["bins"]

    sub_kmers_list = split_sequence(seq, k)
    sub_kmers_index = {k: kmers_index[k] for k in sub_kmers_list}
    sub_kmers_matrix = kmers_matrix[[np.where(kmers_list == kmer)[0][0] for kmer in sub_kmers_list], :]

    np.savez_compressed(
        join(filament_matrix_dir, f"{f}_{gnm_name}_k{k}_{bin_suffix}.npz"),
        matrix=sub_kmers_matrix,
        sequences=np.array(sub_kmers_list, dtype='<U8'),
        bins=kmers_bins
    )

    with open(join(filament_index_dir, f"{f}_{gnm_name}_k{k}_{bin_suffix}.pkl"), "wb") as pickle_file:
        pickle.dump(sub_kmers_index, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)


def create_probability_matrix(
        bins_size: int,
        kmers_mat_path: str,
        sshic_path: str
):
    kmers_mat_name = kmers_mat_path.split('/')[-1]
    filament_name = kmers_mat_name.split('_')[0]
    gnm_name = kmers_mat_name.split('_')[1]
    k_size = int(kmers_mat_name.split('_')[2].split('.')[0][1:])

    matrix_dir = dirname(kmers_mat_path)

    kmers_npz = np.load(kmers_mat_path)
    kmers_list = kmers_npz["sequences"]
    kmers_matrix = kmers_npz["matrix"]
    kmers_bins = kmers_npz["bins"]

    df_sshic = pd.read_csv(sshic_path, sep=detect_delimiter(sshic_path))
    sshic_freq_mat = df_sshic["frequencies"].to_numpy()
    weight_mat = kmers_matrix * sshic_freq_mat
    weight_mat_norm = weight_mat / weight_mat.sum()

    cum_weight_mat = np.cumsum(weight_mat_norm, axis=1)
    outputs_prefix = f"{filament_name}_{gnm_name}_k{k_size}_{bins_size//1000}kb"
    np.savez_compressed(
        join(matrix_dir, f"{outputs_prefix}_weights.npz"),
        matrix=weight_mat_norm,
        sequences=kmers_list,
        bins=kmers_bins
    )

    np.savez_compressed(
        join(matrix_dir, f"{outputs_prefix}_cum_weights.npz"),
        matrix=cum_weight_mat,
        sequences=kmers_list,
        bins=kmers_bins
    )


def main(
        genome_name: str,
        working_dir: str,
        kmer_size: int,
        bins_list: list,
        sequences_name: str,
        sshic_samples: list,
        sshic_refined_name: str,
        probes_to_keep: list,
        cpu: int
):

    chr_lengths_dict = {
        1: 230218, 2: 813184, 3: 316620, 4: 1531933, 5: 576874, 6: 270161, 7: 1090940, 8: 562643,
        9: 439888, 10: 745751, 11: 666816, 12: 1078177, 13: 924431, 14: 784333, 15: 1091291, 16: 948066
    }

    cpu = min(cpu, cpu_count())
    data_folder = join(dirname(dirname(working_dir)), "data")
    inputs_folder = join(data_folder, "inputs")
    index_folder = join(inputs_folder, "index")
    matrix_folder = join(inputs_folder, "matrix")
    sshic_folder = join(inputs_folder, "sshic")

    genome_path = join(inputs_folder, f"{genome_name}.fa")
    sequences_path = join(inputs_folder, sequences_name)
    df_seq: pd.DataFrame = pd.read_csv(sequences_path, sep="\t")
    dict_seq = df_seq.set_index("name")["sequence"].to_dict()

    full_kmers_index_name = f"{genome_name}_k{kmer_size}.pkl"
    full_kmers_index_path = join(index_folder, full_kmers_index_name)
    if not exists(full_kmers_index_path):
        compute_full_kmers_index(
            gnm_path=genome_path,
            k=kmer_size,
            cpu=cpu,
            index_dir=index_folder,
            output_name=full_kmers_index_name
        )

    for bn in bins_list:
        if not exists(join(sshic_folder, sshic_refined_name)):
            format_contacts(
                inputs_dir=sshic_folder,
                samples=sshic_samples,
                bins_size=bn,
                probes_to_keep=probes_to_keep,
                excluded_chromosomes=["2_micron", "chr_artificial", "mitochondrion"],
                output_name=f"{sshic_refined_name}_{bn//1000}kb.tsv"
            )

        if not exists(join(matrix_folder, f"{genome_name}_k{kmer_size}_{bn//1000}kb.npz")):
            compute_full_kmers_binning(
                chr_sizes=chr_lengths_dict,
                index_dir=index_folder,
                matrix_dir=matrix_folder,
                full_kmers_name=full_kmers_index_name,
                b=bn,
                cpu=cpu
            )

    for filament, sequence in dict_seq.items():
        for bn in bins_list:
            full_kmers_prefix = f"{genome_name}_k{kmer_size}_{bn//1000}kb"
            sub_kmers_prefix = f"{filament}_{genome_name}_k{kmer_size}_{bn//1000}kb"
            if not exists(join(matrix_folder, filament, f"{sub_kmers_prefix}.npz")):
                compute_sub_kmers(
                    f=filament,
                    seq=sequence,
                    kmers_index_path=join(index_folder, f"{full_kmers_prefix}.pkl"),
                    kmers_mat_path=join(matrix_folder, f"{full_kmers_prefix}.npz")
                )

            if not exists(join(matrix_folder, filament, f"{sub_kmers_prefix}_cum_weights.npz")):
                create_probability_matrix(
                    bins_size=bn,
                    kmers_mat_path=join(matrix_folder, filament, f"{sub_kmers_prefix}.npz"),
                    sshic_path=join(sshic_folder, f"{sshic_refined_name}_{bn//1000}kb.tsv")
                )


if __name__ == '__main__':

    main(
        genome_name="S288c",
        working_dir=os.getcwd(),
        kmer_size=8,
        cpu=16,
        bins_list=[20000],
        sequences_name="Rad51-filaments.tsv",
        sshic_samples=["AD403_frequencies.tsv"],
        sshic_refined_name="AD403_refined",
        probes_to_keep=['18605', '18611', '18614', '18589'],
    )

    testMat = np.load("../../data/inputs/matrix/S288c_k8_20kb.npz")
    Mat = testMat["matrix"]
    hic = pd.read_csv("../../data/inputs/sshic/AD403_refined_20kb.tsv", sep="\t")["frequencies"].to_numpy()
    Mat2 = Mat * hic
    Mat2_norm = Mat2 / Mat2.sum()
    cumMat = np.cumsum(Mat2_norm, axis=1)

    pass


