import os
from os.path import join, dirname, exists
import pickle
import copy
import numpy as np
import pandas as pd
from itertools import product
from multiprocessing import Pool, cpu_count
from classes.genome import Genome
from sshic_manager import merge_contacts
from utils.regex import find_kmers_index
from utils.tools import detect_delimiter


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
        - ii_kmer : int
            The index of the k-mer.
        - kmer : str
            The k-mer sequence to process.
        - rad51_kmers_index : dict
            A dictionary containing k-mer occurrences.
        - chr_bins : list
            A list of chromosome bins.
        - bin_ : int
            The bin size for binning k-mer occurrences.

    Returns
    -------
    tuple
        A tuple containing (ii_kmer, kmer, bins_counts, kmer_bins_pos) where:
        - ii_kmer : int
            The index of the k-mer.
        - kmer : str
            The processed k-mer sequence.
        - bins_counts : numpy.ndarray
            An array containing counts of the k-mer occurrences in chromosome bins.
        - kmer_bins_pos : numpy.ndarray
            An array containing positions of the k-mer occurrences in chromosome bins.
    """

    ii_kmer, kmer, sub_kmers_index, chr_bins, b = args
    kmer_mat = sub_kmers_index[kmer]
    kmer_bins_pos = np.concatenate((kmer_mat, np.zeros((kmer_mat.shape[0], 1), dtype=np.int32)), axis=1)
    kmer_bins_pos[:, 3] = kmer_bins_pos[:, 2] // b * b

    bins_counts = np.zeros(len(chr_bins), dtype=np.int32)
    for ii_bin, bin_name in enumerate(chr_bins):
        current_chr = int(bin_name.split('_')[0][3:])
        current_bin = int(bin_name.split('_')[1])
        current_bin_count = np.sum((kmer_bins_pos[:, 0] == current_chr) & (kmer_bins_pos[:, 3] == current_bin))
        bins_counts[ii_bin] = current_bin_count
    return ii_kmer, kmer, bins_counts, kmer_bins_pos


def compute_full_kmers_index(genome_path: str, k: int, cpu: int, index_dir: str, output_name: str):
    print(f"Creating kmer index table: {output_name} \n")
    print(f"{4 ** k} kmers \n")

    if not exists(index_dir):
        os.makedirs(index_dir)

    genome_name = genome_path.split('/')[-1].split('.')[0]
    genome = Genome(genome_name)
    genome.read_file(genome_path)

    full_kmers_list = generate_kmers(k)
    cpu = min(cpu, cpu_count())
    with Pool(cpu) as p:
        results = p.map(process_kmer, [(ii_kmer, kmer, genome) for ii_kmer, kmer in enumerate(full_kmers_list)])

    full_kmers_index = {kmer: kmer_occ for kmer, kmer_occ in results}
    full_kmers_index_sorted = dict(sorted(full_kmers_index.items(), key=lambda x: x[0].lower()))
    with open(join(index_dir, f"{output_name}"), "wb") as pickle_file:
        pickle.dump(full_kmers_index_sorted, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)


def compute_sub_kmers_index(f: str, seq: str, full_kmers_path: str):
    index_dir = dirname(full_kmers_path)
    filament_index_dir = join(index_dir, f)
    if not exists(filament_index_dir):
        os.makedirs(filament_index_dir)

    with open(join(index_dir, full_kmers_index_path), 'rb') as pickle_file:
        full_kmers_index = pickle.load(pickle_file)

    full_kmers_name = full_kmers_index_path.split('/')[-1]
    gnm = full_kmers_name.split('_')[0]
    k = int(full_kmers_name.split('_')[1].split('.')[0][1:])
    seq = seq.lower()
    sub_kmers_list = split_sequence(seq, k)
    sub_kmers_index = {k: full_kmers_index[k] for k in sub_kmers_list}
    pickle_name = join(filament_index_dir, f"{f}_{gnm}_k{k}.pkl")
    with open(pickle_name, "wb") as pickle_file:
        pickle.dump(sub_kmers_index, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)


def compute_sub_kmer_binning(
        chr_sizes: dict,
        index_dir: str,
        matrix_dir: str,
        sub_kmers_name: str,
        b: int,
        cpu: int
):

    if not exists(matrix_dir):
        os.makedirs(matrix_dir)

    chr_bins_list = list(split_chr_in_bins(b, chr_sizes))
    cpu = min(cpu, cpu_count())

    binned_file_prefix = sub_kmers_name.split('.')[0]
    with open(join(index_dir, sub_kmers_name), 'rb') as pickle_file:
        sub_kmers_index = pickle.load(pickle_file)

    sub_kmers_list = list(sub_kmers_index.keys())

    matrix_path = join(matrix_dir, f"{binned_file_prefix}_{b//1000}kb.npz")
    pickle_path = join(index_dir, f"{binned_file_prefix}_{b//1000}kb.pkl")
    sub_kmers_binned_index = copy.deepcopy(sub_kmers_index)
    sub_kmers_binned_table = np.zeros((len(sub_kmers_list), len(chr_bins_list)), dtype=np.int32)

    with (Pool(cpu) as p):
        results = p.map(process_binning, [(ii_kmer, kmer, sub_kmers_index, chr_bins_list, b)
                                          for ii_kmer, kmer in enumerate(sub_kmers_list)])

    for ii_kmer, kmer, bin_counts, kmer_mat_pos in results:
        sub_kmers_binned_table[ii_kmer] = bin_counts
        sub_kmers_binned_index[kmer] = kmer_mat_pos

    np.savez_compressed(
        matrix_path,
        matrix=sub_kmers_binned_table,
        sequences=np.array(sub_kmers_list, dtype='<U8'),
        bins=np.array(chr_bins_list, dtype='<U22')
    )

    with open(pickle_path, "wb") as pickle_file:
        pickle.dump(sub_kmers_binned_index, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)


def create_probability_matrix(
        kmers_binned_mat_name: str,
        sshic_contacts_name: str,
        sshic_dir: str,
        matrix_dir: str,
        bins_size: int,
):
    filament_name = kmers_binned_mat_name.split('_')[0]
    gnm_name = kmers_binned_mat_name.split('_')[1]
    k_size = int(kmers_binned_mat_name.split('_')[2].split('.')[0][1:])

    sshic_path = join(sshic_dir, sshic_contacts_name)
    kmers_load = np.load(join(matrix_dir, kmers_binned_mat_name))
    kmers_list = kmers_load["sequences"]
    kmers_matrix = kmers_load["matrix"]
    kmers_bins = kmers_load["bins"]

    df_sshic = pd.read_csv(sshic_path, sep=detect_delimiter(sshic_path))
    sshic_freq_mat = df_sshic["frequencies"].to_numpy()
    weight_mat = kmers_matrix * sshic_freq_mat
    cum_weight_mat = np.cumsum(weight_mat, axis=1)

    weight_mat = np.round(weight_mat, decimals=5).astype(np.float16)
    cum_weight_mat = np.round(cum_weight_mat, decimals=5).astype(np.float16)

    outputs_prefix = f"{filament_name}_{gnm_name}_k{k_size}_{bins_size//1000}kb"
    np.savez_compressed(
        join(matrix_dir, f"{outputs_prefix}_weights.npz"),
        matrix=weight_mat,
        sequences=kmers_list,
        bins=kmers_bins
    )

    np.savez_compressed(
        join(matrix_dir, f"{outputs_prefix}_cum_weights.npz"),
        matrix=cum_weight_mat,
        sequences=kmers_list,
        bins=kmers_bins
    )


if __name__ == '__main__':
    cwd = os.getcwd()
    data_folder = join(dirname(dirname(cwd)), "data")
    inputs_folder = join(data_folder, "inputs")
    index_folder = join(inputs_folder, "index")
    matrix_folder = join(inputs_folder, "matrix")
    threads = 16
    genome_name = "S288c"
    kmer_size = 8
    sequences_path = join(inputs_folder, "sequences.tsv")
    sshic_folder = join(inputs_folder, "sshic/donor_free")
    probes_to_keep = ['18605', '18611', '18614', '18589']

    bins_list = [10000, 20000]
    chr_lengths_dict = {
        1: 230218, 2: 813184, 3: 316620, 4: 1531933, 5: 576874, 6: 270161, 7: 1090940, 8: 562643,
        9: 439888, 10: 745751, 11: 666816, 12: 1078177, 13: 924431, 14: 784333, 15: 1091291, 16: 948066
    }

    genome_path = join(inputs_folder, f"{genome_name}.fa")
    full_kmers_index_prefix = f"{genome_name}_k{kmer_size}"
    full_kmers_index_name = f"{full_kmers_index_prefix}.pkl"
    full_kmers_index_path = join(index_folder, full_kmers_index_name)
    if not exists(full_kmers_index_path):
        compute_full_kmers_index(
            genome_path=genome_path,
            k=kmer_size,
            cpu=threads,
            index_dir=index_folder,
            output_name=full_kmers_index_name
        )

    df_seq: pd.DataFrame = pd.read_csv(sequences_path, sep="\t")
    dict_seq = df_seq.set_index("name")["sequence"].to_dict()

    for bin_ in bins_list:
        if not exists(join(sshic_folder, f"donor_free_merged_{bin_//1000}kb.tsv")):
            merge_contacts(
                inputs_dir=sshic_folder,
                bins_size=bin_,
                probes_to_keep=probes_to_keep,
                excluded_chromosomes=["2_micron", "chr_artificial", "mitochondrion"],
                output_name=f"donor_free_merged_{bin_//1000}kb.tsv"
            )

    for filament, sequence in dict_seq.items():
        fil_index_folder = join(index_folder, filament)
        fil_matrix_folder = join(matrix_folder, filament)
        sub_kmer_index_prefix = f"{filament}_{genome_name}_k{kmer_size}"

        if not exists(join(fil_index_folder, f"{sub_kmer_index_prefix}.pkl")):
            compute_sub_kmers_index(
                f=filament,
                seq=sequence,
                full_kmers_path=full_kmers_index_path
            )

        for bin_ in bins_list:
            if not exists(join(fil_matrix_folder, f"{sub_kmer_index_prefix}_{bin_//1000}kb.npz")):
                compute_sub_kmer_binning(
                    chr_sizes=chr_lengths_dict,
                    index_dir=fil_index_folder,
                    matrix_dir=fil_matrix_folder,
                    sub_kmers_name=f"{sub_kmer_index_prefix}.pkl",
                    b=bin_,
                    cpu=threads
                )

            if not exists(join(fil_matrix_folder, f"{sub_kmer_index_prefix}_{bin_//1000}kb_weights.npz")):
                create_probability_matrix(
                    kmers_binned_mat_name=f"{sub_kmer_index_prefix}_{bin_//1000}kb.npz",
                    sshic_contacts_name=f"donor_free_merged_{bin_//1000}kb.tsv",
                    sshic_dir=sshic_folder,
                    matrix_dir=fil_matrix_folder,
                    bins_size=bin_
                )
