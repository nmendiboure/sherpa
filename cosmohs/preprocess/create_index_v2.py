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


def split_chr_in_bins(bin_size: int, chr_sizes: dict):
    chr_bins = []
    for chr_id, size in chr_sizes.items():
        nb_bins = size // bin_size + 1
        for bin_ in range(nb_bins):
            chr_bins.append(f"chr{chr_id}_{bin_*bin_size}_{(bin_ + 1) * bin_size}")
    return chr_bins


def split_sequence(sequence: str, kmer: int):
    n = len(sequence) - kmer + 1
    return [sequence[i:i + kmer] for i in range(n)]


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

    ii_k, kmer, genome, verbose = args
    if verbose:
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

    return {kmer: kmer_occurrences}


def process_binning(args):
    ii_kmer, kmer, rad51_kmers_index, chr_bins, b = args
    print(f"kmer #{ii_kmer} : {kmer}")
    kmer_mat = rad51_kmers_index[kmer]
    kmer_bins_pos = np.concatenate((kmer_mat, np.zeros((kmer_mat.shape[0], 1), dtype=np.int32)), axis=1)
    kmer_bins_pos[:, 3] = kmer_bins_pos[:, 2] // b * b

    bins_counts = np.zeros(len(chr_bins), dtype=np.int32)
    for ii_bin, bin_name in enumerate(chr_bins):
        current_chr = int(bin_name.split('_')[0][3:])
        current_bin = int(bin_name.split('_')[1])
        current_bin_count = np.sum((kmer_bins_pos[:, 0] == current_chr) & (kmer_bins_pos[:, 3] == current_bin))
        bins_counts[ii_bin] = current_bin_count

    return ii_kmer, kmer, bins_counts, kmer_bins_pos


if __name__ == '__main__':
    cwd = os.getcwd()
    data_dir = join(dirname(dirname(cwd)), "data")
    inputs_dir = join(data_dir, "inputs")
    index_dir = join(inputs_dir, "index")
    tables_dir = join(inputs_dir, "tables")

    k = 8
    gnm = "S288c"
    cpu = 16
    bins = [20000]

    sequences_path = join(inputs_dir, "sequences.tsv")
    genome_path = join(inputs_dir, f"{gnm}.fa")
    kmers_index_path = join(index_dir, f"{gnm}_k{k}.pkl")

    chr_lengths = {
        1: 230218, 2: 813184, 3: 316620, 4: 1531933, 5: 576874, 6: 270161, 7: 1090940, 8: 562643,
        9: 439888, 10: 745751, 11: 666816, 12: 1078177, 13: 924431, 14: 784333, 15: 1091291, 16: 948066
    }

    """
    Compute occurrences for all (4**k) kmer in the genome.
    Store the index as pickle file
    """
    if not exists(kmers_index_path):
        print(f"Creating kmer index table: {gnm}_k{k}.pkl \n")
        genome = Genome(gnm)
        genome.read_file(genome_path)

        kmers = generate_kmers(k)
        cpu = min(cpu, cpu_count())
        kmers_table = {}

        verbose = True
        if cpu > 1:
            verbose = False
        with Pool(cpu) as p:
            results = p.map(process_kmer, [(ii_kmer, kmer, genome, verbose) for ii_kmer, kmer in enumerate(kmers)])

        for res_dict in results:
            kmers_table.update(res_dict)

        sorted_res = dict(sorted(kmers_table.items(), key=lambda x: x[0].lower()))
        with open(join(index_dir, f"{gnm}_k{k}.pkl"), "wb") as pickle_file:
            pickle.dump(kmers_table, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)

    with open(join(index_dir, f"{gnm}_k{k}.pkl"), 'rb') as pickle_file:
        all_kmers_index = pickle.load(pickle_file)

    """
    Import the sequences of the filaments and split them into kmers.
    For each kmer, rebin the occurrences.
    """

    df_seq: pd.DataFrame = pd.read_csv(sequences_path, sep="\t")
    dict_seq = df_seq.set_index("name")["sequence"].to_dict()

    for fil, seq in dict_seq.items():
        seq = seq.lower()
        rad51_kmers_array = split_sequence(seq, k)
        rad51_kmers_index = {k: all_kmers_index[k] for k in rad51_kmers_array}

        with open(join(index_dir, f"{fil}_{gnm}_k{k}_b0.pkl"), "wb") as pickle_file:
            pickle.dump(rad51_kmers_index, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)

        if bins:
            for b in bins:
                chr_bins = split_chr_in_bins(b, chr_lengths)
                rad51_kmers_binned_index = copy.deepcopy(rad51_kmers_index)
                kmers_binned_table = np.zeros((len(rad51_kmers_array), len(chr_bins)), dtype=np.int32)

                with Pool(cpu) as p:
                    results = p.map(process_binning,
                                    [(ii_kmer, kmer, rad51_kmers_index, chr_bins, b) for ii_kmer, kmer in
                                     enumerate(rad51_kmers_array)])

                for ii_kmer, kmer, bin_counts, kmer_mat_pos in results:
                    kmers_binned_table[ii_kmer] = bin_counts
                    rad51_kmers_binned_index[kmer] = kmer_mat_pos

                np.savez_compressed(join(tables_dir, f"{fil}_{gnm}_k{k}_b{b}_count.npz"), matrix=kmers_binned_table)

                with open(join(index_dir, f"{fil}_{gnm}_k{k}_b{b}.pkl"), "wb") as pickle_file:
                    pickle.dump(rad51_kmers_binned_index, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)




