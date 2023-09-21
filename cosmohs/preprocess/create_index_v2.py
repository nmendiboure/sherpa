import os
import shutil
from os.path import join, dirname, exists
import pickle
import copy
import numpy as np
import pandas as pd
from itertools import product
from multiprocessing import Pool, cpu_count
from classes.genome import Genome
from utils.regex import find_kmers_index


def sort_by_chr(
        df: pd.DataFrame,
        *args: str,
):

    order = ['chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr6', 'chr7', 'chr8', 'chr9', 'chr10', 'chr11',
             'chr12',  'chr13', 'chr14', 'chr15', 'chr16', '2_micron', 'mitochondrion', 'chr_artificial']

    df['chr'] = df['chr'].apply(lambda x: order.index(x) if x in order else len(order))
    if args:
        df = df.sort_values(by=['chr', *args])
    else:
        df = df.sort_values(by=['chr'])

    df['chr'] = df['chr'].map(lambda x: order[x])
    df.index = range(len(df))
    return df


def split_chr_in_bins(bin_size: int, chr_sizes: dict):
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


def split_sequence(sequence: str, kmer: int):
    """
    Split a DNA sequence into overlapping k-mers.

    Parameters
    ----------
    sequence : str
        The input DNA sequence.
    kmer : int
        The size of the k-mers.

    Returns
    -------
    list
        A list of k-mers extracted from the sequence.
    """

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

    ii_kmer, kmer, rad51_kmers_index, chr_bins, bin_ = args
    print(f"kmer #{ii_kmer} : {kmer}")
    kmer_mat = rad51_kmers_index[kmer]
    kmer_bins_pos = np.concatenate((kmer_mat, np.zeros((kmer_mat.shape[0], 1), dtype=np.int32)), axis=1)
    kmer_bins_pos[:, 3] = kmer_bins_pos[:, 2] // bin_ * bin_

    bins_counts = np.zeros(len(chr_bins), dtype=np.int32)
    for ii_bin, bin_name in enumerate(chr_bins):
        current_chr = int(bin_name.split('_')[0][3:])
        current_bin = int(bin_name.split('_')[1])
        current_bin_count = np.sum((kmer_bins_pos[:, 0] == current_chr) & (kmer_bins_pos[:, 3] == current_bin))
        bins_counts[ii_bin] = current_bin_count
    return ii_kmer, kmer, bins_counts, kmer_bins_pos


# def rebin_hic_contacts(df_unbinned: pd.DataFrame, binning: int, chr_bins):
#     chr_list = []
#     bins_list = []
#     for item in chr_bins:
#         chr_, start_, end_ = item.split('_')
#         chr_list.append(chr_)
#         bins_list.append(start_)
#
#     df_binned_template = pd.DataFrame({"chr": chr_list, "chr_bins": bins_list})
#     df_unbinned["end"] = df_unbinned["start"] + df_unbinned["sizes"]
#     df_unbinned.drop(columns=["genome_start"], inplace=True)
#     df_unbinned = df_unbinned[df_unbinned["chr"].isin([f"chr{i}" for i in range(1, 17)])]
#     df_unbinned["start_bin"] = df_unbinned["start"] // binning * binning
#     df_unbinned["end_bin"] = df_unbinned["end"] // binning * binning
#
#     df_cross_bins = df_unbinned[df_unbinned["start_bin"] != df_unbinned["end_bin"]].copy()
#     df_in_bin = df_unbinned.drop(df_cross_bins.index)
#     df_in_bin["chr_bins"] = df_in_bin["start_bin"]
#
#     df_cross_bins_a = df_cross_bins.copy()
#     df_cross_bins_b = df_cross_bins.copy()
#     df_cross_bins_a["chr_bins"] = df_cross_bins["start_bin"]
#     df_cross_bins_b["chr_bins"] = df_cross_bins["end_bin"]
#
#     fragments_columns = df_unbinned.filter(regex='^\d+$').columns.to_list()
#
#     correction_factors = (df_cross_bins_b["end"] - df_cross_bins_b["chr_bins"]) / df_cross_bins_b["sizes"]
#     for c in fragments_columns:
#         df_cross_bins_a[c] *= (1 - correction_factors)
#         df_cross_bins_b[c] *= correction_factors
#
#     df_binned_contacts = pd.concat([df_cross_bins_a, df_cross_bins_b, df_in_bin])
#     df_binned_contacts.drop(columns=["start_bin", "end_bin"], inplace=True)
#
#     df_binned_contacts = df_binned_contacts.groupby(["chr", "chr_bins"]).sum().reset_index()
#     df_binned_contacts = sort_by_chr(df_binned_contacts, 'chr_bins')
#
#     df_binned_contacts2 = pd.concat((df_binned_template, df_binned_contacts)).groupby(["chr", "chr_bins"]).sum()
#     df_binned_contacts.drop(columns=["start", "end", "sizes"], inplace=True)
#     df_binned_contacts = sort_by_chr(df_binned_contacts, 'chr_bins')
#     df_binned_contacts.fillna(0, inplace=True)
#
# def create_kmers_proba(hic_path, kmers_binned_table, chr_bins, binning):
#     df_hic = pd.read_csv(hic_path, sep="\t")
#     rebin_hic_contacts(df_hic, binning=binning, chr_bins=chr_bins)
#     # df_hic.insert(0, 'bins_names', df_hic.chr+'_'+df_hic.start_bins.astype(str)+'_'+df_hic.end_bins.astype(str))
#     # df_hic.drop(columns=['chr', 'start_bins', 'end_bins'], inplace=True)
#     pass


def main(cpu, genome_name, hic_path, cwd, bins, clear=False):
    """
    Main function for processing genome data.

    Parameters
    ----------
    cpu : int
        Number of CPU cores to use for parallel processing.
    genome_name : str
        Name of the genome.
    hic_path : str
        path of to the (ss)Hi-C contact file.
    cwd : str
        Current working directory.
    bins : list
        A list of bin sizes for chromosome splitting.
    clear: bool
        clear already generated files (matrix npz and pkl files)

    Returns
    -------
    None
    """

    data_dir = join(dirname(dirname(cwd)), "data")
    inputs_dir = join(data_dir, "inputs")
    index_dir = join(inputs_dir, "index")
    tables_dir = join(inputs_dir, "tables")

    if clear:
        shutil.rmtree(tables_dir, ignore_errors=True)
        shutil.rmtree(index_dir, ignore_errors=True)

    if not exists(index_dir):
        os.makedirs(index_dir)
    if not exists(tables_dir):
        os.makedirs(tables_dir)

    k = 8
    gnm = genome_name

    sequences_path = join(inputs_dir, "sequences.tsv")
    genome_path = join(inputs_dir, f"{gnm}.fa")
    hic_path = join(inputs_dir, hic_path)
    kmers_index_path = join(index_dir, f"{gnm}_k{k}.pkl")

    chr_lengths = {
        1: 230218, 2: 813184, 3: 316620, 4: 1531933, 5: 576874, 6: 270161, 7: 1090940, 8: 562643,
        9: 439888, 10: 745751, 11: 666816, 12: 1078177, 13: 924431, 14: 784333, 15: 1091291, 16: 948066
    }

    # Compute occurrences for all (4**k) kmer in the genome.
    # Store the index as pickle file

    if not exists(kmers_index_path):
        print(f"Creating kmer index table: {gnm}_k{k}.pkl \n")
        print(f"{4**k} kmers \n")
        genome = Genome(gnm)
        genome.read_file(genome_path)

        kmers = generate_kmers(k)
        cpu = min(cpu, cpu_count())
        with Pool(cpu) as p:
            results = p.map(process_kmer, [(ii_kmer, kmer, genome) for ii_kmer, kmer in enumerate(kmers)])

        kmers_table = {kmer: kmer_occ for kmer, kmer_occ in results}
        sorted_kmers_table = dict(sorted(kmers_table.items(), key=lambda x: x[0].lower()))
        with open(join(index_dir, f"{gnm}_k{k}.pkl"), "wb") as pickle_file:
            pickle.dump(sorted_kmers_table, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)

    with open(join(index_dir, f"{gnm}_k{k}.pkl"), 'rb') as pickle_file:
        all_kmers_index = pickle.load(pickle_file)

    # Import the sequences of the filaments and split them into kmers.
    # For each kmer, rebin the occurrences.
    df_seq: pd.DataFrame = pd.read_csv(sequences_path, sep="\t")
    dict_seq = df_seq.set_index("name")["sequence"].to_dict()

    for fil, seq in dict_seq.items():
        #  "0kb" the highest resolution. No binning
        seq = seq.lower()
        rad51_kmers_array = split_sequence(seq, k)
        rad51_kmers_index = {k: all_kmers_index[k] for k in rad51_kmers_array}
        matrix_name = join(index_dir, f"{fil}_{gnm}_k{k}_b{0}.npz")
        pickle_name = join(index_dir, f"{fil}_{gnm}_k{k}_b{0}.pkl")
        if not exists(matrix_name) or not exists(pickle_name):
            with open(join(index_dir, f"{fil}_{gnm}_k{k}_b0.pkl"), "wb") as pickle_file:
                pickle.dump(rad51_kmers_index, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)

        if bins:
            for b in bins:
                chr_bins_list = split_chr_in_bins(b, chr_lengths)
                matrix_name = join(tables_dir, f"{fil}_{gnm}_k{k}_b{b//1000}.npz")
                pickle_name = join(index_dir, f"{fil}_{gnm}_k{k}_b{b//1000}.pkl")
                if not exists(matrix_name) or not exists(pickle_name):
                    rad51_kmers_binned_index = copy.deepcopy(rad51_kmers_index)
                    kmers_binned_table = np.zeros((len(rad51_kmers_array), len(chr_bins_list)), dtype=np.int32)

                    with (Pool(cpu) as p):
                        results = p.map(
                            process_binning,
                            [(ii_kmer, kmer, rad51_kmers_index, chr_bins_list, b)
                             for ii_kmer, kmer in enumerate(rad51_kmers_array)])

                    for ii_kmer, kmer, bin_counts, kmer_mat_pos in results:
                        kmers_binned_table[ii_kmer] = bin_counts
                        rad51_kmers_binned_index[kmer] = kmer_mat_pos

                    np.savez_compressed(matrix_name, matrix=kmers_binned_table)
                    with open(pickle_name, "wb") as pickle_file:
                        pickle.dump(rad51_kmers_binned_index, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)
                else:
                    kmers_binned_table = np.load(matrix_name)["matrix"]

                # create_kmers_proba(
                #     hic_path=hic_path,
                #     kmers_binned_table=kmers_binned_table,
                #     chr_bins=chr_bins_list,
                #     binning=b
                # )


if __name__ == '__main__':
    cwd = os.getcwd()
    main(
        cpu=16,
        genome_name="S288c",
        hic_path="sshic/AD403/AD403_unbinned_frequencies.tsv",
        cwd=cwd,
        bins=[10000, 20000],
        clear=False
    )
