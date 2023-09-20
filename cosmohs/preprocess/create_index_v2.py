import os
from os.path import join, dirname
import pickle
import numpy as np
import pandas as pd
from itertools import product
from multiprocessing import Pool, cpu_count
from classes.genome import Genome
from utils.regex import find_kmers_index


def split_sequence(sequence: str, kmer: int):
    n = len(sequence) - kmer + 1
    return sorted([sequence[i:i + kmer] for i in range(n)])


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
            kmer_occurrences[counter] = [chr_id, -1, c_pos]
            counter += 1

    return {kmer: kmer_occurrences}


def create_kmer_index(k: int, cpu: int, inputs_path: str, genome_name: str, filename: str):

    print(f"Creating kmer index table: {gnm}_k{k}.pkl \n")
    genome = Genome(genome_name)
    genome.read_file(join(inputs_path, f"{genome_name}.fa"))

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
    with open(join(inputs_path, "index", f"{filename}.pkl"), "wb") as pickle_file:
        pickle.dump(kmers_table, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)
    del pickle_file
    return sorted_res


if __name__ == '__main__':
    cwd = os.getcwd()
    data_dir = join(dirname(dirname(cwd)), "data")
    inputs_dir = join(data_dir, "inputs")
    index_dir = join(inputs_dir, "index")

    k = 8
    gnm = "S288c"
    threads = 16
    sequences_path = join(inputs_dir, "sequences.tsv")

    chr_lengths = {
        1: 230218, 2: 813184, 3: 316620, 4: 1531933, 5: 576874, 6: 270161, 7: 1090940, 8: 562643,
        9: 439888, 10: 745751, 11: 666816, 12: 1078177, 13: 924431, 14: 784333, 15: 1091291, 16: 948066
    }

    if os.path.exists(f"../../data/inputs/index/{gnm}_k{k}.pkl"):
        print(f"Index file already exists: {gnm}_k{k}.pkl")

        with open(join(index_dir, "S288c_k8.pkl"), 'rb') as pickle_file:
            kmers_index = pickle.load(pickle_file)
    else:
        kmers_index = create_kmer_index(k=k, cpu=threads, inputs_path=inputs_dir, genome_name=gnm, filename=f"{gnm}_k{k}")

    if not os.path.exists(sequences_path):
        raise ValueError(f"file '{sequences_path}' does not exist.")
    else:
        df: pd.DataFrame = pd.read_csv(sequences_path, sep="\t")
        dict_filament = df.set_index("name")["sequence"].to_dict()
        del df

    for f, seq in dict_filament.items():
        seq = seq.lower()
        filament_kmers_array = split_sequence(seq, k)
        filament_kmers_index = {k: kmers_index[k] for k in filament_kmers_array}
        with open(join(index_dir, f"{f}_{gnm}_k{k}.pkl"), "wb") as pickle_file:
            pickle.dump(filament_kmers_index, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)

