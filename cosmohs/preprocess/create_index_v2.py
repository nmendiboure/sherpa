import pickle
import numpy as np
from itertools import product
from multiprocessing import Pool, cpu_count
from classes.genome import Genome
from utils.regex import find_kmers_index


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
            w_pos = chr_lengths[chr_id] - c_pos
            kmer_occurrences[counter] = [chr_id, -1, w_pos]
            counter += 1

    return {kmer: kmer_occurrences}


def main(k: int, cpu: int, genome_path: str, filename: str):

    genome = Genome("S288c")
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

    with open(f"../../data/{filename}.pkl", "wb") as pickle_file:
        pickle.dump(kmers_table, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == '__main__':
    chr_lengths = {
        1: 230218, 2: 813184, 3: 316620, 4: 1531933, 5: 576874, 6: 270161, 7: 1090940, 8: 562643,
        9: 439888, 10: 745751, 11: 666816, 12: 1078177, 13: 924431, 14: 784333, 15: 1091291, 16: 948066
    }

    main(k=8, cpu=16, genome_path="../../data/inputs/Genome_S288c.fa", filename="S288c_k8")

