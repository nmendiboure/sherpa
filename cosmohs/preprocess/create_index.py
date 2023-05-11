import joblib
import pandas as pd
import numpy as np
from joblib import Parallel, delayed

import classes.genome as genome
from utils.regex import find_kmers_index


def process_kmer(ref_genome, ii_kmer, kmer, bin_size):
    print(f"kmer #{ii_kmer} : {kmer}")
    chr_positions: dict = {}
    chr_count: dict = {}
    genome_count = 0
    for chr_name, chr_sequence in ref_genome.chr_sequences.items():
        nb_bins = len(chr_sequence[0]) // bin_size + 1
        forward, reverse = chr_sequence
        forward_pos = find_kmers_index(forward, kmer)
        reverse_pos = find_kmers_index(reverse, kmer)

        counter = len(forward_pos) + len(reverse_pos)
        if counter > 0:
            chr_positions[chr_name] = (forward_pos, reverse_pos)
            chr_count[chr_name] = counter
            genome_count += counter

    kmer_attributes = {kmer: {
        "genome_count": genome_count,
        "chr_count": chr_count,
        "chr_positions": chr_positions,
        }
    }

    return kmer_attributes


def main(reference_genome: genome.Genome, path_to_filaments_seq: str,  binning: int, kmer_size: int, threads: int,):

    # Importing the dataframe and creating the dictionary remain the same.
    df: pd.DataFrame = pd.read_csv(path_to_filaments_seq, sep="\t")
    dict_seq = df.set_index("name")["sequence"].to_dict()

    # Creating the needles set remains the same.
    needles: set = set()
    for filament, seq in dict_seq.items():
        needles.update(str.lower(seq[i: i + kmer_size]) for i in range(len(seq) - kmer_size + 1))

    needles: list = list(needles)
    if threads != 1:
        if threads > joblib.cpu_count():
            threads = -1
        results = Parallel(n_jobs=threads)(delayed(process_kmer)(reference_genome, ii_kmer, kmer, binning)
                                           for ii_kmer, kmer in enumerate(needles))
        merged_results = {}
        for res_dict in results:
            merged_results.update(res_dict)
    else:
        merged_results = {}
        for ii_kmer, kmer in enumerate(needles):
            merged_results.update(process_kmer(reference_genome, ii_kmer, kmer, binning))

    sorted_results = dict(sorted(merged_results.items(), key=lambda x: x[0].lower()))
    return sorted_results


if __name__ == '__main__':

    my_genome = genome.Genome("S288c_can1", "../../data/inputs/genomes/S288c-CAN1/Genome_S288c_CAN1.fa")
    microhomology_dict = main(my_genome, "../../data/inputs/sequences.tsv", 20000, 8, 16)

    chr_bins_positions = {}
    for kmer in microhomology_dict:
        for chr_pos in microhomology_dict[kmer]["chr_positions"]:
            forward, reverse = chr_pos

    pass
