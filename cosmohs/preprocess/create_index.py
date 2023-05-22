import joblib
import pickle
import pandas as pd
from joblib import Parallel, delayed

import classes.genome as genome
from utils.regex import find_kmers_index


def process_kmer(ref_genome, ii_kmer, kmer, bin_size):
    print(f"kmer #{ii_kmer} : {kmer}")

    chr_bins_pos = {}
    genome_count = 0
    chr_count = {}

    # Iterate over chromosome sequences in reference genome
    for chr_name, chr_sequence in ref_genome.chr_sequences.items():
        chr_counter = 0
        nb_bins = len(chr_sequence[0]) // bin_size + 1
        chr_bins_pos[chr_name] = {}

        # Divide each chromosome sequence into bins and process them
        for ii_bin in range(nb_bins):
            watson_start = ii_bin * bin_size
            watson_stop = (ii_bin + 1) * bin_size

            bin_seq = chr_sequence[0][watson_start:watson_stop + 8]
            bin_rc_seq = chr_sequence[1][watson_start:watson_stop + 8]

            pos = find_kmers_index(bin_seq, kmer)
            rc_pos = find_kmers_index(bin_rc_seq, kmer)
            bin_counter = len(pos) + len(rc_pos)
            crick_to_watson_start = ((ref_genome.chr_lengths[chr_name] // bin_size + 1) * bin_size) - watson_stop

            if bin_counter > 0:
                # Assign or append the kmers found in the bin sequence
                chr_bins_pos[chr_name].setdefault(watson_start, ([], []))
                chr_bins_pos[chr_name][watson_start][0].extend(pos)

                chr_bins_pos[chr_name].setdefault(crick_to_watson_start, ([], []))
                chr_bins_pos[chr_name][crick_to_watson_start][1].extend(rc_pos)

                chr_counter += bin_counter

        chr_count[chr_name] = chr_counter
        genome_count += chr_counter

    kmer_attributes = {kmer: {
        "genome_count": genome_count,
        "chr_count": chr_count,
        "chr_bins_pos": chr_bins_pos,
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
    from utils.tools import is_debug
    if is_debug():
        threads = 1
    else:
        threads = 16

    my_genome = genome.Genome("S288c")
    my_genome.read_file("../../data/inputs/Genome_S288c.fa")
    pre_load_dict = main(my_genome, "../../data/inputs/sequences.tsv", 20000, 8, threads)

    output = open("../../data/inputs/prebinned_index_S288c.pkl", 'wb')
    pickle.dump(pre_load_dict, output, protocol=pickle.HIGHEST_PROTOCOL)
    output.close()
