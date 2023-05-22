import joblib
import pickle
import pandas as pd
from joblib import Parallel, delayed

from classes.genome import Genome
from utils.regex import find_kmers_index
from utils.tools import reverse_chr_bin_and_pos


def process_kmer(genome, ii_kmer, kmer, bin_size):
    print(f"kmer #{ii_kmer} : {kmer}")

    chr_bins_pos = {}
    genome_count = 0
    chr_count = {}

    # Iterate over chromosome sequences in reference genome
    for chr_name, chr_sequence in genome.chr_sequences.items():
        chr_counter = 0
        nb_bins = len(chr_sequence[0]) // bin_size + 1
        chr_bins_pos[chr_name] = {}

        # Divide each chromosome sequence into bins and process them
        for ii_bin in range(nb_bins):
            bin_start = ii_bin * bin_size
            bin_stop = (ii_bin + 1) * bin_size

            watson_seq = chr_sequence[0][bin_start:bin_stop + 8]
            watson_positions = find_kmers_index(watson_seq, kmer)

            if len(watson_positions) > 0:
                chr_bins_pos[chr_name].setdefault(bin_start, ([], []))
                chr_bins_pos[chr_name][bin_start][0].extend(watson_positions)

            crick_seq = chr_sequence[1][bin_start:bin_stop + 8]
            crick_positions = find_kmers_index(crick_seq, kmer)
            if len(crick_positions) > 0:
                for ck in crick_positions:
                    ck_to_wt_bin, ck_to_wt_pos = reverse_chr_bin_and_pos(
                        chr_len=genome.chr_lengths[chr_name],
                        current_bin=bin_start,
                        current_bin_pos=ck,
                        bin_size=bin_size
                    )
                    chr_bins_pos[chr_name].setdefault(ck_to_wt_bin, ([], []))
                    chr_bins_pos[chr_name][ck_to_wt_bin][1].append(ck_to_wt_pos)

            chr_counter += len(watson_positions) + len(crick_positions)

        chr_count[chr_name] = chr_counter
        genome_count += chr_counter

    kmer_attributes = {kmer: {
        "genome_count": genome_count,
        "chr_count": chr_count,
        "chr_bins_pos": chr_bins_pos,
        }
    }

    return kmer_attributes


def main(reference_genome: Genome, path_to_filaments_seq: str,  binning: int, kmer_size: int, threads: int,):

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

    my_genome = Genome("S288c")
    my_genome.read_file("../../data/inputs/Genome_S288c.fa")
    pre_load_dict = main(my_genome, "../../data/inputs/sequences.tsv", 20000, 8, threads)

    output = open("../../data/inputs/prebinned_index_S288c.pkl", 'wb')
    pickle.dump(pre_load_dict, output, protocol=pickle.HIGHEST_PROTOCOL)
    output.close()
