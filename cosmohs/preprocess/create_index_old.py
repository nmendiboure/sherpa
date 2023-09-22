import pandas as pd
from multiprocessing import Pool, cpu_count
import pickle

from classes.genome import Genome
from utils.regex import find_kmers_index
from utils.tools import reverse_chr_bin_and_pos


def process_kmer(args):
    """
    Process a given k-mer (a subsequence of length k in the DNA sequence).

    Parameters
    ----------
    args : tuple
        A tuple containing:
        - genome : Genome
            The genome object that contains chromosome sequences and lengths.
        - ii_kmer : int
            The index of the k-mer being processed.
        - kmer : str
            The k-mer subsequence to be processed.
        - bin_size : int
            The size of each bin when the chromosome sequence is divided into bins.

    Returns
    -------
    dict
        A dictionary where the key is the k-mer and the value is another dictionary containing:
        - genome_count: The count of the k-mer in the entire genome.
        - chr_count: A dictionary where the key is the chromosome name and the value is the count of the k-mer
        in that chromosome.
        - chr_bins_pos: A dictionary where the key is the chromosome name and the value is another dictionary.
          This inner dictionary's key is the bin start position and the value is a tuple of two lists containing
          the positions of the k-mer in the Watson and Crick strands respectively.
    """
    genome, ii_kmer, kmer, bin_size = args
    print(f"kmer #{ii_kmer} : {kmer}")

    chr_bins_pos = {}
    genome_count = 0
    chr_count = {}

    for chr_name, chr_sequence in genome.chr_sequences.items():
        chr_counter = 0
        nb_bins = len(chr_sequence[0]) // bin_size + 1
        chr_bins_pos[chr_name] = {}

        for ii_bin in range(nb_bins):
            bin_start = ii_bin * bin_size
            bin_stop = (ii_bin + 1) * bin_size

            watson_seq = chr_sequence[0][bin_start:bin_stop + 8]
            watson_positions = find_kmers_index(watson_seq, kmer)

            if watson_positions:
                chr_bins_pos[chr_name].setdefault(bin_start, ([], []))
                chr_bins_pos[chr_name][bin_start][0].extend(watson_positions)

            crick_seq = chr_sequence[1][bin_start:bin_stop + 8]
            crick_positions = find_kmers_index(crick_seq, kmer)

            if crick_positions:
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

    kmer_attributes = {
        kmer: {
            "genome_count": genome_count,
            "chr_count": chr_count,
            "chr_bins_pos": chr_bins_pos,
        }
    }

    return kmer_attributes


def main(genome: Genome, df_sequences: pd.DataFrame, binning: int, kmer_size: int, cpu: int, output_file: str):
    """
    The main function that processes all k-mers in the DNA sequence and saves the result into a pickle file.

    Parameters
    ----------
    genome : Genome
        The genome object that contains chromosome sequences and lengths.
    df_sequences : pd.DataFrame
        A DataFrame that contains DNA sequences.
    binning : int
        The size of each bin when the chromosome sequence is divided into bins.
    kmer_size : int
        The size of the k-mers to be processed.
    cpu : int
        The number of CPUs to use for parallel processing. If it's greater than the number of available CPUs,
        it will be set to the number of available CPUs.
    output_file : str
        The path of the output file where the result will be saved as a pickle file.

    Returns
    -------
    None
    """
    dict_seq = df_sequences.set_index("name")["sequence"].to_dict()
    needles = set()

    for filament, seq in dict_seq.items():
        needles.update(str.lower(seq[i: i + kmer_size]) for i in range(len(seq) - kmer_size + 1))

    needles = list(needles)
    cpu = min(cpu, cpu_count())

    with Pool(cpu) as p:
        results = p.map(process_kmer, [(genome, ii_kmer, kmer, binning) for ii_kmer, kmer in enumerate(needles)])

    merged_results = {}
    for res_dict in results:
        merged_results.update(res_dict)

    sorted_res = dict(sorted(merged_results.items(), key=lambda x: x[0].lower()))

    with open(output_file, "wb") as pickle_file:
        pickle.dump(sorted_res, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == '__main__':
    from utils.tools import is_debug

    if is_debug():
        threads = 1
    else:
        threads = 16

    my_genome = Genome("S288c")
    my_genome.read_file("../../data/inputs/Genome_S288c.fa")

    df = pd.read_csv("../../data/inputs/sequences.tsv", sep="\t")

    main(my_genome, df, 20000, 8, threads, "../../data/inputs/prebinned_index_S288c.pkl")
