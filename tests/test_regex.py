from Bio.Seq import Seq
from timeit import timeit
from utils.regex import load_fasta, generate_kmers, generate_kmers_original
from utils.regex import find_kmers_original, find_kmers_find, find_kmers_index

if __name__ == "__main__":
    # Load the big fasta file
    chr_sequences = load_fasta(
        "../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa"
    )

    # Generate the micro-sequences
    micro_size = 8
    sequences = Seq(
        "ATGACTAACGAAAAGGTCTGGATAGAGAAGTTGGATAATCCAACTCTTTCAGTGTTACCACATGACTTTTTACGCCCACAATCTTTAT"
    ).lower()
    micro_sequences = generate_kmers(sequences, micro_size)

    # k-mer generation benchmark
    test_size = 1000
    kmer_generation_time = timeit(
        "generate_kmers(sequences, micro_size)", number=test_size, globals=globals()
    )
    kmer_generation_original_time = timeit(
        "generate_kmers_original(sequences, micro_size)",
        number=test_size,
        globals=globals(),
    )

    print(f"New k-mer generation time     : {kmer_generation_time}")
    print(f"Original k-mer generation time: {kmer_generation_original_time}")
    print(f"There are {len(micro_sequences)} k-mers")

    # k-mer search benchmark
    test_size = 1000
    haystack = next(iter(chr_sequences.values()))["5to3"]
    needle = next(iter(micro_sequences))
    search_original_time = timeit(
        "find_kmers_original(haystack, needle)",
        number=test_size,
        globals=globals(),
    )
    search_find_time = timeit(
        "find_kmers_find(haystack, needle)",
        number=test_size,
        globals=globals(),
    )
    search_index_time = timeit(
        "find_kmers_index(haystack, needle)",
        number=test_size,
        globals=globals(),
    )

    print(f"Search with original time: {search_original_time}")
    print(f"Search with find time    : {search_find_time}")
    print(f"Search with index time   : {search_index_time}")

