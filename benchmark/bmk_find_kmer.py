import os
import random
from os.path import join, dirname
from time import time
from utils import regex
from classes.genome import Genome


if "__main__" == __name__:
    cwd = os.getcwd()
    genome = Genome("S288c")
    genome.read_file(join(dirname(cwd), "data", "inputs", "S288c.fa"))

    bases = ["a", "t", "g", "c"]
    random.seed(42)
    for k in range(1, 11):
        kmer = "".join([random.choice(bases) for _ in range(k)])
        print(f"K-mer: {kmer} of size {k}")

        start = time()
        for i in range(1, 17):
            seq = genome.chr_sequences[f"chr{i}"][0]
            regex.find_kmers_original(seq, kmer)
        print(f"Using re finditer built-in function: {time() - start}")

        start = time()
        for i in range(1, 17):
            seq = genome.chr_sequences[f"chr{i}"][0]
            regex.find_kmers_find(seq, kmer)
        print(f"Using str find built-in function: {time() - start}")

        start = time()
        for i in range(1, 17):
            seq = genome.chr_sequences[f"chr{i}"][0]
            regex.find_kmers_index(seq, kmer)
        print(f"Using str index built-in function: {time() - start}")
        print("\n")

    pass
