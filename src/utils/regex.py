import re
from pathlib import Path
from Bio.Seq import Seq
from Bio.SeqIO.FastaIO import FastaIterator


def reverse_complement(sequence: Seq | str) -> Seq:
    if type(sequence) == str:
        sequence = Seq(sequence)
    return sequence.reverse_complement()


def generate_kmers(sequence: Seq, kmer_size: int) -> set[Seq]:
    return {
        Seq(sequence[i: i + kmer_size]) for i in range(len(sequence) - kmer_size + 1)
    }


def generate_kmers_original(sequence: Seq, kmer_size: int) -> list[Seq]:
    kmers: list[Seq] = []
    start = kmer_size - 1
    for i in range(start, len(sequence), 1):
        current_micro_seq = Seq(sequence[i - start: i + 1])
        # We had to add this check to avoid the duplication of k-mers
        if current_micro_seq not in kmers:
            kmers.append(current_micro_seq)
    return kmers


def load_fasta(fasta_file: str) -> dict[str, dict[str, Seq]]:
    fasta_dict: dict[str, dict[str, Seq]] = {}
    with Path(fasta_file).open("r", encoding="UTF-8") as genome:
        for record in FastaIterator(genome):
            seq = record.seq.lower()
            fasta_dict[record.id] = {"5to3": seq, "3to5": reverse_complement(seq)}
    return fasta_dict


def find_kmers_original(sequence: Seq, kmer: Seq) -> list[int]:
    positions = [
        m.start()
        for m in re.finditer(
            pattern=r"(?=(" + str(kmer) + "))", string=str(sequence)
        )
    ]
    return positions


def find_kmers_find(sequence: Seq, kmer: Seq) -> list[int]:
    current = 0
    positions: list[int] = []
    while current < len(sequence):
        index = sequence.find(kmer, current)
        if index == -1:
            break
        positions.append(index)
        current = index + 1
    return positions


def find_kmers_index(sequence: Seq, kmer: Seq) -> list[int]:
    positions: list[int] = []
    current = 0
    try:
        while True:
            index = sequence.index(kmer, current)
            positions.append(index)
            current = index + 1
    except ValueError:
        # Exception thrown when the kmer is not found
        # This is our exit condition
        pass
    return positions


if __name__ == "__main__":
    # Load the big fasta file
    chr_sequences = load_fasta(
        "../../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa"
    )

    # Generate the micro-sequences
    micro_size = 8
    sequences = Seq(
        "ATGACTAACGAAAAGGTCTGGATAGAGAAGTTGGATAATCCAACTCTTTCAGTGTTACCACATGACTTTTTACGCCCACAATCTTTAT"
    ).lower()

    micro_sequences = generate_kmers(sequences, micro_size)

    # Actual calculus
    genome_count = 0
    chr_count: dict[str, int] = {}
    chr_locations: dict[str, dict[str, list[int]]] = {}
    micro_fragment_stats: dict[
        int, dict[str, int | dict[str, int] | dict[str, dict[str, list[int]]]]
    ] = {}

    for ii_micro, micro_seq in enumerate(micro_sequences):
        for chr_counter, (chromosome, contents) in enumerate(chr_sequences.items()):
            pos = find_kmers_find(contents["5to3"], micro_seq)
            rc_pos = find_kmers_find(contents["3to5"], micro_seq)
            chr_locations[chromosome] = {"5to3": pos, "3to5": rc_pos}
            chr_counter += len(pos) + len(rc_pos)
            chr_count[chromosome] = chr_counter
            genome_count += chr_counter

        micro_fragment_stats[ii_micro] = {
            "occurrences genome": genome_count,
            "occurrences chromosomes": chr_count,
            "locations chromosomes": chr_locations,
        }

    print('done')
