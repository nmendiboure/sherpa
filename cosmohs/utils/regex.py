import re
from pathlib import Path
from Bio.Seq import Seq
from Bio.SeqIO.FastaIO import FastaIterator


def reverse_complement(sequence: Seq | str) -> Seq:
    if type(sequence) == str:
        sequence = Seq(sequence)
    return sequence.reverse_complement()


def generate_kmers_set(sequence: Seq | str, kmer_size: int) -> set[Seq | str]:
    #   set to avoid duplicates
    if isinstance(sequence, str):
        return {sequence[i: i + kmer_size] for i in range(len(sequence) - kmer_size + 1)}

    elif isinstance(sequence, Seq):
        return {Seq(sequence[i: i + kmer_size]) for i in range(len(sequence) - kmer_size + 1)}


def generate_kmers_dict(sequence: Seq | str, kmer_size: int) -> dict[int, Seq | str]:
    #   dict [id : Seq]
    #   duplicates are kept
    if isinstance(sequence, str):
        return {i: sequence[i: i + kmer_size] for i in range(len(sequence) - kmer_size + 1)}

    elif isinstance(sequence, Seq):
        return {i: Seq(sequence[i: i + kmer_size]) for i in range(len(sequence) - kmer_size + 1)}


def generate_kmers_original(sequence: Seq | str, kmer_size: int, dupkeep: bool = False) -> list[Seq | str]:
    kmers: list[Seq | str] = []
    start = kmer_size - 1
    for i in range(start, len(sequence), 1):
        if isinstance(sequence, Seq):
            current_micro_seq = Seq(sequence[i - start: i + 1])
        else:
            current_micro_seq = sequence[i - start: i + 1]
        # We had to add this check to avoid the duplication of k-mers
        if dupkeep:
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


def find_kmers_original(sequence: Seq | str, kmer: Seq | str) -> list[int]:
    positions = [
        m.start()
        for m in re.finditer(
            pattern=r"(?=(" + str(kmer) + "))", string=str(sequence)
        )
    ]
    return positions


def find_kmers_find(sequence: Seq | str, kmer: Seq | str) -> list[int]:
    current = 0
    positions: list[int] = []
    while current < len(sequence):
        index = sequence.find(kmer, current)
        if index == -1:
            break
        positions.append(index)
        current = index + 1
    return positions


def find_kmers_index(sequence: Seq | str, kmer: Seq | str) -> list[int]:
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

