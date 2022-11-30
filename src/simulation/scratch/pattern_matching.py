import re
from Bio.SeqIO.FastaIO import FastaIterator
from Bio.Seq import Seq


def reverse_complement(sequence: str) -> str:
    my_sequence = Seq(sequence)
    return str(my_sequence.reverse_complement())


def read_genome_fasta(path: str):
    genome = open(path, "r")
    chr_sequences = {}
    for record in FastaIterator(genome):
        chr_id = record.id
        seq = str(record.seq).lower()
        rc_seq = reverse_complement(seq)
        chr_sequences[chr_id] = {'5to3': seq, '3to5': rc_seq}
    genome.close()
    return chr_sequences


def create_micro_sequences(sequence: str, micro_size: int):

    micro_sequences = []
    start = micro_size - 1
    for i in range(start, len(sequence), 1):
        current_mh_seq = sequence[i - start:i + 1]
        micro_sequences.append(current_mh_seq)
    return micro_sequences


def pattern_matching(chr_sequences: dict, micro_sequences: list):
    genome_count = 0
    chr_count = {}
    chr_locations = {}
    micro_fragment_stats = {}
    for ii_micro, micro_seq in enumerate(micro_sequences):
        for chr_idx in list(chr_sequences.keys()):
            chr_counter = 0
            seq = chr_sequences[chr_idx]['5to3']
            pos = [m.start() for m in re.finditer(pattern=r'(?=(' + micro_seq + '))', string=seq)]

            rc_seq = chr_sequences[chr_idx]['3to5']
            rc_pos = [m.start() for m in re.finditer(pattern=r'(?=(' + micro_seq + '))', string=rc_seq)]

            chr_locations[chr] = {'5to3': pos, '3to5': rc_pos}
            chr_counter += len(pos) + len(rc_pos)
            chr_count[chr_idx] = chr_counter
            genome_count += chr_counter

        micro_fragment_stats[ii_micro] = {'occurrences genome': genome_count,
                                          'occurrences chromosomes': chr_count,
                                          'locations chromosomes': chr_locations}


chromosomes_sequences = read_genome_fasta('../../../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa')
sequence = 'ATGACTAACGAAAAGGTCTGGATAGAGAAGTTGGATAATCCAACTCTTTCAGTGTTACCACATGACTTTTTACGCCCACAATCTTTAT'.lower()

print('DONE')




