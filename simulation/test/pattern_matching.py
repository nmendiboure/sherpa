import re
import random
import time
from Bio.SeqIO.FastaIO import FastaIterator
from Bio.Seq import Seq


def reverse_complement(sequence: str) -> str:
    my_sequence = Seq(sequence)
    return str(my_sequence.reverse_complement())


path = '../../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa'
sequences = 'ATGACTAACGAAAAGGTCTGGATAGAGAAGTTGGATAATCCAACTCTTTCAGTGTTACCACATGACTTTTTACGCCCACAATCTTTAT'.lower()
micro_size = 8


def read_genome_fasta(path: str):
    genome = open(path, "r")
    chr_sequences = {}
    for record in FastaIterator(genome):
        chr_id = record.id
        seq = str(record.seq).lower()
        rc_seq = reverse_complement(seq)
        chr_sequences[chr_id] = {'5to3': seq, '3to5': rc_seq}
    genome.close()


def create_micro_sequences(sequence: str, micro_size: int):

    micro_sequences = []
    start = micro_size - 1
    for i in range(start, len(sequences), 1):
        current_mh_seq = sequences[i - start:i + 1]
        current_mh_uid = i - start
        micro_sequences.append(current_mh_seq)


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


def compare(r1, r2, microseq_len: int, test_condition=1):
    # condition 1: make microseqs/indexes from longer sequence and search against shorter
    # condition 2: use regex to find position of microseq in reference sequence
    # condition 3: use regex to find position of microseq in reference sequence after verifying
    # if microseq in reference strain
    start_time = time.time()
    if test_condition == 1:
        r1, r2 = r2, r1
    # assemble dictionary containing microsequences and index positions
    microseq_di = {}
    for i in range(len(r1)-microseq_len):
        microseq = r1[i:i+microseq_len]
        if microseq not in microseq_di:
            microseq_di[microseq] = []
        microseq_di[microseq].append([i, i + microseq_len])
    # mark for deletion
    for microseq in microseq_di:
        # condition 2
        if test_condition == 2:
            microseq_di[microseq] = [m.start() for m in re.finditer(pattern=r'(?=('+microseq+'))', string=r2)]
        elif microseq not in r2:
            microseq_di[microseq] = []
        # condition 3
        elif test_condition == 3:
            microseq_di[microseq] = [m.start() for m in re.finditer(pattern=r'(?=('+microseq+'))', string=r2)]
    print(time.time() - start_time) # run time
    # delete and return
    return {x: y for x, y in microseq_di.items() if y != []}


r_short = "".join([random.choices(["A", "T", "G", "C"])[0] for x in range(2069)])
r_long = "".join([random.choices(["A", "T", "G", "C"])[0] for y in range(1000000)])

len(compare(r_short, r_long, 8, test_condition=1).keys())
len(compare(r_short, r_long, 8, test_condition=2).keys())
len(compare(r_short, r_long, 8, test_condition=3).keys())

print('DONE')




