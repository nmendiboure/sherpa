import re
from Bio import SeqIO


with open('../data/LYS2/sequences.txt', 'r') as f:
    seq2000, seq1000, seq500 = f.readlines()
f.close()

seq2000 = str.lower(seq2000.split('\n')[0])
seq1000 = str.lower(seq1000.split('\n')[0])
seq500 = str.lower(seq500.split('\n')[0])

sequences = []
fragment = "ATGACTAACGAAAAGGTCTGGATAGAGAAGTTGGATAATCCAACTCTTTCAGTGTT"
for i in range(7, len(fragment), 1):
    sequences.append(fragment[i-7:i+1].lower())

mh_locations = {mh: {} for mh in sequences}
bin_size = 10000
for mh in sequences:
    yeast_genome = open("../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa", "r")
    chr_locations = {}
    for record in SeqIO.parse(yeast_genome, 'fasta'):
        seq = str(record.seq).lower()
        revcomp_seq = str(record.reverse_complement().seq).lower()
        nb_bins = len(record) // bin_size + 1
        bins_locations = {k: {'pos': [], 'rc_pos': []} for k in range(nb_bins)}

        pos = [m.start() for m in re.finditer(pattern=mh, string=seq)]
        rc_pos = [m.start() for m in re.finditer(pattern=mh, string=revcomp_seq)]

        for p in pos:
            q = p // bin_size
            r = p % bin_size
            bins_locations[q]['pos'].append(r)

        for rc_p in rc_pos:
            q = rc_p // bin_size
            r = rc_p % bin_size
            bins_locations[q]['rc_pos'].append(r)

        bins_locations = {k: v for k, v in bins_locations.items() if len(v['pos']) > 0 or len(v['rc_pos'])}
        chr_locations[record.id] = bins_locations

    mh_locations[mh] = chr_locations
    yeast_genome.close()

print("DONE")