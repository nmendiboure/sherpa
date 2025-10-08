import re

from Bio import SeqIO
from Bio.SeqIO.FastaIO import FastaIterator
from Bio.Seq import Seq
import yaml

# --- 1. Load LY sequence from YAML ---
with open("filaments-sequences.yaml", encoding="utf-8") as yaml_file:
    flt_dict = yaml.safe_load(yaml_file)
LY_seq = flt_dict["LY"].upper()
LY_len = len(LY_seq)
L200 = LY_seq[:200]
revcomp = str(Seq(LY_seq).reverse_complement()).upper()

# Precompile regex for faster repeated searches
pat_plus = re.compile(LY_seq)
pat_minus = re.compile(revcomp)

# --- 2. Scan chromosome by chromosome ---
fasta_path = "/home/adminico/Documents/projects-src/genomatch/test_data/S288c_genomes/S288c-Lys2-Can1.fa"
with open(fasta_path, encoding="utf-8") as fasta_file:
    for rec in FastaIterator(fasta_file):
        chrom = rec.id
        if chrom == "chr5" or chrom == "chr2":
            seq = str(rec.seq).upper()

            # Find matches on + strand
            pos_plus = [m.start() for m in pat_plus.finditer(seq)]
            # Find matches on - strand (search revcomp on forward string)
            pos_minus = [m.start() for m in pat_minus.finditer(seq)]

            # --- Report ---
            print(f"\nChromosome: {chrom}")
            print(f"LY length: {LY_len} bp")
            if pos_plus:
                print(f"  + strand: {len(pos_plus)} match(es)")
                for p in pos_plus:
                    print(f"    {p}–{p+LY_len}")
            else:
                print("  + strand: 0 match")

            if pos_minus:
                print(f"  - strand: {len(pos_minus)} match(es)")
                for p in pos_minus:
                    print(f"    {p}–{p+LY_len}")
            else:
                print("  - strand: 0 match")



fasta_path2 = "/home/adminico/Documents/projects-src/genomatch/test_data/S288c_genomes/S288c-Lys2.fa"
records = list(SeqIO.parse(fasta_path2, "fasta"))
for rec in records:
    chrom = rec.id
    if chrom == "chr5":
        seq = str(rec.seq).upper()
        new_seq = seq[:33026] + L200 + seq[33026+200:]

        rec.seq = Seq(new_seq)

with open("./S288c_genomes/S288c-Lys2-L200.fa", "w", encoding="utf-8") as out_fasta:
    SeqIO.write(records, out_fasta, "fasta")


