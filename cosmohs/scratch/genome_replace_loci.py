import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

fasta_file = "../../data/inputs/genomes/S288c-CAN1/Genome_S288c.fa"
output_file = "../../data/inputs/genomes/S288c-CAN1/Genome_S288c-CAN1.fa"

df: pd.DataFrame = pd.read_csv("../../data/inputs/sequences.tsv", sep="\t")
LY = df.set_index("name")["sequence"].to_dict()["LY"]

records = list(SeqIO.parse(fasta_file, "fasta"))

for record in records:
    if record.id == "chr5":
        modified_seq = str(record.seq[:33026]) + LY + str(record.seq[33026 + len(LY):])
        record.seq = Seq(modified_seq)
        break

SeqIO.write(records, output_file, "fasta")
