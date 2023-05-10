import pandas as pd
import classes.genome as genome
import classes.filament as filament

if __name__ == '__main__':
    s288c = genome.Genome.create_genome_object(
        name="S288c",
        file_path="../../data/inputs/genomes/S288c/Genome_S288c.fa",
        read_format="fasta",
        desc="S288c-R64-2-1-v2014 with a donor LYS2 on chr2",
        output_dir="../../data/pickle/",
        void=False
    )

    s288c_modified = genome.Genome.create_genome_object(
        name="S288c_can1",
        file_path="../../data/inputs/genomes/S288c-CAN1/Genome_S288c_CAN1.fa",
        read_format="fasta",
        desc="S288c-R64-2-1-v2014 modified with 2 donor for LY : LYS2 on chr2 and CAN1 on chr5",
        output_dir="../../data/pickle/",
        void=False
    )

    df: pd.DataFrame = pd.read_csv("../../data/inputs/sequences.tsv", sep="\t")
    dict_seq = df.set_index("name")["sequence"].to_dict()

    seq2000 = str.lower(dict_seq["LY"]).split('\n')[0]
    seq1000 = str.lower(dict_seq["L"]).split('\n')[0]
    seq500 = str.lower(dict_seq["L500"]).split('\n')[0]

    print("LY \n")
    filament.Filament.create_filament(s288c, seq2000, "LY", 20000, 8, "../../data/pickle/")
    print("L \n")
    filament.Filament.create_filament(s288c, seq1000, "L", 20000, 8, "../../data/pickle/")
    print("L500 \n")
    filament.Filament.create_filament(s288c, seq500, "L500", 20000, 8, "../../data/pickle/")

    print("--- DONE ---")
