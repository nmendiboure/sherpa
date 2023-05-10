import pandas as pd
import classes.genome as genome
import classes.filament as filament

if __name__ == '__main__':
    yeast_genome = genome.Genome.create_genome_object(
        name="yeast",
        file_path="../../data/inputs/genomes/S288c/Genome_S288c.fa",
        read_format="fasta",
        desc="S288c-R64-2-1-v2014",
        output_dir="../../data/pickle/",
        void=False
    )

    df: pd.DataFrame = pd.read_csv("../../data/inputs/sequences.tsv", sep="\t")
    dict_seq = df.set_index("name")["sequence"].to_dict()

    seq2000 = str.lower(dict_seq["LY"]).split('\n')[0]
    seq1000 = str.lower(dict_seq["L"]).split('\n')[0]
    seq500 = str.lower(dict_seq["L500"]).split('\n')[0]

    print("LY \n")
    filament.Filament.create_filament(yeast_genome, seq2000, "LY", 20000, 8, "../../data/pickle/")
    print("L \n")
    filament.Filament.create_filament(yeast_genome, seq1000, "L", 20000, 8, "../../data/pickle/")
    print("L500 \n")
    filament.Filament.create_filament(yeast_genome, seq500, "L500", 20000, 8, "../../data/pickle/")

    print("--- DONE ---")
