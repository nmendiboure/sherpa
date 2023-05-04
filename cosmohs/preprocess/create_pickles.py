import classes.genome as genome
import classes.filament as filament

if __name__ == '__main__':
    yeast_genome = genome.Genome.create_genome_object(
        name="yeast",
        file_path="../../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa",
        read_format="fasta",
        desc="S288c-R64-2-1-v2014",
        output_dir="../../data/pickle/",
        void=False
    )

    with open('../../data/inputs/sequences.txt', 'r') as f:
        seq2000, seq1000, seq500 = f.readlines()
    f.close()

    seq2000 = str.lower(seq2000.split('\n')[0])
    seq1000 = str.lower(seq1000.split('\n')[0])
    seq500 = str.lower(seq500.split('\n')[0])

    print("LY \n")
    filament.Filament.create_filament(yeast_genome, seq2000, "LY", 20000, 8, "../../data/pickle/")
    print("L \n")
    filament.Filament.create_filament(yeast_genome, seq1000, "L", 20000, 8, "../../data/pickle/")
    print("L500 \n")
    filament.Filament.create_filament(yeast_genome, seq500, "L500", 20000, 8, "../../data/pickle/")

    print("--- DONE ---")
