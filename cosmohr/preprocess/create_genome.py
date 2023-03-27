from classes.genome import Genome

if __name__ == '__main__':

    yeast_genome = Genome(name='yeast', read_format='fasta', description='S288c-R64-2-1-v2014')
    yeast_genome.import_chr_sequences('../../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa')
    # yeast_genome.to_pickle(path='../../data/lys2/pickle/')
    yeast_genome.to_json(path='../../data/lys2/pickle/')

    print("--- DONE ---")
