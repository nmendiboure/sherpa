from src.simulation.classes.filament import Filament
from src.simulation.classes.genome import Genome
import src.simulation.utils.tools as tools

if __name__ == '__main__':
    yeast_genome = tools.load_pickle('../../../data/lys2/pickle/yeast_genome_object.pickle')
    try:
        if not isinstance(yeast_genome, Genome):
            raise TypeError("The imported object is not of type 'Genome'")
    except NameError:
        raise ImportError("Genome class is not defined. Make sure you have imported the appropriate library")

    with open('../../../data/lys2/sequences.txt', 'r') as f:
        seq2000, seq1000, seq500 = f.readlines()
    f.close()

    seq2000 = str.lower(seq2000.split('\n')[0])
    LY = Filament(sequence=seq2000, name='LY', uid='2000')
    LY.split_filament_microhomologies(microhomology_size=8)
    LY.compute_microhomologies_attributes(genome=yeast_genome, bin_size=20000, mode='p')
    LY.to_pickle(path='../../../data/lys2/pickle/')

    print("--- DONE ---")
