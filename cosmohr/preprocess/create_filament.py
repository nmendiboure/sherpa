import os
import numpy as np
import matplotlib.pyplot as plt

from classes.filament import Filament
from classes.genome import Genome


def microhomologies_distribution_scatter(
        filament: Filament):

    occ = filament.micro_occurrences
    uid = np.arange(len(occ))
    micro_size = len(filament.microhomologies[0].sequence)

    plt.figure(figsize=(12, 8))
    plt.scatter(uid, occ, marker='.')
    plt.title("Microhomologies of size {0} occurrence's distribution in the whole genome".format(micro_size))
    plt.ylabel("Number of occurrences in the genome")
    plt.xlabel("UID of microhomologies")
    plt.close()


def microhomologies_distribution_boxplot(
        filament: Filament):

    micro_size = len(filament.microhomologies[0].sequence)
    plt.figure(figsize=(8, 12))
    plt.boxplot(filament.micro_occurrences)
    plt.yscale('log')
    plt.xticks([1], ['S.Cerevisiae'])
    plt.title("Microhomologies of size {0} occurrence's distribution in the whole genome".format(micro_size))
    plt.ylabel("Number of occurrence in the genome")
    plt.close()


if __name__ == '__main__':
    yeast_genome = Genome.load_pickle('../../data/lys2/pickle/yeast_genome_object.pickle')
    try:
        if not isinstance(yeast_genome, Genome):
            raise TypeError("The imported object is not of type 'Genome'")
    except NameError:
        raise ImportError("Genome class is not defined. "
                          "Make sure you have imported the appropriate library")

    if not os.path.exists('../../data/lys2/pickle/LY_filament_object.pickle'):
        with open('../../data/lys2/sequences.txt', 'r') as f:
            seq2000, seq1000, seq500 = f.readlines()
        f.close()

        seq2000 = str.lower(seq2000.split('\n')[0])
        seq1000 = str.lower(seq1000.split('\n')[0])
        seq500 = str.lower(seq500.split('\n')[0])

        LY = Filament(sequence=seq2000, name='LY', uid='2000')
        LY.split_filament_microhomologies(kmer_size=8)
        LY.compute_microhomologies_attributes(genome=yeast_genome, bin_size=20000)
        LY.dump_pickle(path='../../data/lys2/pickle/LY_filament_object.pickle')

        L = Filament(sequence=seq1000, name='L', uid='1000')
        L.split_filament_microhomologies(kmer_size=8)
        L.compute_microhomologies_attributes(genome=yeast_genome, bin_size=20000)
        L.dump_pickle(path='../../data/lys2/pickle/L_filament_object.pickle')

        L500 = Filament(sequence=seq500, name='L500', uid='500')
        L500.split_filament_microhomologies(kmer_size=8)
        L500.compute_microhomologies_attributes(genome=yeast_genome, bin_size=20000)
        L500.dump_pickle(path='../../data/lys2/pickle/L500_filament_object.pickle')

    else:
        LY = Filament.load_pickle('../../data/lys2/pickle/LY_filament_object.pickle')
        try:
            if not isinstance(LY, Filament):
                raise TypeError("The imported object is not of type 'Filament'")
        except NameError:
            raise ImportError("Filament class is not defined. "
                              "Make sure you have imported the appropriate library")

    # microhomologies_distribution_scatter(filament=LY)
    # microhomologies_distribution_boxplot(filament=LY)

    print("--- DONE ---")
