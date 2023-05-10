import pandas as pd
import numpy as np
import classes.donor as donor
import classes.genome as genome
import classes.filament as filament

if __name__ == '__main__':

    """
    ###############
    DONOR(S)
    ###############
    """
    lys2 = donor.Donor(
        name='lys2',
        chromosome='chr2',
        strand="3to5",
        positions=[p for p in np.arange(339258, 343437)],
        bins=['chr2_320000_340000', 'chr2_340000_360000']
    )

    can1 = donor.Donor(
        name='can1',
        chromosome='chr5',
        strand="5to3",
        positions=[p for p in np.arange(33026, 35095)],
        bins=['chr5_20000_40000']
    )

    """
    ###############
    GENOME
    ###############
    """
    s288c_can1: genome.Genome = genome.Genome(
        name="S288c_can1",
        read_format="fasta",
        description="S288c-R64-2-1-v2014 modified with 2 donor for LY : LYS2 on chr2 and CAN1 on chr5")

    s288c_can1.import_chr_sequences("../../data/inputs/genomes/S288c-CAN1/Genome_S288c_CAN1.fa")
    s288c_can1.dump_pickle(output_dir="../../data/pickles/")

    """
    ###############
    FILAMENT(S)
    ###############
    """
    df: pd.DataFrame = pd.read_csv("../../data/inputs/sequences.tsv", sep="\t")
    dict_seq = df.set_index("name")["sequence"].to_dict()

    seq2000 = str.lower(dict_seq["LY"])
    seq1000 = str.lower(dict_seq["L"])
    seq500 = str.lower(dict_seq["L500"])

    print("LY \n")
    LY: filament.Filament = filament.Filament(sequence=seq2000, name="LY", micro_size=8)
    LY.split_filament_microhomologies()
    LY.add_donors(lys2, can1)
    LY.compute_microhomologies_attributes(my_genome=s288c_can1, bin_size=20000)
    LY.dump_pickle(output_dir="../../data/pickles/")
    LY.microhomologies_distribution_scatter()
    LY.microhomologies_distribution_boxplot()

    print("L \n")
    L: filament.Filament = filament.Filament(sequence=seq1000, name="LY", micro_size=8)
    L.split_filament_microhomologies()
    L.add_donors(lys2, can1)
    L.compute_microhomologies_attributes(my_genome=s288c_can1, bin_size=20000)
    L.dump_pickle(output_dir="../../data/pickles/")
    L.microhomologies_distribution_scatter()
    L.microhomologies_distribution_boxplot()

    print("L500 \n")
    L500: filament.Filament = filament.Filament(sequence=seq500, name="LY", micro_size=8)
    L500.split_filament_microhomologies()
    L500.add_donors(lys2, can1)
    L500.compute_microhomologies_attributes(my_genome=s288c_can1, bin_size=20000)
    L500.dump_pickle(output_dir="../../data/pickles/")
    L500.microhomologies_distribution_scatter()
    L500.microhomologies_distribution_boxplot()

    print("--- DONE ---")
