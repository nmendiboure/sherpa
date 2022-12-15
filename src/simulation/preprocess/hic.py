import os
import re
import pickle
import numpy as np
import pandas as pd
from typing import Optional, Tuple
from simulation.classes.genome import Genome
from simulation.classes.filament import Filament
from src.simulation.classes.microhomology import MicroHomology


def contacts_bins_format(hic_contacts: str,
                         mh_bins_occurrences: str,
                         bin_size: int) -> Tuple[np.ndarray, dict]:

    df_mh_bins_occurrences = pd.read_csv(mh_bins_occurrences, index_col=0)
    bins_list_1 = np.array([col for col in df_mh_bins_occurrences.columns][1:], dtype='<U22')

    df_hic_contacts_per_bin = pd.read_csv(hic_contacts, sep="\t", header=0)
    df_hic_contacts_per_bin = df_hic_contacts_per_bin.rename(columns={df_hic_contacts_per_bin.columns[-1]: "frequency"})
    bins_list_2 = []

    for i in range(df_hic_contacts_per_bin.shape[0]):
        current_bin = str(df_hic_contacts_per_bin.iloc[i, 0]) + "_" +  \
              str(df_hic_contacts_per_bin.iloc[i, 1]) + "_" + \
              str(df_hic_contacts_per_bin.iloc[i, 1] + bin_size)
        bins_list_2.append(current_bin)

    to_remove = np.where(~np.isin(bins_list_1, bins_list_2))[0]
    new_microhomologies_bins_occurrences = df_mh_bins_occurrences.drop(columns=bins_list_1[to_remove])
    contacts_bins_matrix = \
        new_microhomologies_bins_occurrences.iloc[:, 1:].to_numpy() * df_hic_contacts_per_bin['frequency'].values
    bins_to_ids = {k: v for v, k in enumerate(bins_list_2)}
    return contacts_bins_matrix, bins_to_ids


def compute_microhomologies_bins_occurrences(microhomologies_list: list,
                                             genome: Genome,
                                             bin_size: int,
                                             out_dir: Optional[str] = None):
    res = []
    bins_names = []
    for ii_micro, micro in enumerate(microhomologies_list):
        micro = micro.lower()
        bins_count = []
        print('MicroHomology :', ii_micro, micro)
        for ii_chr in genome.chr_sequences.keys():
            seq = genome.chr_sequences[ii_chr]['5to3']
            rc_seq = genome.chr_sequences[ii_chr]['3to5']
            nb_bins = len(seq) // bin_size + 1
            for ii_bin in range(0, nb_bins, 1):
                bin_counter = 0
                start = ii_bin * bin_size
                stop = (ii_bin + 1) * bin_size
                bin_seq = seq[start:stop + 8]
                bin_rc_seq = rc_seq[start:stop + 8]
                bin_counter += len(re.findall(pattern=r'(?=('+micro+'))', string=bin_seq))
                bin_counter += len(re.findall(pattern=r'(?=('+micro+'))', string=bin_rc_seq))
                bins_count.append(bin_counter)
                if ii_micro == 0:
                    bins_names.append(ii_chr + '_' + str(start) + '_' + str(stop))

        res.append(bins_count)
    df = pd.DataFrame(np.asarray(res), columns=bins_names)
    df.insert(loc=0, column='sequences', value=np.asarray(microhomologies_list))
    df.set_index('sequences')
    df.to_csv(out_dir + 'microhomologies_bins_occurrences.csv')


def compute_microhomologies_bins_proba(out_dir: str):
    df = pd.read_csv(out_dir + 'microhomologies_bins_occurrences.csv', index_col=0)
    proba = df.iloc[:, 1:].to_numpy(dtype=float)
    for i in range(proba.shape[0]):
        proba[i, :] = np.round(proba[i, :] / np.sum(proba[i, :]), 5)

    df2 = pd.DataFrame(proba, columns=df.columns[1:])
    df2.insert(loc=0, column='sequences', value=df.iloc[:, 0])
    df2.set_index('sequences')
    df2.to_csv(out_dir + 'microhomologies_bins_probabilities.csv')


def shift_contact_bins_start_end_position(file: str, y: int, output: str):
    df = pd.read_table(file, header=0, sep="\t")
    for i in range(len(df)):
        df.iloc[i, 1] += y
        df.iloc[i, 2] += y

    if not os.path.exists(output):
        os.makedirs(output)

    file2save = file.split("/")
    file2save = output + str((file2save[-1]).split(".")[0]) + ".csv"

    df.to_csv(file2save, index=False)


if __name__ == '__main__':
    with open('../../../data/lys2/pickle/yeast_genome_object.pickle', 'rb') as file1:
        yeast_genome = pickle.load(file1)
    with open('../../../data/lys2/pickle/LY_filament_object.pickle', 'rb') as file2:
        LY = pickle.load(file2)
        if LY.__class__ == Filament and LY.microhomologies[0].__class__ == MicroHomology:
            print('pickle : Successful importation of LY filament')

    # output_dir = '../data/lys2/'
    # compute_microhomologies_bins_occurrences(microhomologies_list=LY.mh_sequences,
    #                                          genome=yeast_genome,
    #                                          bin_size=10000,
    #                                          out_dir=output_dir)
    #
    # compute_microhomologies_bins_proba(out_dir='../data/lys2/')
    contacts_bins_format(hic_contacts="../data/lys2/LeftDSB_contacts_100000_110000_10kb.tsv",
                         mh_bins_occurrences="../data/lys2/microhomologies_bins_occurrences.csv",
                         bin_size=10000)

    print('--- Done ---')
