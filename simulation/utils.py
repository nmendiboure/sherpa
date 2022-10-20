import sys
import os
import numpy as np
import pandas as pd
from typing import Tuple
from Bio.Seq import Seq


def is_debug() -> bool:
    gettrace = getattr(sys, 'gettrace', None)

    if gettrace is None:
        return False
    else:
        v = gettrace()
        if v is None:
            return False
        else:
            return True


def varange(x: np.ndarray, n) -> np.ndarray:
    res = x[:, None] + np.arange(-n, n+1)
    res = np.concatenate(res)
    return res


def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return array[idx]


def self_micros_format(label: str) -> dict:
    self_micros = pd.read_table(f"./data/LYS2/{label}_self-microhomologies.txt", sep='\t', header=0)
    self_micros = self_micros.drop_duplicates(subset=[label])
    self_micros_dict = {}

    for i, pos in enumerate(self_micros['position1']):
        self_micros_dict[pos] = np.array([], dtype=int)
        for j in range(1, self_micros.shape[1]):
            duplicate = self_micros.iloc[i, j]
            if duplicate > 0:
                self_micros_dict[pos] = np.append(self_micros_dict[pos], int(duplicate))

    return self_micros_dict


def contacts_bins_format(path_to_contacts: str,
                         path_to_bins: str,
                         bin_size: int) -> Tuple[np.ndarray, dict, dict]:
    df_sequences_per_bin = pd.read_csv(path_to_bins, header=0)
    sequences_bins = np.array([col for col in df_sequences_per_bin.columns][1:], dtype='<U22')

    df_contacts_per_bin = pd.read_csv(path_to_contacts, sep="\t", header=0)
    df_contacts_per_bin = df_contacts_per_bin.rename(columns={df_contacts_per_bin.columns[-1]: "frequency"})
    frequencies = df_contacts_per_bin['frequency'].values
    contacts_bins = []

    for i in range(df_contacts_per_bin.shape[0]):
        current_bin = str(df_contacts_per_bin.iloc[i, 0]) + "_" +  \
              str(df_contacts_per_bin.iloc[i, 1]) + "_" + \
              str(df_contacts_per_bin.iloc[i, 1] + bin_size)
        contacts_bins.append(current_bin)

    to_remove = np.where(~np.isin(sequences_bins, contacts_bins))[0]
    new_df_sequences_per_bin = df_sequences_per_bin.drop(columns=sequences_bins[to_remove])
    bins_to_ids = {k: v for v, k in enumerate(np.delete(sequences_bins, to_remove))}
    bins_to_freq = dict(zip(contacts_bins, frequencies))

    contacts_bins_matrix = new_df_sequences_per_bin.iloc[:, 1:].to_numpy() * df_contacts_per_bin['frequency'].values
    return contacts_bins_matrix, bins_to_ids, bins_to_freq


def reverse_complement(sequence: str) -> str:
    seq = Seq(sequence)
    return str(seq.reverse_complement())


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
    my_array = np.array([10, 20, 30, 40])
    print(varange(my_array, 2))
    print("debug mode : " + str(is_debug()))
