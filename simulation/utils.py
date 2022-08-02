import numpy as np
import pandas as pd
from math import isnan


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


if __name__ == '__main__':
    my_array = np.array([10, 20, 30, 40])
    print(varange(my_array, 2))
