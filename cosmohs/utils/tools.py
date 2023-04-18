import os
import sys
import tarfile
import numpy as np
import pandas as pd
from typing import Optional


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
    return res.ravel()


def find_nearest(array: list | np.ndarray,
                 key: int | float,
                 mode: str,
                 maxi: Optional[int] = 10000,
                 mini: Optional[int] = 0,) -> int | float:
    array = np.asarray(array)
    if mode == 'upper':
        # the smallest element of array GREATER than key
        if key >= np.max(array):
            return maxi
        else:
            return array[array > key].min()
    elif mode == 'lower':
        # the largest element of array LESS than key
        if key <= np.min(array):
            return mini
        else:
            return array[array < key].max()
    else:
        return array[(np.abs(array - key)).argmin()]


def get_key_from_value(d, val):
    for k, v in d.items():
        if v == val:
            return k
    return None


def uncompress_genome(path: str):
    if not os.path.exists(path + 'yeast-genome/'):
        tar = tarfile.open(path + 'yeast-genome.tar.bz2', 'r:bz2')
        tar.extractall(path=path)
        tar.close()


def detect_delimiter(path: str):
    with open(path, 'r') as file:
        contents = file.read()
    tabs = contents.count('\t')
    commas = contents.count(',')
    if tabs > commas:
        return '\t'
    else:
        return ','


def sort_by_chr(
        df: pd.DataFrame,
        col1: str = 'chr',
        col2: Optional[str] = None,
        col3: Optional[str] = None
):

    order = ['chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr6', 'chr7',
             'chr8', 'chr9', 'chr10', 'chr11', 'chr12', 'chr13', 'chr14',
             'chr15', 'chr16', '2_micron', 'mitochondrion', 'chr_artificial']

    df[col1] = df[col1].map(lambda x: order.index(x) if x in order else len(order))
    if col2 is not None:
        if col3 is not None:
            df = df.sort_values(by=[col1, col2, col3])
        else:
            df = df.sort_values(by=[col1, col2])
    else:
        df = df.sort_values(by=[col1])
    df[col1] = df[col1].map(lambda x: order[x])
    df.index = range(len(df))
    return df


if __name__ == '__main__':
    my_array = np.array([10, 20, 30, 40])
    print(varange(my_array, 2))
    print("debug mode : " + str(is_debug()))
