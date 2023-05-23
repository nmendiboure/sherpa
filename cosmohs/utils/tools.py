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


def varange(x, n):
    if isinstance(x, np.ndarray):
        res = x[:, None] + np.arange(-n, n+1)
        return res.ravel()
    elif isinstance(x, list):
        res = []
        for i in x:
            res.extend(range(i - n, i + n + 1))
        return res
    else:
        raise TypeError('x must be a numpy ndarray or a python list')


def find_nearest(
        array: list | np.ndarray,
        key: int | float,
        mode: str,
        maxi: Optional[int] = 10000,
        mini: Optional[int] = 0
) -> int | float:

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


def split_chr_in_bins(bin_size: int):
    chr_bins = []
    chr_sizes = {"chr1": 230218, "chr2": 813184, "chr3": 316620, "chr4": 1531933, "chr5": 576874,
                 "chr6": 270161, "chr7": 1090940, "chr8": 562643, "chr9": 439888, "chr10": 745751,
                 "chr11": 666816, "chr12": 1078177, "chr13": 924431, "chr14": 784333, "chr15": 1091291,
                 "chr16": 948066}

    for chrom, size in chr_sizes.items():
        nb_bins = size // bin_size + 1
        for bbin in range(nb_bins):
            chr_bins.append(chrom + '_' + str(bbin*bin_size) + '_' + str((bbin+1)*bin_size))
    return chr_bins


def reverse_chr_bin_and_pos(chr_len, current_bin, current_bin_pos, bin_size):
    new_pos = chr_len - (current_bin + current_bin_pos)
    new_bin = new_pos // bin_size * bin_size
    new_bin_pos = new_pos - new_bin
    return new_bin, new_bin_pos


if __name__ == '__main__':
    my_array = np.array([10, 20, 30, 40])
    print(varange(my_array, 2))
    print("debug mode : " + str(is_debug()))
