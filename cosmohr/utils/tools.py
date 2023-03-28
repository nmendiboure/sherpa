import os
import sys
import tarfile
import pickle
import numpy as np
from typing import Optional, Any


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


def load_pickle(path: str):
    output = open(path, 'rb')
    data = pickle.load(output)
    output.close()
    return data


def dump_pickle(file: Any, path: str):
    output = open(path, 'wb')
    pickle.dump(file, output, protocol=pickle.HIGHEST_PROTOCOL)
    output.close()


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
    keys = [k for k, v in d.items() if v == val]
    if keys:
        return keys[0]
    else:
        return None


def uncompress_genome(path: str):
    if not os.path.exists(path + 'yeast-genome/'):
        tar = tarfile.open(path + 'yeast-genome.tar.bz2', 'r:bz2')
        tar.extractall(path=path)
        tar.close()

if __name__ == '__main__':
    my_array = np.array([10, 20, 30, 40])
    print(varange(my_array, 2))
    print("debug mode : " + str(is_debug()))
