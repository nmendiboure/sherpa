import sys
import numpy as np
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


def find_nearest(array: list | np.ndarray,
                 key: int | float,
                 mode: str) -> int | float:
    array = np.asarray(array)
    if mode == 'upper':
        # the smallest element of array greater than key
        return array[array > key].min()
    elif mode == 'lower':
        # the largest element of array less than key
        return array[array < key].max()
    else:
        return array[(np.abs(array - key)).argmin()]


def get_key_from_value(d, val):
    keys = [k for k, v in d.items() if v == val]
    if keys:
        return keys[0]
    else:
        return None


def choose_random_value_dict(my_dict: dict):
    value = np.random.choice(list(my_dict.values()))
    key = get_key_from_value(my_dict, value)
    return {key: value}


def reverse_complement(sequence: str) -> str:
    seq = Seq(sequence)
    return str(seq.reverse_complement())


if __name__ == '__main__':
    my_array = np.array([10, 20, 30, 40])
    print(varange(my_array, 2))
    print("debug mode : " + str(is_debug()))
