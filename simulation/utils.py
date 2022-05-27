import numpy as np


def varange(arr: np.ndarray, n1: int, n2: int) -> np.ndarray:
    res = np.array([np.arange(elt - n1, elt + n2) for elt in arr])
    res = np.concatenate(res)
    return res


if __name__ == '__main__':
    my_array = np.array([10, 20, 30, 40])
    print(varange(my_array, 2, 2))
