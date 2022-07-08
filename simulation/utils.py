import numpy as np

def varange(x: np.ndarray, n) -> np.ndarray:
    res = x[:, None] + np.arange(-n, n+1)
    res = np.concatenate(res)
    return res

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return array[idx]


if __name__ == '__main__':
    my_array = np.array([10, 20, 30, 40])
    print(varange(my_array, 2))
