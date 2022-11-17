import sys
import pickle
import numpy as np
from typing import Optional, Any
from Bio.Seq import Seq

from simulation.experiment import Protocol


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


def choose_random_value_dict(my_dict: dict):
    value = np.random.choice(list(my_dict.values()))
    key = get_key_from_value(my_dict, value)
    return {key: value}


def reverse_complement(sequence: str) -> str:
    seq = Seq(sequence)
    return str(seq.reverse_complement())


def save_logfile(path: str, protocol: Protocol):
    log = open(path + "/log.txt", "w")
    log.write('SIMULATION PARAMETERS LOGFILE \n\n')
    log.write('seed : ' + str(protocol.seed) + '\n')
    log.write('nb time steps : ' + str(protocol.num_time_step) + '\n')
    log.write('nb cells : ' + str(protocol.nb_cells) + '\n')
    log.write('kon : ' + str(protocol.kon) + '\n')
    log.write('koff1 : ' + str(protocol.koff1) + '\n')
    log.write('koff2 : ' + str(protocol.koff2) + '\n')
    log.write('ke1 : ' + str(protocol.ke1) + '\n')
    log.write('ke2 : ' + str(protocol.ke2) + '\n')
    log.write('nb RAD54 : ' + str(protocol.nb_rad54) + '\n')
    log.write('nb RDH54 : ' + str(protocol.nb_rdh54) + '\n')
    log.write('allowed mismatches : ' + str(protocol.mismatches) + '\n')
    log.close()


if __name__ == '__main__':
    my_array = np.array([10, 20, 30, 40])
    print(varange(my_array, 2))
    print("debug mode : " + str(is_debug()))
