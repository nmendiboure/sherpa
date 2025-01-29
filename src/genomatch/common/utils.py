import os
import sys
import yaml
import pandas as pd
import numpy as np

import genomatch.common.log as log

logger = log.logger


def is_debug() -> bool:
    """
    Check if the script is running in debug mode

    Returns:
    -------
        bool: True if the script is running in debug mode, False otherwise
    """

    _debug_ = any("pydevd" in module for module in sys.modules)
    return _debug_


def find_closest_lower(array: np.ndarray, value: int) -> int:
    if value <= np.min(array):
        return 0
    else:
        return array[array < value].max()


def find_closest_upper(array: np.ndarray, value: int) -> int:
    if value >= np.max(array):
        return 10**5
    else:
        return array[array > value].min()


def smooth_data(data: np.ndarray, width: int) -> np.ndarray:
    """
    Smooth data using a moving average

    Parameters:
    ----------
        data: np.ndarray
            Data to smooth
        width: int
            Size of the window

    Returns:
    -------
        np.ndarray: Smoothed data
    """

    window = np.ones(int(width))/float(width)
    return np.convolve(data, window, 'same')
