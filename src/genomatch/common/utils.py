import os
import sys
import json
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

    gettrace = getattr(sys, 'gettrace', None)

    if gettrace is None:
        return False
    else:
        v = gettrace()
        if v is None:
            return False
        else:
            return True


def detect_delimiter(path: str) -> str:
    """
    Detect the delimiter of a file

    Parameters:
    ----------
        path: str
            Path to the file

    Returns:
    -------
        str: Delimiter of the file
    """
    with open(path, 'r') as file:
        contents = file.read()
    tabs = contents.count('\t')
    commas = contents.count(',')
    if tabs > commas:
        return '\t'
    else:
        return ','


def get_slurm_config() -> dict[str, int]:
    n_nodes = int(os.getenv('SLURM_NNODES', 1))
    n_tasks = int(os.getenv('SLURM_NTASKS', 1))
    n_tasks_per_node = int(os.getenv('SLURM_NTASKS_PER_NODE', 1))
    cpus_per_task = int(os.getenv('SLURM_CPUS_PER_TASK', 1))
    n_total_cpus = cpus_per_task * n_tasks
    return {
        'n_nodes': n_nodes,
        'n_tasks': n_tasks,
        'n_tasks_per_node': n_tasks_per_node,
        'cpus_per_task': cpus_per_task,
        'n_total_cpus': n_total_cpus
    }


def sort_by_chr(df: pd.DataFrame, *args: str) -> pd.DataFrame:
    """
    Sort a DataFrame by chromosome and other columns

    Parameters:
    ----------
        df: pd.DataFrame
            DataFrame to sort
        args: str
            Columns to sort by

    Returns:
    -------
        pd.DataFrame: Sorted DataFrame
    """

    order = ['chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr6', 'chr7',
             'chr8', 'chr9', 'chr10', 'chr11', 'chr12', 'chr13', 'chr14',
             'chr15', 'chr16', '2_micron', 'mitochondrion', 'chr_artificial']

    df['chr'] = df['chr'].apply(lambda x: order.index(x) if x in order else len(order))

    if args:
        df = df.sort_values(by=['chr', *args])
    else:
        df = df.sort_values(by=['chr'])

    df['chr'] = df['chr'].map(lambda x: order[x])
    df.index = range(len(df))

    return df


def read_json(path: str) -> dict:
    """
    Read a json file

    Parameters:
    ----------
        path: str
            Path to the json file

    Returns:
    -------
        dict: Data from the json file
    """
    with open(path, 'r') as file:
        data = json.load(file)

    return data


def read_yaml(path: str) -> dict:
    """
    Read a yaml file

    Parameters:
    ----------
        path: str
            Path to the yaml file

    Returns:
    -------
        dict: Data from the yaml file
    """
    with open(path, 'r') as file:
        data = yaml.safe_load(file)

    return data


def check_simulation_mode(conf: dict) -> int:
    """
    Check the simulation mode configuration in the configuration file.

    Parameters:
    ----------
        conf: dict
            Configuration dictionary of a simulation from yaml / json file.

    Returns:
    -------
        int: 0 if in combination mode, 1 if in no combination mode, -1 if configuration is invalid.
    """

    # Log the initial check process
    logger.info("Checking simulation mode configuration")

    # Check if 'params' key exists and its type
    if 'params' in conf and isinstance(conf['params'], list):
        # Assuming all elements in list should be dictionaries for no combination mode
        if all(isinstance(item, dict) for item in conf['params']):
            logger.info("Simulation mode: No combination mode (Each simulation has a defined parameter set)")
            return 1
    elif 'params' in conf and isinstance(conf['params'], dict):
        # Check if all values in the dictionary are lists (expecting lists of values for combination mode)
        if all(isinstance(v, list) for v in conf['params'].values()):
            logger.info("Simulation mode: Combination mode (Combination of all parameters together)")
            return 0

    # If configurations do not match expected patterns, log an error and exit
    logger.error("Invalid configuration. Please check the configuration file.")
    show_configuration_examples()
    return -1


def show_configuration_examples():
    """
    Prints configuration examples for clarity.
    """
    logger.error("""
    Combination mode: Combination of all parameters together.
    Example:
        simulations:
            params:
                param1: [value1, value2, ...]
                param2: [value1, value2, ...]
    Note: 'params' should be a DICT of LISTS in this case.
    """)

    logger.error("""
    No combination mode: Each simulation has a defined parameter set.
    Example:
        simulations:
            params:
                - param1: unique_value
                  param2: unique_value
    Note: 'params' should be a LIST of DICTS in this case.
    """)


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
