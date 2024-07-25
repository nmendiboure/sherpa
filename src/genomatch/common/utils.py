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


def check_simulation_mode(params: list[any], mode: str) -> None:
    """
    Check the simulation mode configuration in the configuration file.

    Parameters:
    ----------

    Returns:
    -------
        None
    """

    # Log the initial check process
    logger.info("Checking simulation mode configuration")

    if not isinstance(params, list):
        logger.error("Invalid configuration. 'params' should be a list.")
        sys.exit(-1)

    if len(params) == 0:
        logger.error("Invalid configuration. 'params' list is empty.")
        sys.exit(-1)

    if mode == 'combinatorial':
        if len(params) > 1:
            logger.error("Invalid configuration. "
                         "Combination mode should have only one parameter set.")
            sys.exit(-1)
        params_one = params[0]
        if not all(isinstance(v, list) for k, v in params_one.items()):
            logger.error("Invalid configuration. "
                         "Combination mode should have a dictionary of key: list parameters.")
            sys.exit(-1)
        return

    if mode == 'individual':
        for p in params:
            if not isinstance(p, dict):
                logger.error("Invalid configuration. "
                             "Individual mode should have a list of dictionaries.")
                sys.exit(-1)

            if not all(isinstance(v, (int, float, bool, str)) for k, v in p.items()):
                logger.error("Invalid configuration. "
                             "Individual mode should have a dictionary of key: one single parameter.")
                sys.exit(-1)
        return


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
