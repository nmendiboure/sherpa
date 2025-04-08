import os
import genomatch.analysis.stats as stats
import pandas as pd

import yaml


def get_fixed_params(params: dict[str, int|float]) -> dict[str, int|float]:
    """
    Returns a dictionary with fixed parameters.
    """
    fixed_params = {k: v for k, v in params.items() if not isinstance(v, list)}
    return fixed_params

def get_variable_params(params: dict[str, int|float]) -> dict[str, list[int|float]]:
    """
    Returns a dictionary with variable parameters.
    """
    variable_params = {k: v for k, v in params.items() if isinstance(v, list)}
    return variable_params


def main(batch: str, yaml_path):
    parameters_space_path = os.path.join(batch, "parameters-space.tsv")
    df = pd.read_csv(parameters_space_path, sep="\t")
    all_files = os.listdir(batch)
    all_uids = df["uid"].tolist()
    avail_uids = [int(name) for name in all_files if os.path.isdir(os.path.join(batch, name))]
    missing_uids = set(all_uids) - set(avail_uids)

    n_simu = len(all_uids)
    n_avail = len(avail_uids)
    n_missing = len(missing_uids)

    with open(yaml_path, "r", encoding="utf-8") as f:
        data_yaml = yaml.load(f, Loader=yaml.FullLoader)
    
    params = data_yaml["parameters"]
    variable_params = get_variable_params(params)
    fixed_params = get_fixed_params(params)
    variable_params_keys = list(variable_params.keys()) if variable_params else []
    fixed_params_keys = list(fixed_params.keys()) if fixed_params else []

    filament_data = stats.get_filament_info(data_yaml)
    donors_data = stats.get_donors_info(data_yaml)
    

    
if __name__ == '__main__':
    batch_dir = "/home/adminico/Documents/projects-data/genomatch/outputs/top-tier-280325/2025-04-04-11-44-17"
    yml = batch_dir + "/Lys2-S.yaml"
    
    main(batch_dir, yml)

