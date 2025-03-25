import os

import pandas as pd

import yaml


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
    variable_params: dict[str, list[int|float]] = {k: v for k, v in params.items() if isinstance(v, list)}
    variable_params_keys = list(variable_params.keys()) if variable_params else []

    fixed_params: dict[str, int|float] = {k: v for k, v in params.items() if not isinstance(v, list)}
    fixed_params_keys = list(fixed_params.keys()) if fixed_params else []
    

    pass
    




if __name__ == '__main__':
    batch_dir = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-03-11-12-44-43--LYS2"
    yml = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-03-11-12-44-43--LYS2/Lys2-X.yaml"

    main(batch_dir, yml)

