# TODO : this is a temporary file, remove it when the analysis module is complete

import os

import numpy as np
import pandas as pd
import yaml
import genomatch.analysis.interpolate as interpolate
import genomatch.analysis.stats as stats
import genomatch.analysis.plateau as plateau
import genomatch.utils as utils

# experimental point from WT DLC
calibrating_points = {
    "dloop_value_average": [0.01078, 0.005641, 0.004597],
    "dloop_value_sd": [0.004183, 0.002269, 0.002685],
    "dloop_tp_fraction": [0.5, 0.25, 0.75]
}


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
    n_timepoints = params["n_timepoints"]
    xt = np.arange(n_timepoints, dtype=int)
    kern_start, kern_end, kern_step = 1, n_timepoints // 10, 6
    kernel_sizes = list(np.linspace(kern_start, kern_end, kern_step, dtype=int))

    variable_params = utils.get_variable_params_from_dict(params)
    fixed_params = utils.get_fixed_params_from_dict(params)
    variable_params_keys = list(variable_params.keys()) if variable_params else []
    fixed_params_keys = list(fixed_params.keys()) if fixed_params else []

    filament_data = stats.get_filament_info(data_yaml)
    filament_name = filament_data["name"]
    donors_data = stats.get_donors_info(data_yaml)

    for simu in avail_uids:
        simu_dir = os.path.join(batch, str(simu))
        record_dir = os.path.join(simu_dir, "records")
        aggr_npz_path = os.path.join(record_dir, f"{filament_name}_aggregated.npz")
        # Get the best fit for each donor
        for i_donor in range(len(donors_data)):
            best_fit = interpolate.find_best_fit(aggr_npz_path, i_donor, kernel_sizes=kernel_sizes, plot=True)
            if best_fit["name"] == "gauss":
                # Get the fitted points
                fitted_points = interpolate.func_gauss(xt, *best_fit["params"])
            if best_fit["name"] == "exp":
                # Get the fitted points
                fitted_points = interpolate.func_exp(xt, *best_fit["params"])
            if best_fit["name"] == "3rd_degree":
                # Get the fitted points
                fitted_points = interpolate.func_3rd_degree(xt, *best_fit["params"])
            if best_fit["name"] == "2nd_degree":
                # Get the fitted points
                fitted_points = interpolate.func_2nd_degree(xt, *best_fit["params"])

            print(f"Best fit for donor {i_donor}: {best_fit}")



if __name__ == '__main__':
    batch_dir = "/home/adminico/Documents/projects-data/genomatch/IFB/2025-05-13-10-07-32"
    yml = batch_dir + "/Lys2-X.yaml"

    main(batch_dir, yml)
