import os
import numpy as np
import pandas as pd
import yaml

def get_filament_info(yaml_data) -> dict[str, any]:
    """
    Returns the filament information from the YAML data.
    """
    filament_name = yaml_data["filament"]["name"]
    filament_length = len(yaml_data["filament"]["sequence"])
    filament_pos = yaml_data["filament"]["dsb_pos"]
    
    return {
        "name": filament_name, "size"  : filament_length, "pos": filament_pos
    }
    
def get_donors_info(yaml_data, dsb_chr: int = 5) -> dict[int, dict[str, any]]:
    """
    Returns the donor information from the YAML data.
    """
    
    donors = yaml_data["donors"]
    donors_info = {}
    
    for iid, donor in enumerate(donors):
        donor_name = donor["name"]
        donor_chr = donor["chr"]
        donor_start = donor["start"]
        donor_end = donor["end"]
        donor_strand = donor["strand"]
        if donor_chr == dsb_chr:
            donor_type = "intra"
        else:
            donor_type = "inter"
        
        donor_info = {
            "name": donor_name,
            "chr": donor_chr,
            "start": donor_start,
            "end": donor_end,
            "strand": donor_strand,
            "type": donor_type
        }
        donors_info[iid] = donor_info

    return donors_info


def get_stats_columns(donors: dict) -> list[str]:
    columns = [
            "uid",
            "n_mh_associations",
            "n_mh_dissociations",
            "n_dloops_formations",
            "n_dloops_disruptions",
            "n_attempts",
            "first_dloop_time",
            "dloops_size"
            "n_mobility",
            "n_contacts_cis",
            "n_contacts_trans",
            "n_time_spent_cis",
            "n_time_spent_trans",
            "recomb_time",
            "recomb_rate",
            "recomb_intra_rate",
            "recomb_inter_rate",
            "recomb_homologous_rate",
            "recomb_heterologous_rate",
            ""
        ]

    for donor in donors:
        columns.append(f"{donor}_contacts")
        columns.append(f"{donor}_dloops")
        columns.append(f"{donor}_recomb_rate")
        columns.append(f"{donor}_plateau_level")
        columns.append(f"{donor}_plateau_duration")
        columns.append(f"{donor}_plateau_threshold")
        columns.append(f"{donor}_plateau_smoothing")
        columns.append(f"{donor}_plateau_start")
        columns.append(f"{donor}_plateau_end")

    return columns


def get_stats(simulation_path: str, yaml_data, filament: dict, donors: dict) -> pd.DataFrame:
    """
    Returns a DataFrame with the outputs of the simulation.
    """
    
    columns = get_stats_columns(donors)

    uid: int = int(simulation_path.split("/")[-1])
    records_dir = os.path.join(simulation_path, "records")
    stats_path = os.path.join(records_dir, f"{filament['name']}_stats.tsv")
    npz_path = os.path.join(records_dir, f"{filament['name']}_aggregated.npz")
    
    params = yaml_data["parameters"]
    n_cells = params["n_cells"]

    npz_aggr = np.load(npz_path)
    dlc_array = npz_aggr["aggr_dlc"][0]
    bins_contacts = npz_aggr["bins_contacts"][0]

    df_stats = pd.read_csv(stats_path, sep="\t", index_col=0, header=0)

    # all the simulation are not lasting the same time
    # We need to normalize the time of the simulation for some attribute
    # to be able to compare them
    T: int = params["n_timepoints"]
    n_timepoints = df_stats.loc['recomb_t', :]
    n_timepoints = n_timepoints.fillna(T).astype(int)
    t_normfactor = n_timepoints / T

    cell_succeed_dloops = np.where(df_stats.loc["n_dloops", :].astype(int) > 0)[0]
    cell_succeed_recomb = np.where(df_stats.loc["recomb_t", :].fillna(0).astype(int) > 0)[0]

    # Getting the attr from the stats file
    # We need to normalize the time of the simulation for some attribute
    n_mh_associations = df_stats.loc["n_kon", :].astype(int) * t_normfactor
    n_mh_dissociations = df_stats.loc["n_koff1", :].astype(int) * t_normfactor
    n_dloops_formations = df_stats.loc["n_dloops", :].astype(int) * t_normfactor
    n_attemps = df_stats.loc["n_attempts", :].astype(int) * t_normfactor
    n_dloops_disruptions = df_stats.loc["n_koff2"].iloc[cell_succeed_dloops].astype(int) * t_normfactor
    n_mobility = df_stats.loc["n_moves", :].astype(int) * t_normfactor

    dloops_formation_rate = len(cell_succeed_dloops) / n_cells
    
    dloops_sizes = df_stats.loc["avg_dloop_size", :].iloc[cell_succeed_dloops].astype(int)
    hm_dloops_sizes = df_stats.loc["avg_homologous_dloop_size", :].iloc[cell_succeed_dloops].fillna(0).astype(int)
    ht_dloops_sizes = df_stats.loc["avg_heterologous_dloop_size", :].iloc[cell_succeed_dloops].fillna(0).astype(int)

    time_1st_dloop = df_stats.loc["t_1st_dloop", :].iloc[cell_succeed_dloops].astype(int)
    time_1st_homologous_dloop = df_stats.loc["t_1st_homologous_dloop", :].iloc[cell_succeed_dloops].fillna(0).astype(int)
    time_1st_heterologous_dloop = df_stats.loc["t_1st_heterologous_dloop", :].iloc[cell_succeed_dloops].fillna(0).astype(int)

    recomb_time = df_stats.loc["recomb_t", :].iloc[cell_succeed_recomb].astype(int)
    n_recomb = len(cell_succeed_recomb)
    recomb_rate = n_recomb / n_cells



if __name__ == "__main__":
    # Load your data
    simu_dir = "/home/adminico/Documents/projects-data/genomatch/outputs/2025-04-10-13-04-51/321324137"
    uid = simu_dir.split("/")[-1]
    yaml_path = os.path.join(simu_dir, f"{uid}.yaml")
    with open(yaml_path, "r", encoding="utf-8") as f:
        yaml_data = yaml.load(f, Loader=yaml.FullLoader)
        
    filament_data = get_filament_info(yaml_data)
    donors_data = get_donors_info(yaml_data, filament_data["pos"].split(":")[0])
    get_stats(simu_dir, yaml_data, filament_data, donors_data)
    