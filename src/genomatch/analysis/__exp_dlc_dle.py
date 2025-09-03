import pandas as pd

######################
# DLC experiment data
######################

df_exp_dlc_1 = pd.DataFrame({
    "time_hour": [1, 2, 4, 6, 8],
    "time_frac": [0.125, 0.25, 0.5, 0.75, 1],
    "mean": [0.001305, 0.005641, 0.01078, 0.004597, 0.001573],
    "sd": [0.0009829, 0.002269, 0.004183, 0.002685, 0.0005268],
})

df_exp_dlc_1.to_csv("/home/adminico/Documents/projects-src/genomatch/test_data/dlc/dlc_1.tsv", index=False, sep="\t")

df_exp_dlc_2 = pd.DataFrame({
    "time_hour": [2, 3, 4, 6],
    "time_frac": [0.25, 0.375, 0.5, 0.75],
    "mean": [0.0045334, 0.0063874, 0.005572, 0.002889],
    "sd": [0.001061, 0.0012735, 0.001736, 0.00073327],
})

df_exp_dlc_2.to_csv("/home/adminico/Documents/projects-src/genomatch/test_data/dlc/dlc_2.tsv", index=False , sep="\t")


df_exp_dlc_3 = pd.DataFrame({
    "time_hour": [1, 2, 4, 6, 8],
    "time_frac": [0.125, 0.25, 0.5, 0.75, 1],
    "mean": [0.001305, 0.005641, 0.01078, 0.004597, 0.001573],
    "sd": [0.0009829, 0.001665, 0.002959, 0.001709, 0.0005268],
})

df_exp_dlc_3.to_csv("/home/adminico/Documents/projects-src/genomatch/test_data/dlc/dlc_3.tsv", index=False, sep="\t")


df_exp_dlc_4 = pd.DataFrame({
    "time_hour": [1, 2, 4, 6, 8],
    "time_frac": [0.125, 0.25, 0.5, 0.75, 1],
    "mean": [0.001305, 0.005641, 0.01078, 0.004597, 0.001573],
    "sd": [0.001716, 0.001716, 0.001716, 0.001716, 0.001716],
})

df_exp_dlc_4.to_csv("/home/adminico/Documents/projects-src/genomatch/test_data/dlc/dlc_4.tsv", index=False , sep="\t")


######################
# DLE experiment data
######################

df_exp_dle_1 = pd.DataFrame({
    "time_hour": [1, 2, 4, 6, 8],
    "time_frac": [0.125, 0.25, 0.5, 0.75, 1],
    "mean": [0.0025, 0.0313, 0.2615, 0.8222, 0.9271],
    "sd": [0.0001414, 0.014483, 0.10054, 0.29727, 0.28958],
})

df_exp_dle_1.to_csv("/home/adminico/Documents/projects-src/genomatch/test_data/dle/dle_1.tsv", index=False , sep="\t")


df_exp_dle_2 = pd.DataFrame({
    "time_hour": [1, 2, 4, 6, 8],
    "time_frac": [0.125, 0.25, 0.5, 0.75, 1],
    "mean": [0.0025, 0.0313, 0.2615, 0.8222, 0.9271],
    "sd": [0.08275, 0.08275, 0.08275, 0.08275, 0.08275],
})

df_exp_dle_2.to_csv("/home/adminico/Documents/projects-src/genomatch/test_data/dle/dle_2.tsv", index=False , sep="\t")


