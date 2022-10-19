#!/usr/bin/env python3

import pandas as pd
import os


def shift(file: str,
          y: int,
          output: str):

    df = pd.read_table(file, header=0, sep="\t")
    for i in range(len(df)):
        df.iloc[i, 1] += y
        df.iloc[i, 2] += y

    if not os.path.exists(output):
        os.makedirs(output)

    file2save = file.split("/")
    file2save = output + str((file2save[-1]).split(".")[0]) + ".csv"

    df.to_csv(file2save, index=False)


if __name__ == '__main__':
    print("\n\n --- DONE --- \n")
