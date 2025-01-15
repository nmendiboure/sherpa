import pandas as pd
import numpy as np
import os

def main(path: str) -> None:
    simus_dir = sorted([d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d)) and d.isdigit()])

    pass

if __name__ == "__main__":
    main("/mnt/56659411-fe0d-40c1-862a-8e4becb9acd8/data/genomatch/IFB/LYS2-8894809884")
