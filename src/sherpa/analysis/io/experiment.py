"""Read a measured curve (DLC, DLE)."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd


def read_exp_curve(path: Union[str, Path], *, sem: bool = False) -> pd.DataFrame:
    """Read one WT DLC/DLE curve (time_hour / time_frac / mean / sd [/ n]) as a DataFrame.

    The files always ship the replicate SD. With `sem=True` the `sd` column is replaced in place
    by the SEM, sd / sqrt(n), so every downstream consumer (chi^2 sigma, error bars) reads the
    error it should use from the same column. The conversion is per row and only where it is
    defined: a row whose `n` is missing, NaN or <= 1 keeps its SD (a single replicate has no
    SEM, and an unknown n cannot be divided by). A file without an `n` column is left as SD.

    The untouched SD is kept as `sd_raw`; `df.attrs["error_bar"]` says what `sd` now holds
    ("sem", "sd", or "mixed" when only some rows could be converted) and
    `df.attrs["n_sem_rows"]` how many rows were converted.
    """
    df = pd.read_csv(path, sep="\t")
    if "sd" not in df.columns:
        raise ValueError(f"WT curve {path}: missing column 'sd'")
    df["sd"] = pd.to_numeric(df["sd"], errors="coerce")
    df["sd_raw"] = df["sd"]
    if "n" in df.columns:
        df["n"] = pd.to_numeric(df["n"], errors="coerce")

    converted = np.zeros(len(df), dtype=bool)
    if sem and "n" in df.columns:
        n = df["n"].to_numpy(dtype=float)
        converted = np.isfinite(n) & (n > 1)
        df.loc[converted, "sd"] = df.loc[converted, "sd"] / np.sqrt(n[converted])

    k = int(converted.sum())
    df.attrs["n_sem_rows"] = k
    df.attrs["error_bar"] = "sd" if k == 0 else ("sem" if k == len(df) else "mixed")
    return df
