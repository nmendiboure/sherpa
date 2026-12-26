"""Read the measured data: the DLC and DLE curves, the 4C profiles."""

import numpy as np
import pandas as pd


def read_curve(path, *, sem: bool = False) -> pd.DataFrame:
    """A DLC or DLE curve: time_hour (optional), time_frac, mean, sd, n (optional).

    With `sem`, the sd of each point measured more than once becomes its standard error, sd / sqrt(n);
    a point without n keeps its sd. attrs["error_bar"] tells which it is: sd, sem or mixed."""
    curve = pd.read_csv(path, sep="\t")
    missing = {"time_frac", "mean", "sd"} - set(curve.columns)
    if missing:
        raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
    curve["sd"] = pd.to_numeric(curve["sd"], errors="coerce")
    _check_curve(curve, path)

    n = pd.to_numeric(curve.get("n", pd.Series(np.nan, curve.index)), errors="coerce")
    repeated = (n > 1) & sem
    curve.loc[repeated, "sd"] /= np.sqrt(n[repeated])
    curve.attrs["error_bar"] = "sem" if repeated.all() else "mixed" if repeated.any() else "sd"
    return curve


def _check_curve(curve: pd.DataFrame, path) -> None:
    t, mean, sd = (curve[c].to_numpy(dtype=float) for c in ("time_frac", "mean", "sd"))
    if not (sd > 0).any() or (sd < 0).any():
        raise ValueError(f"{path}: sd must be >= 0, with one above 0 at least")
    if (t < 0).any() or (t > 1).any() or (np.diff(t) <= 0).any():
        raise ValueError(f"{path}: time_frac must increase, between 0 and 1")
    if (mean < 0).any():
        raise ValueError(f"{path}: mean must be >= 0")


def check_duration(curve: pd.DataFrame, path, n_hours: float) -> None:
    """time_frac is the fraction of the simulation at which each point is compared: it must be
    time_hour over the simulated duration."""
    if "time_hour" not in curve.columns:
        return
    t = curve[curve["time_frac"] > 0]
    lasts = (t["time_hour"] / t["time_frac"]).to_numpy(dtype=float)
    if not np.allclose(lasts, n_hours, rtol=1e-3):
        raise ValueError(f"{path}: its time_frac are fractions of {lasts[-1]:g} h, and the simulations last "
                         f"{n_hours:g} h. Set time_frac to time_hour / {n_hours:g}")


def read_4c(path) -> pd.DataFrame:
    """A 4C profile: chr, chr_bins (bp), ..., and the contacts in its last column."""
    profile = pd.read_csv(path, sep="\t")
    if not {"chr", "chr_bins"} <= set(profile.columns) or profile.shape[1] < 3:
        raise ValueError(f"{path}: expected the columns chr, chr_bins, ..., and the contacts")
    if profile.iloc[:, -1].sum() <= 0:
        raise ValueError(f"{path}: no contact in its last column")
    return profile
