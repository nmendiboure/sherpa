"""What to keep for the next scan: how often each value of each parameter is accepted.

Each parameter is read twice: over the whole design (pass `prior`), then among the simulations that hold
the values kept for the other parameters (pass `kept`), since the best values of a parameter may depend
on another one. Nothing else reads these tables: they help to write the next yaml.
"""

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal

from sherpa.analysis.observables import combinations
from sherpa.smoothing import smooth


def level_screen(table: pd.DataFrame, params: Sequence[str], observables: list[str], cfg
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(level_profile, param_screen). `table`: that of jointfit.

    rank_all is the mean rank of a simulation over the observables, from 0 (best) to 1. It sees what an
    acceptance rate misses when nearly everything is accepted."""
    table = table.assign(rank_all=table[[f"d_{o}" for o in observables]].rank(pct=True).mean(axis=1))
    groups = combinations(observables)
    accepted = f"in_each_{list(groups)[-1]}" if groups else f"in_{observables[0]}"      # the strictest

    profiles, verdicts, first = [], [], {}
    for name in ("prior", "kept"):
        strongest = _strongest(first, cfg.screen_cond_top_k)
        for p in params:
            others = {q: first[q] for q in strongest if q != p}
            sims = _within(table, others)
            row = {"pass": name, "param": p, "screen_on": accepted, "cond_on": "+".join(others) or "-"}
            if sims.empty:          # no simulation holds the values kept of all the others
                verdicts.append(row | {"n_levels": 0, "n_sims_min": 0, "keep_lo": first[p]["keep_lo"],
                                       "keep_hi": first[p]["keep_hi"], "n_keep": 0, "flag": "empty_cond"})
                continue
            verdict = _verdict(sims, p, accepted, cfg)
            verdicts.append(row | verdict)
            profiles.append(_profile(sims, p).assign(**{"pass": name, "param": p, "cond_on": row["cond_on"]}))
            if name == "prior":
                first[p] = verdict
    front = ["pass", "param", "cond_on"]
    profile = pd.concat(profiles, ignore_index=True)
    return profile[front + [c for c in profile if c not in front]], pd.DataFrame(verdicts)


def _strongest(verdicts: dict[str, dict], n: int) -> list[str]:
    """The n parameters whose values differ most in acceptance rate."""
    moving = [p for p, v in verdicts.items() if v["flag"] != "flat"]
    return sorted(moving, key=lambda p: verdicts[p]["contrast"], reverse=True)[:n]


def _within(table: pd.DataFrame, kept: dict[str, dict]) -> pd.DataFrame:
    for p, verdict in kept.items():
        table = table[table[p].between(verdict["keep_lo"], verdict["keep_hi"])]
    return table


def _profile(sims: pd.DataFrame, p: str) -> pd.DataFrame:
    """One row per value of the parameter: its simulations, their rank, the share accepted."""
    by_level = sims.groupby(p)
    rates = {f"frac_{c}": by_level[c].mean() for c in sims
             if c.startswith("in_") and not c.startswith("in_joint_")}
    return pd.DataFrame({"n_sims": by_level.size(), "rank_all_med": by_level["rank_all"].median(), **rates}
                        ).rename_axis("level").reset_index()


def _verdict(sims: pd.DataFrame, p: str, accepted: str, cfg) -> dict:
    """The values to keep: those around the best one whose rate stays above cfg.screen_keep_frac of its
    own. And what to do of the parameter (flag):

      too_thin     too few simulations per value to tell
      flat         no value is better than another: it could be fixed
      edge_low     the best value is the lowest tested, a better one may be below; edge_high the same
      tighten      some values can be left out
      keep_all     none can"""
    by_level = sims.groupby(p)
    rate, n_min = by_level[accepted].mean(), int(by_level.size().min())
    levels, smoothed = rate.index.to_numpy(dtype=float), smooth(rate, cfg.screen_smoothing)
    best = int(np.argmax(smoothed))
    low = high = best
    while low > 0 and smoothed[low - 1] >= cfg.screen_keep_frac * smoothed[best]:
        low -= 1
    while high < len(levels) - 1 and smoothed[high + 1] >= cfg.screen_keep_frac * smoothed[best]:
        high += 1

    p_rate, p_rank = _same_rate(sims, p, accepted), _same_rank(by_level)
    if n_min < cfg.screen_min_per_level:
        flag = "too_thin"
    elif not (p_rate < cfg.screen_flat_p or p_rank < cfg.screen_flat_p):
        flag = "flat"
    elif best == 0:
        flag = "edge_low"
    elif best == len(levels) - 1:
        flag = "edge_high"
    else:
        flag = "tighten" if high - low + 1 < len(levels) else "keep_all"
    return {"n_levels": len(levels), "n_sims_min": n_min, "level_best": levels[best],
            "frac_best": rate.max(), "frac_worst": rate.min(),
            "contrast": rate.max() / rate.min() if rate.min() > 0 else np.inf,
            "p_homogeneity": p_rate, "p_rank": p_rank, "keep_lo": levels[low], "keep_hi": levels[high],
            "n_keep": high - low + 1, "flag": flag}


def _same_rate(sims: pd.DataFrame, p: str, accepted: str) -> float:
    """p-value of "every value is accepted as often"; NaN when all or none are."""
    try:
        return float(chi2_contingency(pd.crosstab(sims[p], sims[accepted]))[1])
    except ValueError:
        return np.nan


def _same_rank(by_level) -> float:
    """p-value of "every value ranks the same"; NaN with a single value."""
    try:
        return float(kruskal(*(level["rank_all"].to_numpy() for _, level in by_level)).pvalue)
    except ValueError:
        return np.nan
