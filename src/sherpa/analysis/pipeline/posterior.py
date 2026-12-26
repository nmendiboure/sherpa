"""posterior/: what the accepted parameter sets say of each parameter, and of their combinations."""

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sherpa.analysis.observables import accepted_sets, combinations
from sherpa.analysis.pipeline.stage import Stage, StageResult
from sherpa.analysis.scale import UnitScale

COLUMNS = ["param", "prior_levels", "n_accept", "post_mode", "post_median", "post_q10", "post_q90",
           "prior_q10", "prior_median", "prior_q90", "norm_entropy", "null_q05", "null_med", "z",
           "constrained", "concordance"]
PINNED_Z = -3.0         # a parameter is constrained when its entropy is that far below chance


# ---------------------------------------------------------------------
# Each parameter alone: entropy
# ---------------------------------------------------------------------
def _entropy(values: np.ndarray, n_levels: int) -> float:
    """Shannon entropy over log(n_levels): 1 = every value as frequent, 0 = always the same."""
    p = pd.Series(values).value_counts(normalize=True)
    return float(-(p * np.log(p)).sum() / np.log(n_levels))


def entropy_table(accepted: pd.DataFrame, design: pd.DataFrame, params: Sequence[str], *, n_null: int,
                  seed: int) -> pd.DataFrame:
    """For each parameter: its accepted values, and whether they are less spread than chance.

    The entropy of a small sample is low even when it is random. It is therefore compared to that of
    as many sets drawn at random from the design, n_null times: z = (entropy - their mean) / their sd."""
    rng = np.random.default_rng(seed)
    rows, n = [], len(accepted)
    for p in params:
        tested, kept = design[p].to_numpy(dtype=float), accepted[p].to_numpy(dtype=float)
        n_levels = len(np.unique(tested))
        entropy = _entropy(kept, n_levels)
        null = np.array([_entropy(rng.choice(tested, size=n, replace=False), n_levels) for _ in range(n_null)])
        z = (entropy - null.mean()) / null.std() if null.std() > 1e-12 else np.nan
        post, prior = np.quantile(kept, [0.1, 0.5, 0.9]), np.quantile(tested, [0.1, 0.5, 0.9])
        rows.append({"param": p, "prior_levels": n_levels, "n_accept": n,
                     "post_mode": float(pd.Series(kept).value_counts().idxmax()),
                     "post_median": post[1], "post_q10": post[0], "post_q90": post[2],
                     "prior_q10": prior[0], "prior_median": prior[1], "prior_q90": prior[2],
                     "norm_entropy": entropy, "null_q05": np.quantile(null, 0.05),
                     "null_med": np.median(null), "z": z, "constrained": bool(z <= PINNED_Z)})
    return pd.DataFrame(rows).sort_values("z").reset_index(drop=True)


# ---------------------------------------------------------------------
# The parameters together: principal directions
# ---------------------------------------------------------------------
def _directions(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(variances, directions as columns) of a cloud of sets, the most constrained first. A direction has no
    sign: its largest weight is taken positive."""
    variances, vectors = np.linalg.eigh(np.cov(Z, rowvar=False))
    largest = vectors[np.abs(vectors).argmax(axis=0), np.arange(len(vectors))]
    return np.clip(variances, 0.0, None), vectors * np.where(largest < 0, -1.0, 1.0)


def principal_directions(accepted: pd.DataFrame, design: pd.DataFrame, params: Sequence[str],
                         scale: UnitScale, *, seed: int, n_boot: int = 300) -> dict | None:
    """PCA of the accepted sets, each parameter on [0, 1]: a combination of parameters can be constrained
    when each of them looks free. None with too few sets (fewer than parameters + 2).

      eigenvalues, vectors    variance along each direction, and the directions (columns)
      eig_lo, eig_hi          their 90 % bootstrap interval
      prior_var               variance of the whole design along the same directions
      scores                  the accepted sets in these axes
      stability               median |cos| between a direction and its bootstrap copies
      identified              is it more stable than two directions taken at random? If not, its
                              parameters mean nothing: the variances of two directions are too close"""
    Z = scale.matrix(accepted, params)
    n, d = Z.shape
    if n < d + 2:
        return None
    variances, vectors = _directions(Z)
    rng = np.random.default_rng(seed)
    boot, cos = np.empty((n_boot, d)), np.empty((n_boot, d))
    for k in range(n_boot):
        boot[k], other = _directions(Z[rng.integers(0, n, size=n)])
        cos[k] = np.abs(np.sum(vectors * other, axis=0))
    prior = np.cov(scale.matrix(design, params), rowvar=False)
    return {"params": list(params), "eigenvalues": variances, "vectors": vectors,
            "eig_lo": np.percentile(boot, 5, axis=0), "eig_hi": np.percentile(boot, 95, axis=0),
            "prior_var": np.sum((prior @ vectors) * vectors, axis=0),
            "scores": (Z - Z.mean(axis=0)) @ vectors,
            "stability": np.median(cos, axis=0),
            "identified": np.percentile(cos, 5, axis=0) > random_cos(d)}


def random_cos(d: int) -> float:
    """Mean |cos| between two directions taken at random among d parameters."""
    return float(np.sqrt(2.0 / (np.pi * d)))


def _concordance(entropies: pd.DataFrame, directions: dict | None) -> float | None:
    """Do the two readings agree? Spearman correlation, over the parameters, between their entropy and
    the freedom the PCA leaves them."""
    if directions is None or len(directions["params"]) < 3:
        return None
    w = directions["eigenvalues"]
    freedom = pd.Series(directions["vectors"] ** 2 @ (w / max(w.max(), 1e-12)), index=directions["params"])
    if entropies["norm_entropy"].nunique() < 2:         # every set is accepted
        return None
    return float(spearmanr(entropies["norm_entropy"], freedom[entropies["param"]])[0])


# ---------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------
def write_posterior(path, accepted: pd.DataFrame, design: pd.DataFrame, params: Sequence[str],
                    scale: UnitScale, cfg, *, seed: int) -> pd.DataFrame | None:
    """The posterior of one group of accepted sets. With fewer than cfg.min_accept_entropy sets it would
    describe the draw, not the data: the table is left empty, and None returned."""
    if len(accepted) < cfg.min_accept_entropy:
        pd.DataFrame(columns=COLUMNS).to_csv(path, sep="\t", index=False)
        return None
    table = entropy_table(accepted, design, params, n_null=cfg.n_entropy_null, seed=seed)
    table["concordance"] = _concordance(table, principal_directions(accepted, design, params, scale, seed=seed))
    table.to_csv(path, sep="\t", index=False)
    return table


class PosteriorStage(Stage):
    """One posterior per group of accepted sets: those of each observable, then those of several together
    (observables.combinations)."""
    name = "posterior"

    def requires(self, ctx) -> list[str]:
        return [f"jointfit/pareto_{d}.tsv" for d in ctx.donors]

    def produces(self, ctx) -> list[str]:
        names = [*ctx.scorer.observables, *combinations(ctx.scorer.observables)]
        return [f"posterior/posterior_{name}_{d}.tsv" for d in ctx.donors for name in names]

    def run(self, ctx) -> StageResult:
        if not ctx.changing:
            raise ValueError("no parameter varies in this batch: no posterior")
        folder, seed = ctx.stage_dir(self.name), ctx.cfg.stage_seed(self.name)
        counts = {}
        for donor in ctx.donors:
            posteriors = {}
            for name, accepted in accepted_sets(ctx.read_table(f"jointfit/pareto_{donor}.tsv")).items():
                posteriors[name] = write_posterior(folder / f"posterior_{name}_{donor}.tsv", accepted, ctx.params,
                                                   ctx.changing, ctx.scale, ctx.cfg, seed=seed)
                counts[f"{name}_{donor}"] = len(accepted)
            if posteriors.get("dlc") is not None and posteriors.get("dle") is not None:
                preference_table(posteriors, ctx.scale).to_csv(
                    folder / f"preference_dlc_vs_dle_{donor}.tsv", sep="\t", index=False)
        return StageResult("accepted: " + " · ".join(f"{k} {n}" for k, n in counts.items()),
                           {f"n_accept_{k}": n for k, n in counts.items()})


def preference_table(posteriors: dict[str, pd.DataFrame], scale: UnitScale) -> pd.DataFrame:
    """The median accepted value of each parameter by the DLC alone and by the DLE alone."""
    dlc, dle = (posteriors[t].set_index("param")["post_median"] for t in ("dlc", "dle"))
    rows = [{"param": p, "dlc_pos": float(scale(p, dlc[p])), "dle_pos": float(scale(p, dle[p])),
             "dlc_val": dlc[p], "dle_val": dle[p]} for p in scale.lo]
    table = pd.DataFrame(rows)
    table["gap"] = (table["dlc_pos"] - table["dle_pos"]).abs()
    return table.sort_values("gap", ascending=False, kind="stable")
