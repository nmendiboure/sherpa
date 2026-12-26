"""jointfit/: the parameter sets that the experiments accept, one by one and together."""


import numpy as np
import pandas as pd

from sherpa.analysis.observables import combinations, score_file, threshold
from sherpa.analysis.pipeline.screen import level_screen
from sherpa.analysis.pipeline.stage import Stage, StageResult


def add_acceptance(table: pd.DataFrame, thresholds: dict[str, float], n_measures: dict[str, int],
                   groups: dict[str, list[str]], quantile: float) -> dict[str, float]:
    """Add to a table of scores (d_<observable>) what is accepted:

      in_<observable>     its score is below its threshold
      in_each_<group>     so is the score of each observable of the group: the strict reading
      d_joint_<group>     the sum of their scores
      in_joint_<group>    that sum is below the threshold of the sum: they compensate each other

    Returns the thresholds of the sums. They suppose independent experiments: the 4C at 2 h and at 4 h
    are not quite, so in_joint is lenient there."""
    for o, limit in thresholds.items():
        table[f"in_{o}"] = table[f"d_{o}"] <= limit
    joint = {name: threshold(sum(n_measures[o] for o in group), quantile) for name, group in groups.items()}
    for name, group in groups.items():
        table[f"d_joint_{name}"] = table[[f"d_{o}" for o in group]].sum(axis=1)
        table[f"in_each_{name}"] = table[[f"in_{o}" for o in group]].all(axis=1)
        table[f"in_joint_{name}"] = table[f"d_joint_{name}"] <= joint[name]
    return joint


def count_accepted(table: pd.DataFrame, observables, groups) -> dict[str, int]:
    """{dlc: ..., each_dlc+dle: ..., joint_dlc+dle: ...}"""
    names = [*observables, *(f"{kind}_{g}" for g in groups for kind in ("each", "joint"))]
    return {name: int(table[f"in_{name}"].sum()) for name in names}


def pareto_front(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """True for the sets that no other one beats on both scores."""
    front, lowest = np.zeros(len(a), dtype=bool), np.inf
    for i in np.lexsort((b, a)):
        if b[i] < lowest - 1e-12:
            front[i], lowest = True, b[i]
    return front


class JointFitStage(Stage):
    """Writes, per donor:

      pareto           every score, what is accepted (add_acceptance) and the parameters
      level_profile    the acceptance rate of each value of each parameter (screen.py)
      param_screen     the values of each parameter to keep in the next scan"""
    name = "jointfit"

    def requires(self, ctx) -> list[str]:
        return [f"fit/{score_file(o, d)}" for d in ctx.donors for o in ctx.scorer.observables]

    def produces(self, ctx) -> list[str]:
        names = ["pareto", "level_profile", "param_screen"] if ctx.changing else ["pareto"]
        return [f"jointfit/{name}_{d}.tsv" for d in ctx.donors for name in names]

    def run(self, ctx) -> StageResult:
        folder, observables = ctx.stage_dir(self.name), ctx.scorer.observables
        quantile, n_measures = ctx.cfg.accept_quantile, ctx.scorer.n_measures
        thresholds = {o: threshold(n_measures[o], quantile) for o in observables}
        groups = combinations(observables)
        metrics = {**{f"accept_{o}": v for o, v in thresholds.items()},     # compare and combine read these
                   **{f"dof_{o}": n for o, n in n_measures.items()}}
        summary = []
        for donor in ctx.donors:
            table = self._scores(ctx, donor)
            if {"dlc", "dle"} <= set(observables):
                table["is_pareto"] = pareto_front(table["d_dlc"].to_numpy(), table["d_dle"].to_numpy())
            joint = add_acceptance(table, thresholds, n_measures, groups, quantile)
            counts = count_accepted(table, observables, groups)
            table = table.merge(ctx.params[["uid", *ctx.changing]], on="uid", how="left")
            table.to_csv(folder / f"pareto_{donor}.tsv", sep="\t", index=False)
            metrics |= {f"accept_joint_{g}": v for g, v in joint.items()}
            metrics |= {f"n_accept_{name}_{donor}": n for name, n in counts.items()}
            summary.append(f"{donor}: " + " · ".join(f"{name} {n}" for name, n in counts.items()))
            if ctx.changing:
                profile, verdicts = level_screen(table, ctx.changing, observables, ctx.cfg)
                profile.to_csv(folder / f"level_profile_{donor}.tsv", sep="\t", index=False)
                verdicts.to_csv(folder / f"param_screen_{donor}.tsv", sep="\t", index=False)
        return StageResult("accepted, " + " | ".join(summary), metrics)

    @staticmethod
    def _scores(ctx, donor: str) -> pd.DataFrame:
        """One row per simulation, one column d_<observable> each."""
        first, *others = [ctx.read_table(f"fit/{score_file(o, donor)}")[["uid", f"d_{o}"]]
                          for o in ctx.scorer.observables]
        for scores in others:
            first = first.merge(scores, on="uid")
        return first
