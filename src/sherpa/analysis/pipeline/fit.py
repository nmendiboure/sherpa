"""fit/: the distance of each simulation to each experiment, taken one by one."""


import numpy as np
import pandas as pd

from sherpa.analysis.io.loader import SimulationData
from sherpa.analysis.io.mapreduce import reduce_simulations
from sherpa.analysis.observables import score_file
from sherpa.analysis.pipeline.score import weight_table
from sherpa.analysis.pipeline.scorer import Scorer
from sherpa.analysis.pipeline.sensitivity import fit_sensitivity
from sherpa.analysis.pipeline.stage import Stage, StageResult


def _score(sim: SimulationData, _params: dict, context: dict) -> list[dict]:
    """The scores of one simulation, one row per donor. Called in a worker."""
    scorer: Scorer = context["scorer"]
    fourc = {}
    for o in scorer.profiles:
        shares, intra = scorer.shares(sim, o) or (None, np.nan)
        fourc |= {f"d_{o}": np.inf if shares is None else scorer.score(o, shares), f"intra_{o}": intra}
    return [{"donor": donor,
             **{f"d_{o}": scorer.score(o, scorer.smoothed(o, scorer.raw(sim, o, donor))) for o in scorer.curves},
             **fourc} for donor in context["donors"]]


class FitStage(Stage):
    """Writes, per donor:

      <observable>_scores     the score of each simulation, best first, and its parameters
      fit_sensitivity         which parameters move each score, and which way

    and scoring_weights, what each measured point of a curve weighs."""
    name = "fit"

    def produces(self, ctx) -> list[str]:
        files = [score_file(o, d) for d in ctx.donors for o in ctx.scorer.observables]
        return [f"fit/{f}" for f in dict.fromkeys(files)]

    def run(self, ctx) -> StageResult:
        folder, scorer = ctx.stage_dir(self.name), ctx.scorer
        if scorer.curves:
            pd.concat([weight_table(exp, scorer.sigma[o], ctx.cfg.accept_quantile).assign(channel=o)
                       for o, exp in scorer.curves.items()]
                      ).to_csv(folder / "scoring_weights.tsv", sep="\t", index=False, float_format="%.6g")
        scores, n_failed = reduce_simulations(
            _score, ctx.batch, donors=ctx.donors, what=scorer.fields,
            context={"scorer": scorer, "donors": ctx.donors}, n_workers=ctx.cfg.n_workers, step=self.name)
        scores = scores.merge(ctx.params[["uid", *ctx.changing]], on="uid", how="left")

        for donor, table in scores.groupby("donor"):
            for o in scorer.observables:
                intra = [f"intra_{o}"] if o in scorer.profiles else []
                table.sort_values(f"d_{o}")[["uid", f"d_{o}", *intra, *ctx.changing]].to_csv(
                    folder / score_file(o, donor), sep="\t", index=False)
            fit_sensitivity(table, ctx.changing, [f"d_{o}" for o in scorer.observables], ctx.cfg,
                            seed=ctx.cfg.stage_seed(self.name)
                            ).to_csv(folder / f"fit_sensitivity_{donor}.tsv", sep="\t", index=False)
        first = scores[scores["donor"] == ctx.donors[0]]
        best = {o: float(first[f"d_{o}"].min()) for o in scorer.observables}
        shown = ", ".join(f"{o} {v:.3f}" for o, v in best.items())
        return StageResult(f"{len(first)} simulations · best chi2: {shown}",
                           {**{f"best_{o}": v for o, v in best.items()}, "n_dropped": n_failed})
