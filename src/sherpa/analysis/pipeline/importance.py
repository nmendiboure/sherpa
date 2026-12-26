"""importance/: which parameters matter for the results of the model. No experiment is read."""


import pandas as pd

from sherpa.analysis.figures import IMPORTANCE_LAYOUT, render_all
from sherpa.analysis.figures.behaviour import order_params
from sherpa.analysis.io.mapreduce import reduce_simulations
from sherpa.analysis.observables import log
from sherpa.analysis.pipeline.doubling import doubling_table
from sherpa.analysis.pipeline.explain import explain
from sherpa.analysis.pipeline.metrics import RECORDS, metrics_of, on_analysis_scale, reduce_metrics
from sherpa.analysis.pipeline.sensitivity import MIN_SIMS, importance_table, main_effects
from sherpa.analysis.pipeline.stage import Stage, StageResult


def _trusted(importances: pd.DataFrame) -> list[str]:
    """The metrics that a forest predicts well enough to rank the parameters."""
    return list(importances.loc[importances["trusted"], "metric"].unique())


class ImportanceStage(Stage):
    """Writes metrics_table (metrics.py), importance_table (sensitivity.py), doubling (doubling.py)."""
    name = "importance"

    def produces(self, ctx):
        return ["metrics_table.tsv", "importance_table.tsv", "doubling.tsv"]

    def run(self, ctx):
        metrics = metrics_of(ctx.donors)
        table, n_failed = self._metrics_table(ctx)
        table = on_analysis_scale(table, metrics)
        importances = importance_table(table, ctx.changing, [m.name for m in metrics], ctx.cfg,
                                       seed=ctx.cfg.stage_seed(self.name))
        importances.to_csv(ctx.out / "importance_table.tsv", sep="\t", index=False)
        ranked = [m for m in metrics if m.name in set(importances["metric"])]
        doubling_table(table, ctx.changing, ranked).to_csv(ctx.out / "doubling.tsv", sep="\t", index=False)
        if not ranked:
            log("WARN", self.name, f"no metric has {MIN_SIMS} simulations with a value ({len(table)} "
                                   f"simulations): nothing to rank, no figure")
        n_trusted = len(_trusted(importances))
        return StageResult(f"{len(table)} simulations · {len(metrics)} metrics, {n_trusted} trusted",
                           {"n_targets": len(metrics), "n_trusted": n_trusted, "n_dropped": n_failed})

    @staticmethod
    def _metrics_table(ctx) -> tuple[pd.DataFrame, int]:
        """(the metrics of every simulation, how many could not be read). Kept from one time to the next:
        reading the simulations is the long part of a big batch."""
        path = ctx.out / "metrics_table.tsv"
        if path.exists() and not ctx.recompute:
            return ctx.read_table(path.name), 0
        table, n_failed = reduce_simulations(
            reduce_metrics, ctx.batch, donors=ctx.donors, what=RECORDS,
            context={"changing": ctx.changing, "donors": ctx.donors}, n_workers=ctx.cfg.n_workers, step="importance")
        table.to_csv(path, sep="\t", index=False)
        return table, n_failed


class ImportanceFiguresStage(Stage):
    """The figures, next to the tables they draw."""
    name = "figures"

    def requires(self, ctx):
        return ["metrics_table.tsv", "importance_table.tsv", "doubling.tsv"]

    def run(self, ctx):
        importances = ctx.read_table("importance_table.tsv")
        if importances.empty:
            return StageResult("nothing to draw")
        metrics = metrics_of(ctx.donors)
        targets = [m.name for m in metrics if m.name in set(importances["metric"])]
        data: dict = {"metrics": {m.name: m for m in metrics}, "imp": importances, "targets": targets,
                      "params": order_params(importances),
                      "trust_cv_r2": ctx.cfg.trust_cv_r2, "doubling": ctx.read_table("doubling.tsv"),
                      "effects": main_effects(ctx.read_table("metrics_table.tsv"), ctx.changing, targets,
                                              seed=ctx.cfg.stage_seed(self.name))}
        made = render_all(data, ctx.out, IMPORTANCE_LAYOUT, ctx.cfg.n_workers)
        return StageResult(f"{len(made)} figures", {"n_figures": len(made)})


class ExplainStage(Stage):
    """How the parameters act together on each trusted metric (--explain): explain/<metric>.pdf."""
    name = "explain"

    def requires(self, ctx):
        return ["metrics_table.tsv", "importance_table.tsv"]

    def produces(self, ctx):
        if not (ctx.out / "importance_table.tsv").exists():
            return []
        return [f"explain/{name}.pdf" for name in _trusted(ctx.read_table("importance_table.tsv"))]

    def run(self, ctx):
        trusted = _trusted(ctx.read_table("importance_table.tsv"))
        metrics = [m for m in metrics_of(ctx.donors) if m.name in trusted]
        explain(on_analysis_scale(ctx.read_table("metrics_table.tsv"), metrics), ctx.changing, metrics,
                ctx.cfg, ctx.stage_dir(self.name))
        return StageResult(f"{len(metrics)} metrics")
