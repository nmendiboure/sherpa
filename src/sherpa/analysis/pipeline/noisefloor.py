"""noisefloor/: how much a score moves when the same simulation is run again. Two fits closer than that
cannot be ranked. Nothing else reads it: the accepted sets come from jointfit."""

import zlib

import numpy as np
import pandas as pd

from sherpa.analysis.observables import score_file
from sherpa.analysis.pipeline.stage import Context, Stage, StageResult
from sherpa.progress import track


class NoiseFloorStage(Stage):
    """Takes the best fits of each observable, draws their cells again (bootstrap), scores them again.
    delta = the width of the scores obtained."""
    name = "noisefloor"

    def requires(self, ctx) -> list[str]:
        return [f"fit/{score_file(o, d)}" for d in ctx.donors for o in ctx.scorer.observables]

    def produces(self, ctx) -> list[str]:
        return ["noisefloor/noise_floor.tsv"]

    def run(self, ctx) -> StageResult:
        rows = [row for donor in ctx.donors for o in ctx.scorer.curves for row in self._rolls(ctx, o, donor)]
        rows += [row for o in ctx.scorer.profiles for row in self._rolls(ctx, o, None)]
        table = pd.DataFrame(rows)
        table.to_csv(ctx.stage_dir(self.name) / "noise_floor.tsv", sep="\t", index=False)
        delta = table.groupby("objective", sort=False)["delta"].median()
        spread = table.groupby("objective")["score_observed"].agg(np.ptp)
        return StageResult(" · ".join(f"{o}: Δ={v:.3g} (best fits spread over {spread[o]:.3g})"
                                      for o, v in delta.items()),
                           {f"delta_{o.lower()}": float(v) for o, v in delta.items()})

    def _rolls(self, ctx, observable: str, donor):
        """One row per best fit. donor is None for the 4C, which does not depend on it."""
        q, name = ctx.cfg.reroll_quantile, observable.upper()
        table = ctx.read_table(f"fit/{score_file(observable, donor)}")
        table = table[np.isfinite(table[f"d_{observable}"])]
        best = table.nsmallest(ctx.cfg.nf_top_k, f"d_{observable}")
        fits = zip(best["uid"], best[f"d_{observable}"])
        for uid, score in track(fits, self.name, len(best), "fit", label=f"noise {name}"):
            # its own seed: the draws of a fit do not depend on the others
            rng = np.random.default_rng([ctx.cfg.stage_seed(self.name), zlib.crc32(f"{name}:{uid}".encode())])
            scores = _REROLL[observable](ctx, uid, observable, donor, rng)
            low, high = np.quantile(scores, [1.0 - q, q])
            yield {"donor": donor or "-", "objective": name, "uid": uid, "score_observed": score,
                   "reroll_q05": low, "reroll_q95": high, "reroll_median": np.median(scores),
                   "delta": high - low, "n_boot": len(scores)}


# ---------------------------------------------------------------------
# Draw the cells of one simulation again: cfg.nf_n_boot scores
# ---------------------------------------------------------------------
def _reroll_dlc(ctx: Context, uid: str, observable: str, donor: str, rng) -> np.ndarray:
    """The DLC is the mean over the cells of 1 - exp(-paired bp / crosslinker)."""
    paired = ctx.load(uid, ["dlc_raw"]).dlc_raw[donor].astype(np.float32)
    detected = -np.expm1(paired * np.float32(-1.0 / ctx.cfg.crosslinker))       # [cell, dump]
    n = len(detected)
    draws = rng.multinomial(n, np.full(n, 1.0 / n), size=ctx.cfg.nf_n_boot).astype(np.float32)
    curves = (draws @ detected) / np.float32(n)
    return np.array([ctx.scorer.score(observable, ctx.scorer.smoothed(observable, c)) for c in curves])


def _reroll_dle(ctx: Context, uid: str, observable: str, donor: str, rng) -> np.ndarray:
    """The time of the first extension of each cell is read back from the curve; -1 = never."""
    curve, n = ctx.scorer.raw(ctx.load(uid, ["ecdf"]), observable, donor), ctx.batch.n_cells
    per_dump = np.rint(np.diff(curve, prepend=0.0) * n).astype(int)
    times = np.repeat(np.arange(len(curve)), per_dump)
    cells = np.concatenate([times, np.full(n - len(times), -1)])
    scores = []
    for _ in range(ctx.cfg.nf_n_boot):
        drawn = rng.choice(cells, size=n, replace=True)
        again = np.cumsum(np.bincount(drawn[drawn >= 0], minlength=len(curve))) / n
        scores.append(ctx.scorer.score(observable, again))
    return np.array(scores)


def _reroll_4c(ctx: Context, uid: str, observable: str, _donor, rng) -> np.ndarray:
    """The contacts of each cell are not kept: n_cells contacts are drawn from the shares of the
    chromosomes, the noise that the score itself assumes."""
    shares, _ = ctx.scorer.shares(ctx.load(uid, ["fourc"]), observable)
    n = ctx.batch.n_cells
    draws = rng.multinomial(n, shares / shares.sum(), size=ctx.cfg.nf_n_boot) / n
    return np.array([ctx.scorer.score(observable, s) for s in draws])


_REROLL = {"dlc": _reroll_dlc, "dle": _reroll_dle, "4c2h": _reroll_4c, "4c4h": _reroll_4c}
