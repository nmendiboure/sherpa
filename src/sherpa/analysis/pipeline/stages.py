"""The stages of the analyses, one class each, in the order they run: importance, or fit,
noisefloor, jointfit, posterior, then figures. Each one reads what the previous ones wrote.
"""

from __future__ import annotations

import os
import zlib
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

import sherpa.analysis.io.loader as L
import sherpa.design as dsg
from sherpa.analysis import figures as FIG
from sherpa.analysis.figures.behaviour import order_params, order_targets
from sherpa.analysis.figures.style import set_label
from sherpa.analysis.io.mapreduce import stream_map_reduce
from sherpa.analysis.pipeline import fourc as FC
from sherpa.analysis.pipeline import metrics as M
from sherpa.analysis.pipeline import score as SC
from sherpa.analysis.pipeline import sensitivity as S


def pareto_mask_minimize(df, c1, c2):
    """Boolean mask of non-dominated rows minimizing both c1 and c2 (2D staircase)."""
    a = df[c1].to_numpy(dtype=float)
    b = df[c2].to_numpy(dtype=float)
    mask = np.zeros(len(df), dtype=bool)
    min_b = np.inf
    for i in np.lexsort((b, a)):
        if b[i] < min_b - 1e-12:
            mask[i] = True
            min_b = b[i]
    return mask


@dataclass
class StageResult:
    summary: str
    metrics: Dict = field(default_factory=dict)


class Stage:
    name = "stage"
    index = 0

    def requires(self, ctx) -> List[str]:
        return []

    def produces(self, ctx) -> List[str]:
        return []

    def run(self, ctx) -> StageResult:
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# module-level reduce fn (picklable -> usable by the process pool)
# --------------------------------------------------------------------------- #

def reduce_scores(sim, item, ctx):
    """Per donor: the distance-to-WT of each curve PROVIDED (score.py), best crosslinker for DLC.
    One row each. DLC and DLE are independent: a curve without its WT file is not scored, and a
    sim is dropped only when it lacks a curve that IS being scored."""
    exp_dlc, exp_dle = ctx.get("exp_dlc"), ctx.get("exp_dle")
    out = []
    for donor in ctx["donors"]:
        row = {"uid": sim.uid, "donor": donor}
        if exp_dlc is not None:
            curves = (sim.dlc or {}).get(donor)
            if not curves:
                continue
            d_dlc, xc = SC.score_dlc(curves, exp_dlc, max_weight_ratio=ctx["max_weight_ratio"],
                                     allowed_xc=ctx.get("allowed_xc"),
                                     k_smoothing=ctx["k_smoothing"],
                                     n_cells=ctx.get("n_cells", 0))
            row.update(d_dlc=float(d_dlc), crosslinker=int(xc))
        if exp_dle is not None:
            dle = (sim.ecdf or {}).get(f"{donor}_t_1st_dext")
            if dle is None:
                continue
            row["d_dle"] = float(SC.score_dle(dle, exp_dle, max_weight_ratio=ctx["max_weight_ratio"],
                                              n_cells=ctx.get("n_cells", 0)))
        out.append(row)
    return out


def reduce_fourc(sim, item, ctx):
    """Per sim (donor-independent): the 4C distance-to-WT for each provided timepoint, on the
    per-chromosome contact split, plus the intra fraction. One row per sim."""
    prof = sim.fourc
    if prof is None:
        return None
    grid = ctx["grid4c"]
    row = {"uid": sim.uid}
    for ch in ctx["fourc_channels"]:
        r = int(ch["row"])
        if r >= prof.shape[0]:
            return None                     # profile stored fewer timepoints than the batch declares
        d, intra = FC.score_row(prof[r], grid, ch["exp"], n_cells=ctx["n_cells"],
                                cv=ctx["cv"], floor_frac=ctx["floor_frac"],
                                donor_neighbours=ctx["donor_neighbours"])
        row[f"d_{ch['tag']}"] = float(d)
        row[f"intra_{ch['tag']}"] = float(intra)
    return row


def _load(ctx, uid, what, donor):
    return L.load_simulation(uid=uid, batch_dir=os.path.dirname(ctx.sim_dirs[uid]),
                             filament=ctx.filament, donors=[donor], what=what, strict=False)


# --------------------------------------------------------------------------- #
# which observables this run scores -- one definition, read by every stage
# --------------------------------------------------------------------------- #

def _observables(ctx) -> List[str]:
    """Every observable this run scores, in the fixed order dlc, dle, 4C timepoints. Only those
    whose experiment was given: DLC without DLE (or the reverse) is a complete run."""
    return list(ctx.curves) + [ch["tag"] for ch in ctx.fourc_channels]


def _score_file(ctx, tag, donor) -> str:
    """Where the fit stage writes an observable's scores, relative to the calibration folder. Curves are
    per donor; 4C is a filament-level observable, so one file whatever the donor."""
    return f"fit/{tag}_scores_{donor}.tsv" if tag in ("dlc", "dle") \
        else f"fit/{tag}_scores.tsv"


def _requires_scores(ctx) -> List[str]:
    """The fit outputs a downstream stage reads. With no observable at all, point at the DLC
    scores so the stage is skipped with a message naming what is missing."""
    return [_score_file(ctx, t, ctx.donors[0]) for t in _observables(ctx)] \
        or [_score_file(ctx, "dlc", ctx.donors[0])]


def _named_sets(ctx) -> List[tuple]:
    """The combinations of observables, each named by its members: the curve pair, the 4C pair,
    and `all` -- written only when it is a combination no other set already spells out."""
    curves = list(ctx.curves)
    tags_4c = [ch["tag"] for ch in ctx.fourc_channels]
    sets = []
    if len(curves) > 1:
        sets.append(("+".join(curves), curves))
    if len(tags_4c) > 1:
        sets.append(("+".join(tags_4c), tags_4c))
    members_all = curves + tags_4c
    if len(members_all) > 1 and all(set(m) != set(members_all) for _, m in sets):
        sets.append(("all", members_all))
    return sets


def _merge_scores(ctx, donor) -> pd.DataFrame:
    """One row per sim, one d_<tag> column per observable scored. The curves are inner-joined (a
    sim scored on one curve but not the other has no joint verdict); 4C is left-joined, so a sim
    missing a 4C score keeps its curve scores and is simply not accepted on 4C."""
    m = None
    for t in _observables(ctx):
        s = pd.read_csv(ctx.out / _score_file(ctx, t, donor), sep="\t",
                        dtype={"uid": str})[["uid", f"d_{t}"]]
        if m is None:
            m = s
        else:
            m = m.merge(s, on="uid", how="inner" if t in ctx.curves else "left")
    if m is None:
        raise ValueError("no observable to score: pass --dlc and/or --dle, and/or --4c2h / --4c4h")
    return m


# =========================================================================== #
# IMPORTANCE -- what the parameters do to the model, no experiment involved.
# One per batch, written straight into <root>/importance/.
# =========================================================================== #

class ImportanceStage(Stage):
    """Per-parameter sensitivity of the model's own observables (validation: trivial sanity +
    interactions). Reads no experiment, so a batch has exactly one, whatever it is calibrated on."""
    name = "importance"

    def produces(self, ctx):
        return ["metrics_table.tsv", "importance_table.tsv"]

    def run(self, ctx):
        d = ctx.out
        d.mkdir(parents=True, exist_ok=True)
        table_p = d / "metrics_table.tsv"
        n_drop = 0
        if table_p.exists() and not ctx.recompute:            # heavy stream cached; --recompute re-streams
            df = pd.read_csv(table_p, sep="\t", dtype={"uid": str})
        else:
            uids = sorted(set(ctx.df_params["uid"]) & set(ctx.sim_dirs))
            dfp_i = ctx.df_params.set_index("uid", drop=False)
            df = stream_map_reduce(
                sim_dirs={u: ctx.sim_dirs[u] for u in uids}, filament=ctx.filament, donors=ctx.donors,
                what=["stats", "dloops"], reduce_fn=M.reduce_metrics,
                items={u: dfp_i.loc[u].to_dict() for u in uids},
                ctx={"changing": ctx.changing, "donors": ctx.donors, "n_cells": ctx.n_cells},
                n_workers=ctx.cfg.n_workers, desc="[importance]")
            n_drop = int(df.attrs.get("n_failed", 0))   # sims that failed to load
            df.to_csv(table_p, sep="\t", index=False)
        if not all(p in df.columns for p in ctx.changing):
            df = df.merge(ctx.df_params[["uid"] + ctx.changing], on="uid", how="inner")
        targets = [m for fam in M.KEY_METRICS_FAMILIES.values() for m in fam if m in df.columns]
        seed = ctx.cfg.stage_seed(self.name)
        it = S.importance_table(df, ctx.changing, targets, ctx.cfg, seed=seed)
        it.to_csv(d / "importance_table.tsv", sep="\t", index=False)
        trusted = (it[it["trusted"]].drop_duplicates("target")
                   .sort_values("cv_r2", ascending=False)["target"].tolist()) if len(it) else []
        if ctx.cfg.explain and trusted:                       # opt-in SHAP + 2-way PDP deep-dives
            S.explain(df, ctx.changing, trusted, ctx.cfg, d / "explain.pdf")
        n_trust = int(it.groupby("target")["trusted"].first().sum()) if len(it) else 0
        if it.empty:
            print(f"[ANA] :: [WARN ] :: [importance] : no observable has {S.MIN_SIMS_IMPORTANCE} "
                  f"simulations with a finite value ({len(df)} sims): nothing to rank, no figure.",
                  flush=True)
        return StageResult(f"{len(df)} sims · {len(targets)} targets · {n_trust} trusted",
                           {"n_targets": len(targets), "n_trusted": n_trust, "n_dropped": n_drop})


# =========================================================================== #
# CALIBRATION -- one set of experiments, in <root>/calib-<name>/:
#   fit -> noisefloor -> jointfit -> posterior -> figures
# =========================================================================== #

# --------------------------------------------------------------------------- #
# C1 — fit (per experiment, never combined)
# --------------------------------------------------------------------------- #

class FitStage(Stage):
    """Distance of each sim to every experiment given, each on its own: the WT DLC curve (best
    crosslinker per sim), the DLE curve, and the 4C per-chromosome split at 2 h / 4 h."""
    name = "fit"

    def produces(self, ctx):
        # one score file PER donor and per curve given (run() loops every donor), so the
        # orchestrator's skip-if-exists check covers all of them, not just the first.
        files = [f"{self.name}/{t}_scores_{x}.tsv" for t in ctx.curves for x in ctx.donors]
        if ctx.curves:
            files += [f"{self.name}/scoring_weights.tsv"]
        # 4C is a filament-level observable (donor-independent), so one file per timepoint.
        files += [f"{self.name}/{ch['tag']}_scores.tsv" for ch in ctx.fourc_channels]
        return files

    def run(self, ctx):
        curves = ctx.curves
        if not curves and not ctx.fourc_channels:
            raise ValueError("fit needs --dlc and/or --dle, and/or --4c2h / --4c4h")
        d = ctx.stage_dir(self.name)
        uids = sorted(set(ctx.df_params["uid"]) & set(ctx.sim_dirs))
        bits: List[str] = []
        metrics: Dict = {}

        if curves:
            if "dlc" in curves:
                self._check_crosslinkers(ctx, uids)
            self._write_weights(ctx, d)
            # load only what the curves given need: no ECDF without a DLE, no DLC without a DLC
            what = (["dlc"] if "dlc" in curves else []) + (["ecdf"] if "dle" in curves else [])
            scores = stream_map_reduce(
                sim_dirs={u: ctx.sim_dirs[u] for u in uids}, filament=ctx.filament, donors=ctx.donors,
                what=what, reduce_fn=reduce_scores,
                ctx={"donors": ctx.donors, "exp_dlc": ctx.exp_dlc, "exp_dle": ctx.exp_dle,
                     "max_weight_ratio": ctx.cfg.max_weight_ratio, "allowed_xc": ctx.cfg.allowed_xc,
                     "k_smoothing": ctx.cfg.k_smoothing, "n_cells": ctx.n_cells},
                n_workers=ctx.cfg.n_workers, desc="[fit]")
            n_drop = int(scores.attrs.get("n_failed", 0))   # sims that failed to load
            # Attach each sim's input design parameters (the θ that varies across the batch) so every
            # score row carries the θ that produced it -> the score TSVs are self-contained for fitting.
            if ctx.changing:
                scores = scores.merge(ctx.df_params[["uid"] + ctx.changing], on="uid", how="left")
            best = {}
            for donor, g in scores.groupby("donor"):
                for t in curves:
                    extra = ["crosslinker"] if t == "dlc" else []
                    g.sort_values(f"d_{t}")[["uid", f"d_{t}"] + extra + ctx.changing].to_csv(
                        d / f"{t}_scores_{donor}.tsv", sep="\t", index=False)
                best[donor] = {t: float(g[f"d_{t}"].min()) for t in curves}
                self._fit_sensitivity(ctx, d, donor, g)
            b0 = best[ctx.donors[0]]
            bits.append("best " + " ".join(f"{t.upper()}={v:.3f}" for t, v in b0.items()))
            metrics.update({f"best_{t}": v for t, v in b0.items()})
            metrics["n_dropped"] = n_drop

        if ctx.fourc_channels:
            self._run_4c(ctx, d, uids, bits, metrics)

        return StageResult(f"{len(uids)} sims · " + " · ".join(bits), metrics)

    @staticmethod
    def _check_crosslinkers(ctx, uids) -> None:
        """Refuse a run whose allowed_xc names a crosslinker density the batch never stored.
        Checked on the first sim before streaming: in the stream a per-sim error only drops that
        sim, and without this check every sim would score inf with crosslinker -1 -- no crash,
        no accepted theta, and noisefloor re-rolling the raw-bp channel."""
        allowed = ctx.cfg.allowed_xc
        if allowed is None or not uids:
            return
        for donor in ctx.donors:
            sim = _load(ctx, uids[0], ["dlc"], donor)
            stored = sorted(int(x) for x in ((sim.dlc or {}).get(donor) or {}) if int(x) > 1)
            missing = sorted({int(x) for x in allowed} - set(stored))
            if missing:
                raise ValueError(
                    f"allowed_xc asks for crosslinker density {missing}, but the batch stored "
                    f"only {stored} (checked on {uids[0]}, donor {donor}). Pick among those in "
                    f"analysis/pipeline/config.py, or compute the missing ones from dlc_raw with "
                    f"scratch/backfill_dlc_crosslinked.py (OVERWRITE = True).")

    def _write_weights(self, ctx, d):
        """What the curve chi^2 actually weight, before a single sim is read. Written every
        run because it is a property of the experiment + cfg.max_weight_ratio alone, and it is the
        first thing to look at when a channel ranks on one timepoint: `weight_share` is the slice
        of the ranking each timepoint owns, `tol_alone` how far off a model may be there on its
        own before the acceptance budget is spent. One block per curve given."""
        rows = []
        for tag, exp in ctx.curves.items():
            w = SC.weight_table(exp, max_weight_ratio=ctx.cfg.max_weight_ratio,
                                n_cells=ctx.n_cells, quantile=ctx.cfg.accept_quantile)
            rows.append(w.assign(channel=tag))
        out = pd.concat(rows, ignore_index=True)
        out[["channel"] + [c for c in out.columns if c != "channel"]].to_csv(
            d / "scoring_weights.tsv", sep="\t", index=False, float_format="%.6g")

    # ----- 4C -----
    def _run_4c(self, ctx, d, uids, bits, metrics):
        f4 = stream_map_reduce(
            sim_dirs={u: ctx.sim_dirs[u] for u in uids}, filament=ctx.filament, donors=ctx.donors,
            what=["4c"], reduce_fn=reduce_fourc,
            ctx={"grid4c": ctx.grid4c, "fourc_channels": ctx.fourc_channels, "n_cells": ctx.n_cells,
                 "cv": ctx.cfg.fourc_cv, "floor_frac": ctx.cfg.fourc_floor_frac,
                 "donor_neighbours": ctx.cfg.fourc_donor_neighbours},
            n_workers=ctx.cfg.n_workers, desc="[fit 4c]")
        metrics["n_dropped_4c"] = int(f4.attrs.get("n_failed", 0))
        if not len(f4):
            bits.append("4C: no sims scored")
            return
        if ctx.changing:
            f4 = f4.merge(ctx.df_params[["uid"] + ctx.changing], on="uid", how="left")
        for ch in ctx.fourc_channels:
            tag = ch["tag"]
            cols = ["uid", f"d_{tag}", f"intra_{tag}"] + ctx.changing
            g = f4.sort_values(f"d_{tag}")[[c for c in cols if c in f4.columns]]
            g.to_csv(d / f"{tag}_scores.tsv", sep="\t", index=False)
            metrics[f"best_{tag}"] = float(f4[f"d_{tag}"].min())
            bits.append(f"best {tag}={metrics[f'best_{tag}']:.2f}")
        self._fourc_fit_sensitivity(ctx, d, f4)

    def _fourc_fit_sensitivity(self, ctx, d, f4):
        """Which parameters move the 4C distance -- this is where the mobility knobs (tau_open,
        k_jump1_max, k_jump2) should light up, and DLC/DLE cannot see them. Scored on log10(distance)
        for the same reason the DLC/DLE fit sensitivity is."""
        if not ctx.changing:
            return
        fit = f4.copy()
        targets = []
        for ch in ctx.fourc_channels:
            c = f"d_{ch['tag']}"
            fit[f"log_{c}"] = np.log10(fit[c].clip(lower=1e-6))
            targets.append(f"log_{c}")
        it = S.importance_table(fit, ctx.changing, targets, ctx.cfg, seed=ctx.cfg.stage_seed(self.name))
        if not len(it):
            return
        it.to_csv(d / "fit_sensitivity_4c.tsv", sep="\t", index=False)

    def _fit_sensitivity(self, ctx, d, donor, g):
        """The sensitivity OF THE FIT: the importance analysis asks which parameters move the model's
        observables, this asks which ones move the distance to WT -- and, because both channels
        are scored on the same θ, whether they want the SAME θ. A parameter that improves one
        distance while worsening the other is the whole reason a joint fit can fail, and no
        per-channel posterior can show it.

        Scored on log10(distance): both distances span decades across a QMC design, so a forest
        on the raw scale would spend its splits separating bad fits from catastrophic ones
        instead of resolving the good ones. With a single curve given, only that one is read.
        """
        if not ctx.changing:
            return
        fit = g.copy()
        targets = []
        for t in ctx.curves:
            fit[f"log_d_{t}"] = np.log10(fit[f"d_{t}"].clip(lower=1e-6))
            targets.append(f"log_d_{t}")
        it = S.importance_table(fit, ctx.changing, targets, ctx.cfg,
                                seed=ctx.cfg.stage_seed(self.name))
        if not len(it):
            return
        it.to_csv(d / f"fit_sensitivity_{donor}.tsv", sep="\t", index=False)


# --------------------------------------------------------------------------- #
# C2 — noisefloor (diagnostic only: it gates nothing)
# --------------------------------------------------------------------------- #

class NoiseFloorStage(Stage):
    """C2 — how finely can these fits be ranked?

    Re-roll a fit's cells and re-score it: the same theta lands on a spread of width Delta, the
    median over the top-k. Two sims closer than Delta cannot be told apart, so a top-k spanning
    less than Delta is a tie, and reporting "the" best theta is reporting the luckiest roll.

    Diagnostic only. The acceptance is score.accept (analytic chi^2), so nothing downstream waits
    on this stage.
    """
    name = "noisefloor"

    def requires(self, ctx):
        return _requires_scores(ctx)

    def produces(self, ctx):
        return [f"{self.name}/noise_floor.tsv"]

    def run(self, ctx):
        top_k, n_boot = int(ctx.cfg.nf_top_k), int(ctx.cfg.nf_n_boot)
        q = float(ctx.cfg.reroll_quantile)
        d = ctx.stage_dir(self.name)
        cal = ctx.out / "fit"

        rows, delta, panels = [], {}, {}
        for donor in ctx.donors:
            for f in ctx.curves:                 # only the curves given: DLC, DLE, or both
                obj = f.upper()
                tab =pd.read_csv(cal / f"{f}_scores_{donor}.tsv", sep="\t", dtype={"uid": str})
                fits = []
                for _, r in tab.nsmallest(top_k, f"d_{f}").iterrows():   # returned sorted
                    rng = self._fit_rng(ctx, obj, r["uid"])
                    b = (self._reroll_dlc(ctx, donor, r["uid"], int(r["crosslinker"]), n_boot, rng)
                         if obj == "DLC" else self._reroll_dle(ctx, donor, r["uid"], n_boot, rng))
                    if b is None:
                        continue
                    lo, hi = (float(x) for x in np.quantile(b, [1.0 - q, q]))
                    rows.append({"donor": donor, "objective": obj, "uid": r["uid"],
                                 "score_observed": float(r[f"d_{f}"]), "reroll_q05": lo,
                                 "reroll_q95": hi, "reroll_median": float(np.median(b)),
                                 "delta": hi - lo, "n_boot": int(b.size)})
                    fits.append({"observed": float(r[f"d_{f}"]), "q05": lo, "q95": hi})
                if fits:
                    panels.setdefault(obj, []).extend(fits)
                    # median over the top-k, not the best fit's own: a single fit's width is one
                    # noisy draw (on X1 the best DLE fit had the narrowest of all twenty, 2x under
                    # the median). Delta gates nothing, so its mild top_k dependence is honest --
                    # it answers "are THESE k tied?".
                    delta[obj] = float(np.median([f["q95"] - f["q05"] for f in fits]))
        # 4C is donor-independent, so its channels are rolled once (not per donor).
        for ch in ctx.fourc_channels:
            obj = ch["tag"].upper()
            tab = pd.read_csv(cal / f"{ch['tag']}_scores.tsv", sep="\t", dtype={"uid": str})
            fits = []
            for _, r in tab.nsmallest(top_k, f"d_{ch['tag']}").iterrows():
                rng = self._fit_rng(ctx, obj, r["uid"])
                b = self._reroll_4c(ctx, ch, r["uid"], n_boot, rng)
                if b is None:
                    continue
                lo, hi = (float(x) for x in np.quantile(b, [1.0 - q, q]))
                rows.append({"donor": "-", "objective": obj, "uid": r["uid"],
                             "score_observed": float(r[f"d_{ch['tag']}"]), "reroll_q05": lo,
                             "reroll_q95": hi, "reroll_median": float(np.median(b)),
                             "delta": hi - lo, "n_boot": int(b.size)})
                fits.append({"observed": float(r[f"d_{ch['tag']}"]), "q05": lo, "q95": hi})
            if fits:
                panels.setdefault(obj, []).extend(fits)
                delta[obj] = float(np.median([f["q95"] - f["q05"] for f in fits]))
        pd.DataFrame(rows).to_csv(d / "noise_floor.tsv", sep="\t", index=False)
        # Deliberately no acceptance threshold anywhere in this stage: the noise floor is a
        # ranking-resolution diagnostic, not a gate. Acceptance lives in jointfit alone.
        return StageResult(" · ".join(f"{o}: Δ={v:.3g} (top-{top_k} spread "
                                      f"{max(f['observed'] for f in panels[o]) - min(f['observed'] for f in panels[o]):.3g})"
                                      for o, v in delta.items()),
                           {f"delta_{o.lower()}": v for o, v in delta.items()})

    def _fit_rng(self, ctx, obj, uid):
        """One RNG per fit, so its re-rolls do not depend on how many other fits ran first."""
        return np.random.default_rng([int(ctx.cfg.stage_seed(self.name)),
                                      int(zlib.crc32(f"{obj}:{uid}".encode()))])

    def _reroll_dlc(self, ctx, donor, uid, xc, n_boot, rng):
        if xc <= 1:          # no scored density (crosslinker -1): nothing to re-roll
            return None
        sim = _load(ctx, uid, ["dlc_raw"], donor)
        mat = (sim.dlc_raw or {}).get(donor)
        if mat is None or getattr(mat, "ndim", 0) != 2:
            return None
        n = mat.shape[0]
        if ctx.n_cells and n != int(ctx.n_cells):
            raise ValueError(f"{uid}: dlc_raw has {n} cells, batch declares n_cells={ctx.n_cells}; "
                             f"aggregate divides by n_cells, so the re-rolls would be off-scale")
        # kn.crosslink_capture, in place in float32: 1 - exp(-bp/xc) per cell and timepoint.
        # Dense on purpose: most cells hold a joint at SOME time, so restricting the product to
        # those rows saves nothing and the fancy indexing costs more than it saves.
        P = mat.astype(np.float32)
        if xc > 1:
            P *= np.float32(-1.0 / xc)
            np.expm1(P, out=P)
            np.negative(P, out=P)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=int(n_boot)).astype(np.float32)
        curves = (W @ P) / np.float32(n)               # identical to kn.apply_crosslinks
        return np.array([SC.chi2_curve(curves[i], ctx.exp_dlc, max_weight_ratio=ctx.cfg.max_weight_ratio,
                                       k_smoothing=ctx.cfg.k_smoothing, n_cells=ctx.n_cells)
                         for i in range(curves.shape[0])])

    def _reroll_dle(self, ctx, donor, uid, n_boot, rng):
        sim = _load(ctx, uid, ["ecdf"], donor)
        curve = (sim.ecdf or {}).get(f"{donor}_t_1st_dext")
        if curve is None:
            return None
        curve = np.asarray(curve, float)
        n = int(ctx.n_cells)
        # per-cell first-extension times from the ECDF's increments, padded with the cells that never
        # extend (plateau < 1), then resampled: that is a re-run of the same theta
        rec_t = np.repeat(np.arange(curve.size),
                          np.clip(np.rint(np.diff(np.concatenate([[0.0], curve])) * n).astype(int), 0, None))
        if rec_t.size == 0:
            return None
        pool = np.concatenate([rec_t, np.full(max(0, n - rec_t.size), -1, dtype=int)])
        vals = []
        for _ in range(int(n_boot)):
            samp = rng.choice(pool, size=n, replace=True)
            rec = samp[samp >= 0]
            new = np.cumsum(np.bincount(rec, minlength=curve.size)[:curve.size]) / float(n)
            vals.append(SC.score_dle(new, ctx.exp_dle, max_weight_ratio=ctx.cfg.max_weight_ratio,
                                     n_cells=n))
        return np.array(vals)

    def _reroll_4c(self, ctx, ch, uid, n_boot, rng):
        """4C re-roll: multinomial resample of the fit's per-chromosome fractions at the assumed
        effective sample size (n_cells), then re-score. NOTE this is MODEL-BASED, unlike the DLC/DLE
        re-rolls which resample REAL per-cell data: the aggregate discards the per-cell contact
        matrices, so the honest per-cell 4C reroll is not available here. It is the spread implied by
        the same n_cells the chi^2 assumes, so Δ_4C is consistent with the score's own error model
        rather than an independent measurement of it."""
        sim = _load(ctx, uid, ["4c"], ctx.donors[0])
        prof = sim.fourc
        if prof is None or int(ch["row"]) >= prof.shape[0]:
            return None
        pc = FC.perchrom_intra(prof[int(ch["row"])], ctx.grid4c, k=ctx.cfg.fourc_donor_neighbours)
        if pc is None:
            return None
        perc, _ = pc
        n = int(ctx.n_cells)
        if n <= 0:
            return None
        W = rng.multinomial(n, perc / perc.sum(), size=int(n_boot)).astype(float) / float(n)
        return np.array([FC.chi2_perchrom(W[i], ch["exp"].perchrom, n_cells=n, cv=ctx.cfg.fourc_cv,
                                          floor_frac=ctx.cfg.fourc_floor_frac)
                         for i in range(W.shape[0])])


# --------------------------------------------------------------------------- #
# C3 — joint fit (the headline)
# --------------------------------------------------------------------------- #

class JointFitStage(Stage):
    """C3 — which theta are acceptable, per observable and per combination of observables.

    Column naming, and the same convention holds in posterior/ and in the figures:

      in_<obs>              that observable alone, below its own chi2_{n,0.95}
      in_each_<a>+<b>       a AND b each below their own threshold (a conjunction of boxes)
      in_joint_<a>+<b>      the SUMMED chi^2 below chi2_{n_a+n_b,0.95}
      *_all                 the same, over EVERY observable and only then

    `all` is never a synonym for "the combination I happened to use": a combination is named by
    its members, so a table read a year later cannot be misread about what was joined.

    Only the observables given are read. DLC alone (or DLE alone) is a complete run: it gets its
    in_<obs> column and whatever combination it forms with 4C, and no dlc+dle column at all.
    """
    name = "jointfit"

    def requires(self, ctx):
        return _requires_scores(ctx)

    def produces(self, ctx):
        out = [f"{self.name}/pareto_{x}.tsv" for x in ctx.donors]
        if ctx.changing:
            out += [f"{self.name}/level_profile_{x}.tsv" for x in ctx.donors]
            out += [f"{self.name}/param_screen_{x}.tsv" for x in ctx.donors]
        return out

    def run(self, ctx):
        from scipy.stats import chi2 as _chi2
        d = ctx.stage_dir(self.name)
        q = float(ctx.cfg.accept_quantile)
        curves = ctx.curves
        tags_4c = [ch["tag"] for ch in ctx.fourc_channels]
        n_chrom = len(ctx.grid4c.chroms) if ctx.grid4c else 0
        dof = {**{t: int(len(e)) for t, e in curves.items()}, **{t: n_chrom for t in tags_4c}}
        thr = {**{t: SC.accept(e, quantile=q) for t, e in curves.items()},
               **{t: FC.acceptance(n_chrom, quantile=q) for t in tags_4c}}
        members_all = _observables(ctx)
        # Named combinations. The two curve assays are independent, so their summed chi^2 is
        # genuinely chi2_{n_dlc+n_dle}; 4c2h and 4c4h are the SAME assay at two times and are
        # correlated, so their summed dof over-counts and in_joint_4c2h+4c4h is PERMISSIVE.
        # The strict claim is always the in_each_* conjunction.
        sets = _named_sets(ctx)
        counts: Dict[str, int] = {}
        metrics: Dict = {f"accept_{k}": v for k, v in thr.items()}
        # the dof behind each threshold, so a reader (combine) can sum chi^2 across calibrations
        metrics.update({f"dof_{k}": int(v) for k, v in dof.items()})

        for donor in ctx.donors:
            m = _merge_scores(ctx, donor)
            if "dlc" in curves and "dle" in curves:     # a front needs two curves to trade off
                m["is_pareto"] = pareto_mask_minimize(m, "d_dlc", "d_dle")
            for k in thr:
                m[f"in_{k}"] = m[f"d_{k}"] <= thr[k]

            for name, members in sets:
                m[f"d_joint_{name}"] = m[[f"d_{k}" for k in members]].sum(axis=1)
                m[f"in_each_{name}"] = np.logical_and.reduce(
                    [m[f"in_{k}"].to_numpy() for k in members])
                f = float(_chi2.ppf(q, sum(dof[k] for k in members)))   # = SC.accept_joint for curves
                m[f"in_joint_{name}"] = m[f"d_joint_{name}"] <= f
                metrics[f"accept_joint_{name}"] = f
                for kind in ("each", "joint"):
                    counts[f"{kind}_{name}"] = counts.get(f"{kind}_{name}", 0) \
                        + int(m[f"in_{kind}_{name}"].sum())
            for k in thr:
                counts[k] = counts.get(k, 0) + int(m[f"in_{k}"].sum())
            m.to_csv(d / f"pareto_{donor}.tsv", sep="\t", index=False)
            if ctx.changing:
                flags = self._write_level_screen(ctx, d, donor, m, members_all)
                metrics[f"n_flat_{donor}"] = int(sum(v == "flat" for v in flags.values()))
                metrics[f"n_edge_{donor}"] = int(sum(v.startswith("edge") for v in flags.values()))

        metrics.update({f"n_accept_{k}": v for k, v in counts.items()})
        return StageResult(" · ".join(f"{k}:{v}" for k, v in counts.items()), metrics)

    # ----------------------------------------------------------------- #
    # level screen — the input to the NEXT campaign's grids
    # ----------------------------------------------------------------- #
    def _write_level_screen(self, ctx, d, donor, m, members_all):
        """Per parameter and per LEVEL: how often that level was accepted, and how it ranks.

        This answers the design question the posterior stage cannot: not "is this parameter
        constrained" (that is `z`) nor "does it move the score" (that is rf_importance), but
        WHICH LEVELS to carry into the next campaign and which parameter to stop varying.

        Two readings, because either alone gets one parameter wrong:

          frac_in_*    the fraction of the sims at that level inside an acceptance region.
                       Blind where a channel is permissive: 4C accepts >90% of everything, so a
                       parameter can own the 4C score and still show a flat frac_in_4c4h.
          rank_all     per sim, the mean over observables of its percentile rank on that
                       observable's score (0 = best everywhere, 1 = worst everywhere). Ranks
                       because the raw chi^2 of two channels with different dof and different
                       noise floors are not commensurable. Sees what the flag cannot.

        Two passes, because a marginal profile averages over every other parameter and a ridge
        (one parameter's optimum moving with another's value) survives that averaging as a flat
        smear. Pass `kept` re-reads every parameter inside the box pass `prior` retained.

        Nothing here gates anything: the file is read by a human writing the next YAML.
        """
        from scipy.stats import chi2_contingency, kruskal

        cfg = ctx.cfg
        t = m.merge(ctx.df_params[["uid"] + ctx.changing], on="uid", how="inner")
        # mean percentile rank over the observables; a sim missing a 4C score is ranked on the
        # observables it does have rather than dropped (mean skips NaN)
        t["rank_all"] = pd.concat([t[f"d_{k}"].rank(pct=True) for k in members_all],
                                  axis=1).mean(axis=1)

        # profile every strict claim; in_joint_* is deliberately absent (its summed dof
        # over-counts for correlated channels, so it is the permissive reading -- see run())
        cols = [c for c in t.columns if c.startswith("in_") and not c.startswith("in_joint_")]
        # the strictest claim this run supports: every observable, else the curve pair, else any
        # combination, else the first observable on its own (DLC alone, DLE alone, ...)
        each = [c for c in cols if c.startswith("in_each_")]
        screen_on = ("in_each_all" if "in_each_all" in cols else
                     "in_each_dlc+dle" if "in_each_dlc+dle" in cols else
                     each[0] if each else f"in_{members_all[0]}")

        prof_rows, screen_rows, flags = [], [], {}
        box: Dict[str, tuple] = {}
        contrast_prev: Dict[str, float] = {}

        for i_pass in range(max(1, int(cfg.screen_passes))):
            tag = "prior" if i_pass == 0 else "kept"
            # condition on the few parameters that actually carry contrast, never on all of them
            ranked = sorted((q for q in box if flags.get(q) != "flat"),
                            key=lambda q: contrast_prev.get(q, 0.0), reverse=True)
            cond = {q: box[q] for q in ranked[:int(cfg.screen_cond_top_k)]} if i_pass else {}
            new_box, new_contrast = {}, {}
            for p in ctx.changing:
                # leave-one-out: p's own axis is never restricted, so every level of p is read
                keys = [q for q in cond if q != p]
                sub = t[np.logical_and.reduce([t[q].between(*cond[q]).to_numpy() for q in keys])] \
                    if keys else t
                if sub.empty:
                    # the boxes kept on the other parameters share no sim: a sparse acceptance
                    # (a handful of accepted sims, each a different corner of a QMC design) gives
                    # one narrow box per parameter and their conjunction is void. Nothing to
                    # re-read, so the previous pass's box and verdict stand.
                    new_box[p] = box[p]
                    new_contrast[p] = contrast_prev.get(p, 0.0)
                    screen_rows.append({
                        "pass": tag, "param": p, "screen_on": screen_on,
                        "cond_on": "+".join(keys), "n_levels": 0, "n_sims_min": 0,
                        "level_best": np.nan, "frac_best": np.nan, "frac_worst": np.nan,
                        "contrast": np.nan, "p_homogeneity": np.nan, "p_rank": np.nan,
                        "keep_lo": box[p][0], "keep_hi": box[p][1], "n_keep": 0,
                        "flag": "empty_cond"})
                    continue
                g = sub.groupby(p)
                n = g.size()
                rate = g[screen_on].mean()
                for lv in n.index:
                    row = {"pass": tag, "param": p, "cond_on": "+".join(keys) or "-",
                           "level": float(lv), "n_sims": int(n.loc[lv]),
                           "rank_all_med": float(g["rank_all"].median().loc[lv])}
                    row.update({f"frac_{c}": float(g[c].mean().loc[lv]) for c in cols})
                    prof_rows.append(row)

                s = rate.rolling(int(cfg.screen_smooth_levels), center=True, min_periods=1).mean()
                v, idx = s.to_numpy(), np.asarray(s.index, dtype=float)
                best = int(np.argmax(v))
                keep = float(cfg.screen_keep_frac) * v[best]
                # contiguous run around the argmax: a level passing the bar on the far side of a
                # dip is not evidence for the levels between, and a grid cannot express a hole
                lo = hi = best
                while lo > 0 and v[lo - 1] >= keep:
                    lo -= 1
                while hi < len(v) - 1 and v[hi + 1] >= keep:
                    hi += 1
                new_box[p] = (float(idx[lo]), float(idx[hi]))

                try:
                    p_hom = float(chi2_contingency(pd.crosstab(sub[p], sub[screen_on]))[1])
                except ValueError:      # a level (or the flag) is constant -> no table to test
                    p_hom = float("nan")
                try:
                    p_rank = float(kruskal(*[x["rank_all"].to_numpy() for _, x in g]).pvalue)
                except ValueError:
                    p_rank = float("nan")

                n_min = int(n.min())
                if n_min < int(cfg.screen_min_per_level):
                    flag = "too_thin"
                elif (p_hom >= cfg.screen_flat_p or np.isnan(p_hom)) and \
                     (p_rank >= cfg.screen_flat_p or np.isnan(p_rank)):
                    flag = "flat"           # candidate for a fixed value in the next YAML
                elif best == 0:
                    flag = "edge_low"       # optimum may sit below the grid: widen, do not tighten
                elif best == len(v) - 1:
                    flag = "edge_high"
                elif hi - lo + 1 < len(v):
                    flag = "tighten"
                else:
                    flag = "keep_all"

                new_contrast[p] = (float(rate.max() / rate.min()) if rate.min() > 0
                                   else float("inf"))
                screen_rows.append({
                    "pass": tag, "param": p, "screen_on": screen_on,
                    "cond_on": "+".join(keys) or "-", "n_levels": int(len(v)),
                    "n_sims_min": n_min, "level_best": float(idx[best]),
                    "frac_best": float(rate.max()), "frac_worst": float(rate.min()),
                    "contrast": new_contrast[p], "p_homogeneity": p_hom, "p_rank": p_rank,
                    "keep_lo": new_box[p][0], "keep_hi": new_box[p][1],
                    "n_keep": int(hi - lo + 1), "flag": flag})
                flags[p] = flag
            box, contrast_prev = new_box, new_contrast

        pd.DataFrame(prof_rows).to_csv(d / f"level_profile_{donor}.tsv", sep="\t", index=False)
        pd.DataFrame(screen_rows).to_csv(d / f"param_screen_{donor}.tsv", sep="\t", index=False)
        return flags


# --------------------------------------------------------------------------- #
# C4 — posterior / identifiability (the ABC posterior over the design parameters)
# --------------------------------------------------------------------------- #

POSTERIOR_COLS = ["param", "prior_levels", "n_accept", "post_mode",
                  "post_median", "post_q10", "post_q90",
                  "prior_q10", "prior_median", "prior_q90", "norm_entropy",
                  "null_q05", "null_med", "z", "constrained", "concordance"]


def _concordance(ent, spec, params):
    """Spearman ρ between the two INDEPENDENT identifiability diagnostics, per parameter:
    the marginal-histogram normalised entropy (abc_entropy) vs a covariance-derived freedom
    (each parameter's variance weighted toward the sloppy / large-eigenvalue modes). They are
    different objects, so a high ρ is the honest 'they agree' claim. None if no spectrum."""
    if spec is None:
        return None
    w = np.asarray(spec["eigenvalues"], float)
    V = np.asarray(spec["vectors"], float)
    cov_free = pd.Series((V ** 2) @ (w / max(w.max(), 1e-12)), index=spec["params"])
    e = ent.set_index("param")["norm_entropy"]
    common = [p for p in params if p in cov_free.index and p in e.index]
    if len(common) < 3:
        return None
    from scipy.stats import spearmanr
    rho, _ = spearmanr(e.loc[common].to_numpy(), cov_free.loc[common].to_numpy())
    return float(rho) if np.isfinite(rho) else None


def _norm_pos(p, v, logp, lo, hi):
    """Scalar [0,1] normalisation of one parameter value over its prior range -- a thin
    wrapper over sensitivity.to_unit_scale (the single definition of the log/linear rule)."""
    return float(S.to_unit_scale(v, p, logp, lo, hi))


def emit_posterior(ctx, d, stem, accepted, logp, lo, hi, seed):
    """One ABC posterior for a given acceptance set: write the raw accepted sample (corner-plot
    fodder), and -- if the set is large enough to support one -- the per-parameter posterior table
    (mode/median/q10/q90 + entropy vs its null) and the identifiability figure. Returns the
    abc_entropy table, or None when no posterior is measurable.

    An acceptance set below cfg.min_accept_entropy gets its sample written and nothing else. The
    entropy of a handful of draws is not a weak measurement, it is not a measurement: at n=3 the
    statistic can only take three values, so every parameter necessarily lands on its null's min
    or max and the resulting figure is a picture of the sample size. Reporting the count and
    stopping is the honest move, and the count is itself the finding.
    """
    accepted.to_csv(d / f"accepted_{stem}.tsv", sep="\t", index=False)
    n = int(len(accepted))
    if n < int(ctx.cfg.min_accept_entropy):
        pd.DataFrame(columns=POSTERIOR_COLS).to_csv(d / f"posterior_{stem}.tsv", sep="\t", index=False)
        return None
    ent = S.abc_entropy(accepted, ctx.df_params, ctx.changing,
                        n_null=int(ctx.cfg.n_entropy_null), seed=seed)
    spec = S.sloppy_spectrum(accepted, ctx.changing, logp, lo, hi,
                             prior_df=ctx.df_params, seed=seed)   # PCA of THIS ensemble, vs the prior
    ent["concordance"] = _concordance(ent, spec, ctx.changing)   # marginals vs the PCA, per set
    ent.to_csv(d / f"posterior_{stem}.tsv", sep="\t", index=False)
    return ent


class PosteriorStage(Stage):
    """C4 — one ABC posterior PER ACCEPTANCE SET.

    A set is named by its members, never by what it happens to be here: `dlc`, `dle`, `4c2h`,
    `4c4h` are the four observables on their own; `dlc+dle` and `4c2h+4c4h` are the two natural
    pairs; `all` is every observable and is written only when the set really is all of them. Only
    the observables given exist here: DLC alone (or DLE alone) has its own set and no `dlc+dle`. A
    combination accepts theta that each member accepts on its own (the conjunction of boxes), which
    is the strict reading -- the summed-chi^2 region lives in jointfit.

    Per set and per parameter: mode / median / q10-q90, plus the normalised marginal entropy with
    its finite-sample null and z-score (z <= -3 = pinned), and that ensemble's covariance PCA for
    the constrained-COMBINATION view the marginals miss. accepted_*.tsv is the raw sample.

    Keeping every set is the point, not redundancy: which parameters get pinned CHANGES with the
    set, and reading one parameter across the sets is what says which experiment carries the
    constraint (figures.constraint_map). A thin set is a stronger constraint but a weaker
    measurement, so its count is reported next to it and no entropy is written below
    cfg.min_accept_entropy.
    """
    name = "posterior"

    def _sets(self, ctx) -> Dict[str, List[str]]:
        """tag -> members: every observable given on its own, then the named combinations
        (jointfit's), so a run on DLC alone or DLE alone has no dlc+dle set to fake."""
        sets = {t: [t] for t in _observables(ctx)}
        sets.update({name: members for name, members in _named_sets(ctx)})
        return sets

    def _tags(self, ctx):
        return tuple(self._sets(ctx))

    def requires(self, ctx):
        return _requires_scores(ctx)

    def produces(self, ctx):
        return [f"{self.name}/posterior_{t}_{x}.tsv" for x in ctx.donors for t in self._tags(ctx)]

    def run(self, ctx):
        if not ctx.changing:
            raise ValueError("posterior needs >=1 varying design parameter")
        d = ctx.stage_dir(self.name)
        q = float(ctx.cfg.accept_quantile)
        n_chrom = len(ctx.grid4c.chroms) if ctx.grid4c else 0
        thr = {**{t: SC.accept(e, quantile=q) for t, e in ctx.curves.items()},
               **{ch["tag"]: FC.acceptance(n_chrom, quantile=q) for ch in ctx.fourc_channels}}
        logp = set(dsg.LOG_PARAMS)
        lo = {p: float(ctx.df_params[p].min()) for p in ctx.changing}
        hi = {p: float(ctx.df_params[p].max()) for p in ctx.changing}
        seed = ctx.cfg.stage_seed(self.name)
        # a set's mask is the conjunction of its members', and 'all' is spelled out from the
        # members rather than special-cased, so the name and the mask cannot disagree
        members = self._sets(ctx)
        summary, tags = {}, tuple(members)

        for donor in ctx.donors:
            m = _merge_scores(ctx, donor).merge(ctx.df_params[["uid"] + ctx.changing],
                                                on="uid", how="inner")
            single = {k: m[f"d_{k}"] <= v for k, v in thr.items()}
            masks = {t: np.logical_and.reduce([single[k].to_numpy() for k in members[t]])
                     for t in tags}
            ents = {}
            for tag in tags:
                acc = m[masks[tag]].reset_index(drop=True)
                key = f"{donor}:{tag}" if len(ctx.donors) > 1 else tag
                summary[key] = int(len(acc))
                ents[tag] = emit_posterior(ctx, d, f"{tag}_{donor}", acc, logp, lo, hi, seed)
            if ents.get("dlc") is not None and ents.get("dle") is not None:
                self._write_preference(ctx, d, donor, ents, logp, lo, hi)
        thin = [k for k, v in summary.items() if v < int(ctx.cfg.min_accept_entropy)]
        note = (f"  ·  no entropy for {', '.join(thin)} (< {ctx.cfg.min_accept_entropy} accepted)"
                if thin else "")
        return StageResult("ABC accepted — " + " · ".join(f"{k}:{v}" for k, v in summary.items()) + note,
                           {f"n_accept_{k}": v for k, v in summary.items()})

    def _write_preference(self, ctx, d, donor, ents, logp, lo, hi):
        """Do the two curve experiments, fitted SEPARATELY, prefer the same theta? Read this next
        to fit/fit_sensitivity, which asks the same of every sim rather than of the accepted
        ones: a posterior median over a small accepted set is fragile (on X1's 26 DLE-accepted sims
        the marginal median of k_dext was 0.5 while the best fit sat at 0.09), so where the two
        disagree, trust the one built on the whole design."""
        md = ents["dlc"].set_index("param")["post_median"]
        me = ents["dle"].set_index("param")["post_median"]
        rows = [{"param": p,
                 "dlc_pos": _norm_pos(p, md[p], logp, lo, hi),
                 "dle_pos": _norm_pos(p, me[p], logp, lo, hi),
                 "dlc_val": float(md[p]), "dle_val": float(me[p])} for p in ctx.changing]
        for r in rows:
            r["gap"] = abs(r["dlc_pos"] - r["dle_pos"])
        pd.DataFrame(sorted(rows, key=lambda r: r["gap"], reverse=True)).to_csv(
            d / f"preference_dlc_vs_dle_{donor}.tsv", sep="\t", index=False)


# --------------------------------------------------------------------------- #
# figures (presentation only: gathers the bundle, analysis.figures does the drawing)
# --------------------------------------------------------------------------- #

class _FiguresStage(Stage):
    """Every figure of one analysis, each into the folder of the stage it comes from.

    This stage GATHERS; it does not draw. It reads back what the analysis stages wrote, packs it
    into one plain dict (the bundle), and hands that to analysis.figures.render_all, which writes
    one file per figure named after what it shows. Nothing a stage decided is re-derived, so a
    figure cannot disagree with the table beside it.

    Runs last, gates nothing, requires nothing: whatever the earlier stages happen to have written
    is drawn and the rest is skipped. `-s figures --recompute` redraws everything from the cached
    tables in seconds, which is what makes iterating on a figure cheap.
    """
    name = "figures"
    layout: Dict = {}

    def run(self, ctx):
        made = FIG.render_all(self._bundle(ctx), ctx.out, self.layout)
        by_stage: Dict[str, int] = {}
        for p in made:
            k = p.split("/", 1)[0] if "/" in p else ctx.out.name
            by_stage[k] = by_stage.get(k, 0) + 1
        return StageResult(f"{len(made)} figure(s) — "
                           + " · ".join(f"{k}:{v}" for k, v in sorted(by_stage.items())),
                           {"n_figures": len(made),
                            **{f"n_figures_{k}": v for k, v in by_stage.items()}})

    def _bundle(self, ctx) -> Dict:
        raise NotImplementedError


class ImportanceFiguresStage(_FiguresStage):
    """The importance figures, next to the tables they draw. Recomputes one thing, a pure function
    of a file on disk: the model-free main effects (a groupby on the metrics table)."""
    layout = FIG.IMPORTANCE_LAYOUT

    def _bundle(self, ctx) -> Dict:
        D: Dict = {"dt_min": self._dt_min(ctx)}
        imp_p = ctx.out / "importance_table.tsv"
        try:
            imp = pd.read_csv(imp_p, sep="\t")
        except FileNotFoundError:               # no stage output
            imp = None
        if imp is not None and not imp.empty:                    # too few sims: nothing to draw
            D["imp"] = imp
            D["params"] = order_params(imp)
            D["targets"] = order_targets(imp)
            D["effects"] = self._main_effects(ctx, ctx.out, D["targets"])
        return D

    def _dt_min(self, ctx):
        """The batch's timestep in MINUTES, so the event-time metrics (stored as timestep counts)
        can be drawn in minutes. None when the batch does not agree on one dt, in which case the
        figures say timesteps instead of printing a wrong minute axis."""
        if "dt" not in ctx.df_params.columns:
            return None
        vals = ctx.df_params["dt"].dropna().unique()
        return float(vals[0]) / 60.0 if len(vals) == 1 else None

    def _main_effects(self, ctx, beh, targets):
        """The model-free marginals. Recomputed rather than cached: it is a groupby on the metrics
        table sitting next to it, and caching a derived table only creates a second thing that can
        go stale."""
        df = pd.read_csv(beh / "metrics_table.tsv", sep="\t", dtype={"uid": str})
        if not all(p in df.columns for p in ctx.changing):
            df = df.merge(ctx.df_params[["uid"] + ctx.changing], on="uid", how="inner")
        return S.main_effects(df, ctx.changing, targets, seed=ctx.cfg.stage_seed(self.name))



class CalibrationFiguresStage(_FiguresStage):
    """The calibration figures, each into the folder of the stage it comes from (fit/, noisefloor/,
    jointfit/, posterior/). Recomputes one thing: the accepted ensemble's PCA (the posterior stage
    writes the entropies but not the eigenvectors). The only raw-simulation access is the handful
    of best-fitting sims whose curves the overlay figures draw -- a targeted load of cfg.top_n sims,
    not a stream of the batch."""
    layout = FIG.CALIBRATION_LAYOUT

    def _bundle(self, ctx) -> Dict:
        """Everything the panels can draw, in one dict. A missing piece is left out rather than
        faked: each panel declares what it needs and is skipped when it is absent, so a partial
        pipeline still produces every panel it legitimately can."""
        donor = ctx.donors[0]
        cal = ctx.out / "fit"
        logp = set(dsg.LOG_PARAMS)
        D: Dict = {"logp": logp, "top_k": int(ctx.cfg.nf_top_k),
                   "lo": {p: float(ctx.df_params[p].min()) for p in ctx.changing},
                   "hi": {p: float(ctx.df_params[p].max()) for p in ctx.changing}}

        D["fourc"], D["fourc_joint"] = self._fourc(ctx, cal)
        if ctx.fourc_channels:      # the WT profile each 4C grid is drawn against
            D["fourc_exp"] = {ch["tag"]: {"hour": f"{int(ch['hour'])} h", "perc": ch["exp"].perchrom,
                                          "intra": float(ch["exp"].intra), "chroms": ctx.grid4c.chroms}
                              for ch in ctx.fourc_channels}
        fits = self._best_fits(ctx, cal, donor)
        if fits:
            D["fits"] = fits
        # each curve given is drawn on its own; the dlc-vs-dle geometry only when both are
        D.update({f"exp_{t}": e for t, e in ctx.curves.items()
                  if (cal / f"{t}_scores_{donor}.tsv").exists()})
        nf_p = ctx.out / "noisefloor/noise_floor.tsv"
        if nf_p.exists():
            D["nf"] = pd.read_csv(nf_p, sep="\t", dtype={"uid": str})
        joint = self._joint(ctx, donor)
        if joint is not None:
            D["joint"] = joint
        if (ctx.out / f"jointfit/pareto_{donor}.tsv").exists():
            D["cascade"] = self._cascade(ctx, donor)
        D["fit_imp"] = self._fit_imp(cal, donor)

        D.update(self._posterior(ctx, donor, logp, D["lo"], D["hi"]))
        return D

    def _best_fits(self, ctx, cal, donor):
        """The top-n fits the fit grids draw, for EVERY pair of scored channels, exactly as
        the fit stage scored them: the DLC curve is smoothed and taken at the crosslinker its own
        argmin picked, the DLE curve is raw (its score is knob-free), a 4C profile is the
        per-chromosome share after the donor is neutralised, at that channel's timepoint.

        Returns {(drawn, picker): [fit, ...]}: the `drawn` channel's curve or profile of each of
        the top-n sims of the `picker` channel, in picker order. drawn == picker is the channel's
        own top-n; every other pair is a CROSS view, what one experiment makes of the candidates
        another one likes. The rankings rarely agree, and this is the direct look at why.

        Each fit carries its IDENTITY (rank and score in the channel drawn, uid, crosslinker for
        DLC, intra share for 4C), which is what makes a grid actionable: the uid is the first
        column of the channel's *_scores*.tsv, so a fit that looks wrong can be tracked down and
        dropped by hand. A cross fit also carries `picked_rank`, its rank in the picker channel,
        which fixes its panel order so panel i lines up with panel i of the picker's own grid."""
        n, k = int(ctx.cfg.top_n), int(ctx.cfg.k_smoothing)
        tables = {}                                   # channel -> (score table, distance column)
        for t in ctx.curves:
            tables[t] = (cal / f"{t}_scores_{donor}.tsv", f"d_{t}")
        for ch in ctx.fourc_channels:
            tables[ch["tag"]] = (cal / f"{ch['tag']}_scores.tsv", f"d_{ch['tag']}")
        tables = {t: (p, c) for t, (p, c) in tables.items() if p.exists()}
        if not tables:
            return {}
        rank, rows, top = {}, {}, {}
        for tag, (p, col) in tables.items():
            t = (pd.read_csv(p, sep="\t", dtype={"uid": str})
                 .sort_values(col, kind="mergesort").reset_index(drop=True))
            rank[tag] = {str(u): i + 1 for i, u in enumerate(t["uid"])}   # rank = sorted position
            top[tag] = [str(u) for u in t["uid"].head(n)]
            rows[tag] = t.set_index("uid")
        # one read per sim, for every channel at once: a uid in several top-n lists loads once
        what = (["dlc"] if "dlc" in tables else []) + (["ecdf"] if "dle" in tables else []) \
            + (["4c"] if any(t not in ("dlc", "dle") for t in tables) else [])
        sims = {u: _load(ctx, u, what, donor) for u in dict.fromkeys(u for t in top for u in top[t])}
        fourc_row = {ch["tag"]: int(ch["row"]) for ch in ctx.fourc_channels}

        def fit(tag, uid):
            """uid's curve/profile in channel `tag`, as the fit stage scored it; None when absent."""
            if uid not in rank[tag]:
                return None
            r, sim = rows[tag].loc[uid], sims[uid]
            f = {"rank": rank[tag][uid], "uid": uid, "score": float(r[tables[tag][1]])}
            if tag == "dlc":
                m = (sim.dlc or {}).get(donor) or {}
                xc = int(r["crosslinker"])
                if xc not in m:
                    return None
                raw = np.asarray(m[xc], float)
                f.update(xc=xc, curve=SC.smooth(raw, k), raw=raw if k > 0 else None)
            elif tag == "dle":
                c = (sim.ecdf or {}).get(f"{donor}_t_1st_dext")
                if c is None:
                    return None
                f.update(curve=np.asarray(c, float), raw=None)
            else:
                i = fourc_row[tag]
                if sim.fourc is None or i >= sim.fourc.shape[0]:
                    return None
                pc = FC.perchrom_intra(sim.fourc[i], ctx.grid4c, k=ctx.cfg.fourc_donor_neighbours)
                if pc is None:
                    return None
                f.update(perc=np.asarray(pc[0], float), intra=float(pc[1]))
            return f

        fits = {}
        for picker in tables:
            for drawn in tables:
                fl = []
                for u in top[picker]:
                    f = fit(drawn, u)
                    if f is None:
                        continue
                    if drawn != picker:
                        f["picked_rank"] = rank[picker][u]
                    fl.append(f)
                fits[(drawn, picker)] = fl
        return fits

    def _fourc(self, ctx, cal):
        """Per 4C timepoint, the entry of its OWN best sim; plus, when every timepoint is scored,
        the entries of the one sim minimising the SUM of the 4C chi^2 (-> fourc_joint). Each
        timepoint's chi^2 is over the same 16 shares at the same scale, so the sum is the joint
        4C distance, exactly as d_dlc + d_dle is for the curves."""
        tables = {}
        for ch in ctx.fourc_channels:
            p = cal / f"{ch['tag']}_scores.tsv"
            if p.exists():
                tables[ch["tag"]] = pd.read_csv(p, sep="\t", dtype={"uid": str})
        own = []
        for ch in ctx.fourc_channels:
            t = tables.get(ch["tag"])
            if t is None:
                continue
            best = t.sort_values(f"d_{ch['tag']}").iloc[0]
            e = self._fourc_entry(ctx, ch, t, str(best["uid"]), float(best[f"d_{ch['tag']}"]))
            if e is not None:
                own.append(e)
        joint = []
        if len(tables) > 1 and len(tables) == len(ctx.fourc_channels):
            m = None
            for tag, t in tables.items():
                s = t[["uid", f"d_{tag}"]]
                m = s if m is None else m.merge(s, on="uid", how="inner")
            d = m[[f"d_{tag}" for tag in tables]]
            m = m.assign(d_sum=d.sum(axis=1))[np.isfinite(d).all(axis=1)]
            if len(m):
                best = m.sort_values("d_sum").iloc[0]
                for ch in ctx.fourc_channels:
                    e = self._fourc_entry(ctx, ch, tables[ch["tag"]], str(best["uid"]),
                                          float(best[f"d_{ch['tag']}"]))
                    if e is None:
                        joint = []
                        break
                    joint.append({**e, "d_sum": float(best["d_sum"])})
        return own, joint

    def _fourc_entry(self, ctx, ch, t, uid, score):
        tag = ch["tag"]
        sim = L.load_simulation(uid=uid, batch_dir=os.path.dirname(ctx.sim_dirs[uid]),
                                filament=ctx.filament, donors=ctx.donors, what=["4c"],
                                strict=False)
        if sim.fourc is None or int(ch["row"]) >= sim.fourc.shape[0]:
            return None
        pc = FC.perchrom_intra(sim.fourc[int(ch["row"])], ctx.grid4c,
                               k=ctx.cfg.fourc_donor_neighbours)
        if pc is None:
            return None
        sim_perc, intra_sim = pc
        return {"tag": tag, "hour": f"{int(ch['hour'])} h", "uid": uid, "score": score,
                "exp_perc": ch["exp"].perchrom, "sim_perc": sim_perc,
                "chroms": ctx.grid4c.chroms, "intra_exp": float(ch["exp"].intra),
                "intra_sim": float(intra_sim),
                "intra_batch": t[f"intra_{tag}"].to_numpy(float)}

    def _joint(self, ctx, donor):
        """The dlc-vs-dle acceptance geometry: a 2-D picture, so only when BOTH curves are given."""
        p = ctx.out / f"jointfit/pareto_{donor}.tsv"
        if ctx.exp_dlc is None or ctx.exp_dle is None or not p.exists():
            return None
        table = pd.read_csv(p, sep="\t", dtype={"uid": str})
        if not {"d_dlc", "d_dle"} <= set(table.columns):   # jointfit last ran on one curve only
            return None
        q = float(ctx.cfg.accept_quantile)
        return {"table": table,
                "acc_dlc": SC.accept(ctx.exp_dlc, quantile=q),
                "acc_dle": SC.accept(ctx.exp_dle, quantile=q),
                "acc_joint": SC.accept_joint(ctx.exp_dlc, ctx.exp_dle, quantile=q),
                "n_dlc": int(len(ctx.exp_dlc)), "n_dle": int(len(ctx.exp_dle))}

    def _cascade(self, ctx, donor):
        """The acceptance counts, read back off the columns jointfit wrote rather than recounted,
        so the figure and the run manifest cannot drift apart. Every row names its observables.

        Each row carries its TAG as well as its label, so the figure colours by observable without
        parsing display text (which silently greyed every 4C row when it did)."""
        m = pd.read_csv(ctx.out / f"jointfit/pareto_{donor}.tsv", sep="\t", dtype={"uid": str})
        rows = [(f"all {len(ctx.sim_dirs)} $\\theta$", len(ctx.sim_dirs), None)]
        for k in ["dlc", "dle"] + [ch["tag"] for ch in ctx.fourc_channels]:
            if f"in_{k}" in m.columns:
                rows.append((f"{set_label(k)} alone", int(m[f"in_{k}"].sum()), k))
        for c in [c for c in m.columns if c.startswith("in_each_")]:
            tag = c[len("in_each_"):]
            rows.append((set_label(tag), int(m[c].sum()), tag))
        return rows

    def _fit_imp(self, cal, donor):
        parts = [pd.read_csv(cal / f, sep="\t") for f in
                 (f"fit_sensitivity_{donor}.tsv", "fit_sensitivity_4c.tsv") if (cal / f).exists()]
        return pd.concat(parts, ignore_index=True) if parts else None

    def _posterior(self, ctx, donor, logp, lo, hi):
        """Loads EVERY acceptance set, not one. The constraint map is the whole point: which
        parameters get pinned changes with the set, so reading one parameter across the sets is
        what says which observable carries the constraint.

        The headline marginals, spectrum and pinned densities still come from ONE set, the
        strictest that supports a posterior (all -> dlc+dle -> any other combination -> each
        observable alone, dlc first). A thinner set is a stronger constraint, so falling back is a
        loss, and the tag used is put in the bundle for the caption.

        Only the sets of THIS run's observables are read: a posterior left on disk by a run with
        another set of experiments (a dlc+dle from before DLE was dropped) is not drawn."""
        post = ctx.out / "posterior"
        sets = PosteriorStage()._sets(ctx)
        ents, n_accept = {}, {}
        for f in sorted(post.glob(f"posterior_*_{donor}.tsv")):
            tag = f.name[len("posterior_"):-len(f"_{donor}.tsv")]
            if tag not in sets:
                continue
            e = pd.read_csv(f, sep="\t")
            if len(e):
                ents[tag] = e
                n_accept[tag] = int(e["n_accept"].iloc[0])
        D: Dict = {"ents": ents, "n_accept": n_accept} if ents else {}
        combos = [t for t in sets if len(sets[t]) > 1]
        order = list(dict.fromkeys([t for t in ("all", "dlc+dle") if t in sets] + combos
                                   + [t for t in sets if len(sets[t]) == 1]))
        for tag in order:
            fa = post / f"accepted_{tag}_{donor}.tsv"
            if tag not in ents or not fa.exists():
                continue
            acc = pd.read_csv(fa, sep="\t", dtype={"uid": str})
            ent = ents[tag]
            D.update({"posterior_tag": tag, "ent": ent, "accepted": acc,
                      "spec": S.sloppy_spectrum(acc, ctx.changing, logp, lo, hi,
                                                prior_df=ctx.df_params,
                                                seed=ctx.cfg.stage_seed(self.name)),
                      "pinned": [{"param": p, "prior": ctx.df_params[p].to_numpy(float),
                                  "post": acc[p].to_numpy(float)}
                                 for p in ent[ent["constrained"]]["param"].tolist()[:]]})
            break
        pref = post / f"preference_dlc_vs_dle_{donor}.tsv"
        if pref.exists():
            D["pref"] = pd.read_csv(pref, sep="\t").to_dict("records")
        return D


# The two analyses, each in dependency = narrative order. Stage names are unique within one.
IMPORTANCE_STAGES = [ImportanceStage, ImportanceFiguresStage]
CALIBRATION_STAGES = [FitStage, NoiseFloorStage, JointFitStage, PosteriorStage,
                      CalibrationFiguresStage]
