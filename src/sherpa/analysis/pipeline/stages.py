"""The five analysis stages -- the run/ Simulation analogue. Each Stage is THIN: it streams
or reads, calls the pure score/metrics/sensitivity functions, draws via figures, and writes
its folder. No analysis math lives here. Each declares requires/produces (a real dependency
check) and returns a StageResult (summary + trust numbers for the manifest).

Order = dependency order = the talk outline:
  behaviour -> calibrate -> noisefloor -> jointfit -> posterior
(calibrate before noisefloor: the floor is measured AT the best fits, so they must exist
first; jointfit and posterior both consume the floor -- jointfit filters in distance space,
posterior is the ABC posterior over theta).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd

import sherpa.utils as utils
import sherpa.analysis.io.loader as L
from sherpa.analysis.io.mapreduce import stream_map_reduce
from sherpa.analysis.pipeline import metrics as M, score as SC, sensitivity as S, figures as F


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
    """Per donor: the two distances-to-WT (score.py), best crosslinker for DLC. One row each."""
    out = []
    for donor in ctx["donors"]:
        curves = (sim.dlc or {}).get(donor)
        dle = (sim.ecdf or {}).get(f"{donor}_t_recombination")
        if not curves or dle is None:
            continue
        d_dlc, xc = SC.score_dlc(curves, ctx["exp_dlc"], sd_floor_frac=ctx["sd_floor_frac"],
                                 allowed_xc=ctx.get("allowed_xc"), k_smoothing=ctx.get("k_smoothing", 0))
        d_dle = SC.score_dle(dle, ctx["exp_dle"])
        out.append({"uid": sim.uid, "donor": donor, "d_dlc": float(d_dlc),
                    "d_dle": float(d_dle), "crosslinker": int(xc)})
    return out


def _load(ctx, uid, what, donor):
    return L.load_simulation(uid=uid, batch_dir=os.path.dirname(ctx.sim_dirs[uid]),
                             filament=ctx.filament, donors=[donor], what=what, strict=False)


# --------------------------------------------------------------------------- #
# S1 — behaviour (validation)
# --------------------------------------------------------------------------- #

class BehaviourStage(Stage):
    name = "behaviour"

    def produces(self, ctx):
        return [f"{self.name}/metrics_table.tsv", f"{self.name}/importance_table.tsv"]

    def run(self, ctx):
        d = ctx.stage_dir(self.name)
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
                n_threads=ctx.cfg.n_threads, desc="[behaviour]")
            n_drop = int(df.attrs.get("n_failed", 0))   # sims that failed to load
            df.to_csv(table_p, sep="\t", index=False)
        if not all(p in df.columns for p in ctx.changing):
            df = df.merge(ctx.df_params[["uid"] + ctx.changing], on="uid", how="inner")
        targets = [m for fam in M.KEY_METRICS_FAMILIES.values() for m in fam if m in df.columns]
        seed = ctx.cfg.stage_seed(self.index)
        it = S.importance_table(df, ctx.changing, targets, ctx.cfg, seed=seed)
        it.to_csv(d / "importance_table.tsv", sep="\t", index=False)
        F.importance_panel(it, d / "importance_panels.pdf")
        F.main_effects(S.main_effects(df, ctx.changing, targets, seed=seed),
                       ctx.changing, targets, d / "main_effects.pdf")
        if ctx.cfg.explain and len(it):                       # opt-in SHAP + 2-way PDP deep-dives
            trusted = (it[it["trusted"]].drop_duplicates("target")
                       .sort_values("cv_r2", ascending=False)["target"].tolist())
            S.explain(df, ctx.changing, trusted, ctx.cfg, d / "explain.pdf")
        n_trust = int(it.groupby("target")["trusted"].first().sum()) if len(it) else 0
        return StageResult(f"{len(df)} sims · {len(targets)} targets · {n_trust} trusted",
                           {"n_targets": len(targets), "n_trusted": n_trust, "n_dropped": n_drop})


# --------------------------------------------------------------------------- #
# S2 — calibrate (per experiment, never combined)
# --------------------------------------------------------------------------- #

class CalibrateStage(Stage):
    name = "calibrate"

    def produces(self, ctx):
        # one pair of score files PER donor (run() loops every donor), so the
        # orchestrator's skip-if-exists check covers all of them, not just the first.
        return [f"{self.name}/dlc_scores_{x}.tsv" for x in ctx.donors] + \
               [f"{self.name}/dle_scores_{x}.tsv" for x in ctx.donors]

    def run(self, ctx):
        if ctx.exp_dlc is None or ctx.exp_dle is None:
            raise ValueError("calibrate needs --dlc and --dle experimental curves")
        d = ctx.stage_dir(self.name)
        uids = sorted(set(ctx.df_params["uid"]) & set(ctx.sim_dirs))
        scores = stream_map_reduce(
            sim_dirs={u: ctx.sim_dirs[u] for u in uids}, filament=ctx.filament, donors=ctx.donors,
            what=["dlc", "ecdf"], reduce_fn=reduce_scores,
            ctx={"donors": ctx.donors, "exp_dlc": ctx.exp_dlc, "exp_dle": ctx.exp_dle,
                 "sd_floor_frac": ctx.cfg.sd_floor_frac, "allowed_xc": ctx.cfg.allowed_xc,
                 "k_smoothing": ctx.cfg.k_smoothing},
            n_threads=ctx.cfg.n_threads, desc="[calibrate]")
        n_drop = int(scores.attrs.get("n_failed", 0))   # sims that failed to load
        # Attach each sim's input design parameters (the θ that varies across the batch) so every
        # score row carries the θ that produced it -> the score TSVs are self-contained for fitting.
        if ctx.changing:
            scores = scores.merge(ctx.df_params[["uid"] + ctx.changing], on="uid", how="left")
        best = {}
        for donor, g in scores.groupby("donor"):
            g.sort_values("d_dlc")[["uid", "d_dlc", "crosslinker"] + ctx.changing].to_csv(
                d / f"dlc_scores_{donor}.tsv", sep="\t", index=False)
            g.sort_values("d_dle")[["uid", "d_dle"] + ctx.changing].to_csv(
                d / f"dle_scores_{donor}.tsv", sep="\t", index=False)
            best[donor] = (float(g["d_dlc"].min()), float(g["d_dle"].min()))
            self._overlay(ctx, d, donor, g)
        b0 = best[ctx.donors[0]]
        return StageResult(f"{len(scores)} scores · best DLC={b0[0]:.3f} DLE={b0[1]:.3f}",
                           {"best_dlc": b0[0], "best_dle": b0[1], "n_dropped": n_drop})

    def _overlay(self, ctx, d, donor, g):
        top_n = int(ctx.cfg.top_n)
        k = int(ctx.cfg.k_smoothing)
        dlc_curves, dlc_raw, dlc_labels = [], [], []
        for _, r in g.nsmallest(top_n, "d_dlc").iterrows():
            sim = _load(ctx, r["uid"], ["dlc"], donor)
            m = (sim.dlc or {}).get(donor) or {}
            xc = int(r["crosslinker"])
            if xc in m:
                raw = np.asarray(m[xc], float)
                dlc_raw.append(raw)
                dlc_curves.append(SC._smooth(raw, k))   # the curve the chi^2 actually scored
                dlc_labels.append(f"{str(r['uid'])[:6]}  chi2={r['d_dlc']:.2f}  xc={xc}")
        dle_curves, dle_labels = [], []
        for _, r in g.nsmallest(top_n, "d_dle").iterrows():
            sim = _load(ctx, r["uid"], ["ecdf"], donor)
            c = (sim.ecdf or {}).get(f"{donor}_t_recombination")
            if c is not None:
                dle_curves.append(np.asarray(c, float))   # DLE is not smoothed (Wasserstein, knob-free)
                dle_labels.append(f"{str(r['uid'])[:6]}  d={r['d_dle']:.3f}")
        if dlc_curves:
            raw_under = dlc_raw if k > 0 else None         # underlay the raw curve only when smoothing is on
            F.bestfit_overlay(dlc_curves, ctx.exp_dlc, d / f"bestfit_dlc_{donor}.pdf", channel="DLC")
            F.bestfit_grid(dlc_curves, ctx.exp_dlc, d / f"bestfit_dlc_grid_{donor}.pdf",
                           channel="DLC", labels=dlc_labels, raw_curves=raw_under)
        if dle_curves:
            F.bestfit_overlay(dle_curves, ctx.exp_dle, d / f"bestfit_dle_{donor}.pdf", channel="DLE")
            F.bestfit_grid(dle_curves, ctx.exp_dle, d / f"bestfit_dle_grid_{donor}.pdf",
                           channel="DLE", labels=dle_labels)


# --------------------------------------------------------------------------- #
# S3 — noise floor (bootstrap lower bound; the re-run floor is a separate plan/reduce)
# --------------------------------------------------------------------------- #

class NoiseFloorStage(Stage):
    name = "noisefloor"

    def requires(self, ctx):
        return [f"calibrate/dlc_scores_{ctx.donors[0]}.tsv"]

    def produces(self, ctx):
        return [f"{self.name}/noise_floor.tsv", f"{self.name}/floor.tsv"]

    def run(self, ctx):
        top_k = int(ctx.cfg.nf_top_k)
        n_boot = int(ctx.cfg.nf_n_boot)
        d = ctx.stage_dir(self.name)
        cal = ctx.out / "calibrate"
        rng = np.random.default_rng(ctx.cfg.stage_seed(self.index))
        q = float(ctx.cfg.noise_quantile)
        rows = []
        pools = {}           # objective -> list of bootstrap arrays over the top_k best fits
        observed_best = {}   # objective -> smallest observed score (figure marker only)
        for donor in ctx.donors:
            dlc = pd.read_csv(cal / f"dlc_scores_{donor}.tsv", sep="\t", dtype={"uid": str})
            dle = pd.read_csv(cal / f"dle_scores_{donor}.tsv", sep="\t", dtype={"uid": str})
            for _, r in dlc.nsmallest(top_k, "d_dlc").iterrows():
                b = self._boot_dlc(ctx, donor, r["uid"], int(r["crosslinker"]), n_boot, rng)
                if b is not None:
                    rows.append({"donor": donor, "objective": "DLC", "uid": r["uid"],
                                 "score_observed": float(r["d_dlc"]), **_band(b)})
                    pools.setdefault("DLC", []).append(b)
                    observed_best["DLC"] = min(observed_best.get("DLC", np.inf), float(r["d_dlc"]))
            for _, r in dle.nsmallest(top_k, "d_dle").iterrows():
                b = self._boot_dle(ctx, donor, r["uid"], n_boot, rng)
                if b is not None:
                    rows.append({"donor": donor, "objective": "DLE", "uid": r["uid"],
                                 "score_observed": float(r["d_dle"]), **_band(b)})
                    pools.setdefault("DLE", []).append(b)
                    observed_best["DLE"] = min(observed_best.get("DLE", np.inf), float(r["d_dle"]))
        pd.DataFrame(rows).to_csv(d / "noise_floor.tsv", sep="\t", index=False)
        # The floor is the q-quantile of the POOLED bootstrap of the top_k best fits, so nf_top_k
        # genuinely sets how many good fits define the noise band: more fits -> broader pool ->
        # higher (more lenient) floor. ONE value feeds both the figure and the jointfit box (floor.tsv).
        panels, floors, nsamp = {}, {}, {}
        for obj, arrs in pools.items():
            pool = np.concatenate(arrs)
            floors[obj] = float(np.quantile(pool, q))
            nsamp[obj] = int(pool.size)
            panels[obj] = {"samples": pool, "observed": observed_best[obj], "floor": floors[obj]}
        F.noise_floor(panels, d / "noise_floor.pdf", quantile=q)
        pd.DataFrame([{"objective": o, "floor": floors[o], "quantile": q,
                       "n_fits": len(pools[o]), "n_samples": nsamp[o]} for o in floors],
                     columns=["objective", "floor", "quantile", "n_fits", "n_samples"]
                     ).to_csv(d / "floor.tsv", sep="\t", index=False)
        return StageResult("floors (q%d, top_k=%d): " % (int(q * 100), top_k)
                           + " ".join(f"{k}={v:.3f}" for k, v in floors.items()),
                           {f"floor_{k.lower()}": v for k, v in floors.items()})

    def _boot_dlc(self, ctx, donor, uid, xc, n_boot, rng):
        sim = _load(ctx, uid, ["dlc_raw"], donor)
        mat = (sim.dlc_raw or {}).get(donor)
        if mat is None or getattr(mat, "ndim", 0) != 2:
            return None
        n = mat.shape[0]
        P = mat.astype(np.float32)
        if xc > 1:
            P /= np.float32(xc); np.minimum(P, np.float32(1.0), out=P)
        W = rng.multinomial(n, np.full(n, 1.0 / n), size=int(n_boot)).astype(np.float32)
        curves = (W @ P) / np.float32(n)
        return np.array([SC.score_dlc_curve(curves[i], ctx.exp_dlc, sd_floor_frac=ctx.cfg.sd_floor_frac,
                                            k_smoothing=ctx.cfg.k_smoothing)
                         for i in range(curves.shape[0])])

    def _boot_dle(self, ctx, donor, uid, n_boot, rng):
        sim = _load(ctx, uid, ["ecdf"], donor)
        curve = (sim.ecdf or {}).get(f"{donor}_t_recombination")
        if curve is None:
            return None
        curve = np.asarray(curve, float)
        n = int(ctx.n_cells)
        # The recomb ECDF is a per-cell CDF (<= 1 recombination per cell). Rebuild the
        # per-cell recombination timepoints from its increments, pad with the cells that
        # never recombine (plateau < 1), then bootstrap at the CELL level: resample n
        # cells and recompute the ECDF. Captures the cell-level sampling noise.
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
            vals.append(SC.score_dle(new, ctx.exp_dle))
        return np.array(vals)


def _band(scores):
    return {"n_boot": int(scores.size), "boot_median": float(np.median(scores)),
            "boot_q05": float(np.quantile(scores, 0.05)), "boot_q95": float(np.quantile(scores, 0.95)),
            "boot_std": float(np.std(scores))}


# --------------------------------------------------------------------------- #
# S4 — joint fit (the headline)
# --------------------------------------------------------------------------- #

class JointFitStage(Stage):
    name = "jointfit"

    def requires(self, ctx):
        return [f"calibrate/dlc_scores_{ctx.donors[0]}.tsv", "noisefloor/floor.tsv"]

    def produces(self, ctx):
        return [f"{self.name}/pareto_{x}.tsv" for x in ctx.donors]

    def run(self, ctx):
        d = ctx.stage_dir(self.name)
        fl = pd.read_csv(ctx.out / "noisefloor" / "floor.tsv", sep="\t").set_index("objective")["floor"]
        f_dlc, f_dle = float(fl.get("DLC", np.nan)), float(fl.get("DLE", np.nan))
        r = float(ctx.cfg.good_radius)
        n_box_total, n_good_total = 0, 0
        for donor in ctx.donors:
            cal = ctx.out / "calibrate"
            dlc = pd.read_csv(cal / f"dlc_scores_{donor}.tsv", sep="\t", dtype={"uid": str})[["uid", "d_dlc"]]
            dle = pd.read_csv(cal / f"dle_scores_{donor}.tsv", sep="\t", dtype={"uid": str})[["uid", "d_dle"]]
            m = dlc.merge(dle, on="uid")
            m["is_pareto"] = pareto_mask_minimize(m, "d_dlc", "d_dle")
            m["in_box"] = (m["d_dlc"] <= f_dlc) & (m["d_dle"] <= f_dle)
            # 'good simulations' region: a ball around a perfect joint fit, in noise-floor units --
            # good on BOTH without needing to be within the noise. d_ideal is the Euclidean distance
            # to the ideal (0,0); in_good = within radius r (presentation only; the box stays the
            # acceptance). r >= sqrt(2) keeps the noise-floor box inside the ball.
            m["d_ideal"] = np.sqrt((m["d_dlc"] / f_dlc) ** 2 + (m["d_dle"] / f_dle) ** 2)
            m["in_good"] = m["d_ideal"] <= r
            m.to_csv(d / f"pareto_{donor}.tsv", sep="\t", index=False)
            F.pareto(m, f_dlc, f_dle, d / f"pareto_{donor}.pdf")
            F.good_region(m, f_dlc, f_dle, r, d / f"good_region_{donor}.pdf")
            # The DLC-vs-DLE parameter-preference figure lives in the posterior stage (the
            # principled, floor-based version); jointfit stays purely in distance space.
            n_box_total += int(m["in_box"].sum())
            n_good_total += int(m["in_good"].sum())
        return StageResult(f"Pareto fronts written · {n_box_total} within both floors · "
                           f"{n_good_total} in the good region (r={r:g})",
                           {"n_jointly_acceptable": n_box_total, "n_good": n_good_total,
                            "good_radius": r, "floor_dlc": f_dlc, "floor_dle": f_dle})


# --------------------------------------------------------------------------- #
# S5 — posterior / identifiability (the ABC posterior over the design parameters)
# --------------------------------------------------------------------------- #

POSTERIOR_COLS = ["param", "prior_levels", "n_accept", "post_mode",
                  "post_median", "post_q10", "post_q90", "norm_entropy"]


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


def _emit_posterior(ctx, d, tag, donor, accepted, grids, logp, lo, hi, seed):
    """One ABC posterior for a given acceptance set: write the raw accepted sample (corner-plot
    fodder), and -- if non-empty -- the per-parameter posterior table (mode/median/q10/q90 +
    entropy) and the identifiability figure (marginal entropy + its own covariance PCA /
    sloppy-spectrum). Returns the abc_entropy table, or None for an empty set."""
    accepted.to_csv(d / f"accepted_{tag}_{donor}.tsv", sep="\t", index=False)
    if len(accepted) == 0:                                  # honest: empty set -> no posterior
        pd.DataFrame(columns=POSTERIOR_COLS).to_csv(d / f"posterior_{tag}_{donor}.tsv", sep="\t", index=False)
        return None
    ent = S.abc_entropy(accepted, grids, ctx.changing)
    spec = S.sloppy_spectrum(accepted, ctx.changing, logp, lo, hi, seed=seed)  # PCA of THIS ensemble
    ent.to_csv(d / f"posterior_{tag}_{donor}.tsv", sep="\t", index=False)
    F.identifiability(ent, spec, d / f"identifiability_{tag}_{donor}.pdf",
                      concordance=_concordance(ent, spec, ctx.changing))
    return ent


class PosteriorStage(Stage):
    """S5 — ABC posteriors over the design parameters. DLC and DLE are DIFFERENT experiments, so
    each gets its OWN posterior (accepted = sims under that channel's measured noise floor); a
    third 'joint' posterior accepts only sims under BOTH floors (the jointfit box) and is expected
    to be small or empty when few sims fit both -- which is itself the finding. Per posterior, per
    parameter: mode (value most likely to fit) / median / q10-q90 (spread) / normalised entropy
    (0 = pinned by the data, 1 = left free), plus that ensemble's covariance PCA (sloppy-spectrum)
    for the constrained-COMBINATION view the marginals miss. accepted_*.tsv is the raw posterior
    sample. dlc_vs_dle_preference is the headline: do the two experiments pull θ the same way?"""
    name = "posterior"

    _TAGS = ("dlc", "dle", "joint")

    def requires(self, ctx):
        return [f"calibrate/dlc_scores_{ctx.donors[0]}.tsv", "noisefloor/floor.tsv"]

    def produces(self, ctx):
        return [f"{self.name}/posterior_{t}_{x}.tsv" for x in ctx.donors for t in self._TAGS]

    def run(self, ctx):
        if not ctx.changing:
            raise ValueError("posterior needs >=1 varying design parameter")
        d = ctx.stage_dir(self.name)
        cal = ctx.out / "calibrate"
        fl = pd.read_csv(ctx.out / "noisefloor" / "floor.tsv", sep="\t").set_index("objective")["floor"]
        f_dlc, f_dle = float(fl.get("DLC", np.nan)), float(fl.get("DLE", np.nan))
        grids = {p: sorted(ctx.df_params[p].dropna().unique().tolist()) for p in ctx.changing}
        logp = set(getattr(utils, "LOG_PARAMS", set()))
        lo = {p: float(ctx.df_params[p].min()) for p in ctx.changing}
        hi = {p: float(ctx.df_params[p].max()) for p in ctx.changing}
        seed = ctx.cfg.stage_seed(self.index)
        summary = {}
        for donor in ctx.donors:
            dlc = pd.read_csv(cal / f"dlc_scores_{donor}.tsv", sep="\t", dtype={"uid": str})[["uid", "d_dlc"]]
            dle = pd.read_csv(cal / f"dle_scores_{donor}.tsv", sep="\t", dtype={"uid": str})[["uid", "d_dle"]]
            m = (dlc.merge(dle, on="uid")
                    .merge(ctx.df_params[["uid"] + ctx.changing], on="uid", how="inner"))
            masks = {"dlc": m["d_dlc"] <= f_dlc, "dle": m["d_dle"] <= f_dle,
                     "joint": (m["d_dlc"] <= f_dlc) & (m["d_dle"] <= f_dle)}
            ents = {}
            for tag in self._TAGS:
                acc = m[masks[tag]].reset_index(drop=True)
                key = f"{donor}:{tag}" if len(ctx.donors) > 1 else tag
                summary[key] = int(len(acc))
                ents[tag] = _emit_posterior(ctx, d, tag, donor, acc, grids, logp, lo, hi, seed)
            # the headline: do the two SEPARATE experiments prefer the same parameters? (ABC, floor-
            # based -- the principled version of the jointfit top-k preference slopegraph)
            if ents["dlc"] is not None and ents["dle"] is not None:
                md = ents["dlc"].set_index("param")["post_median"]
                me = ents["dle"].set_index("param")["post_median"]
                rows = [{"param": p,
                         "dlc_pos": _norm_pos(p, md[p], logp, lo, hi),
                         "dle_pos": _norm_pos(p, me[p], logp, lo, hi),
                         "dlc_val": float(md[p]), "dle_val": float(me[p])} for p in ctx.changing]
                for r in rows:
                    r["gap"] = abs(r["dlc_pos"] - r["dle_pos"])
                rows.sort(key=lambda r: r["gap"], reverse=True)
                F.preferences_slopegraph(rows, d / f"dlc_vs_dle_preference_{donor}.pdf",
                                         top_k=len(ctx.changing))
        return StageResult("ABC accepted — " + " · ".join(f"{k}:{v}" for k, v in summary.items()),
                           {f"n_accept_{k}": v for k, v in summary.items()})


# The pipeline, in dependency = narrative order.
DEFAULT_STAGES = [BehaviourStage, CalibrateStage, NoiseFloorStage, JointFitStage, PosteriorStage]
