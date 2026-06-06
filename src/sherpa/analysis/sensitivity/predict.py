"""Falsifiable predictions from the calibrated model. Train an RF emulator of a target
biological metric on the parameters, anchor every other parameter at the best fit, and
sweep one parameter across its grid -> a dose-response the model PREDICTS (e.g. how
recombination efficiency moves if a mutant slows extension or D-loop formation). Testable:
pick a perturbation, run the experiment, compare."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch

DEFAULT_TARGETS = [
    "global__recomb__cellpos_rate__raw__rate",            # recombination efficiency
    "global__dloop__cellpos_rate__raw__rate",             # D-loop formation efficiency
    "global__dloop__cellpos_frac_hom__cond_dloop__rate",  # homology specificity
]
_LOG_PARAMS = {"r_ext", "r_dloop", "r_bind", "r_unbind", "r_recomb", "r_disrupt", "r_jump"}


def main(batch_dir, *, output_dir=None, stats_path=None, infer_dir=None,
         targets=None, perturb=None, n_threads=-1, plot_format="png"):
    from sklearn.ensemble import RandomForestRegressor
    import matplotlib.pyplot as plt
    import sherpa.utils as utils
    plt.rcParams.update(utils.MPL_CARLITO_FONT)

    batch_dir = Path(batch_dir).expanduser().resolve()
    _sd, df_params, _f, donors, _nc, _ntp = io_batch.resolve_sim_dirs(batch_dir)
    stats_p = Path(stats_path) if stats_path else (batch_dir / "analysis" / "statistics" / "stats_summary.tsv")
    infer = Path(infer_dir) if infer_dir else (batch_dir / "analysis" / "inference")
    out = Path(output_dir) if output_dir else (batch_dir / "analysis" / "figures")
    out.mkdir(parents=True, exist_ok=True)

    if not stats_p.is_file():
        print(f"[PREDICT] skip: {stats_p} missing (run `sherpa stats` first)")
        return None
    df = pd.read_csv(stats_p, sep="\t", dtype={"uid": str})

    ignore = {"uid", "n_cells", "capture_every"}
    changing = [c for c in df_params.columns if c not in ignore and df_params[c].nunique(dropna=True) > 1]
    grids = {c: np.array(sorted(pd.Series(df_params[c]).dropna().unique()), dtype=float) for c in changing}

    donor = donors[0]
    pf = infer / f"pareto_front_{donor}.tsv"
    best = pd.read_csv(pf, sep="\t").iloc[0] if pf.is_file() else df_params.iloc[0]
    base = {c: float(best[c]) for c in changing}

    targets = targets or [t for t in DEFAULT_TARGETS if t in df.columns]
    perturb = perturb or [p for p in ("r_ext", "r_dloop") if p in changing]
    if not targets or not perturb:
        print("[PREDICT] skip: no target metric / perturb param available")
        return None

    X = df[changing].to_numpy(dtype=float)
    rows = []
    fig, axes = plt.subplots(len(targets), len(perturb),
                             figsize=(4.8 * len(perturb), 3.4 * len(targets)),
                             squeeze=False, constrained_layout=True)
    for ti, tgt in enumerate(targets):
        y = df[tgt].to_numpy(dtype=float)
        ok = np.isfinite(y)
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features="log2",
                                   random_state=42, n_jobs=int(n_threads)).fit(X[ok], y[ok])
        for pj, p in enumerate(perturb):
            g = grids[p]
            grid_X = np.tile(np.array([base[c] for c in changing], dtype=float), (len(g), 1))
            grid_X[:, changing.index(p)] = g
            pred = rf.predict(grid_X)
            ax = axes[ti][pj]
            ax.plot(g, pred, "o-", color="#1f77b4", ms=4)
            ax.axvline(base[p], color="r", ls="--", lw=1, label="best fit")
            if p in _LOG_PARAMS:
                ax.set_xscale("log")
            ax.set_xlabel(p)
            ax.set_ylabel(tgt.split("__")[1] if "__" in tgt else tgt, fontsize=8)
            ax.set_title(f"predicted {tgt.split('__')[1]} vs {p}", fontsize=9)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            for gv, pv in zip(g, pred):
                rows.append({"target": tgt, "param": p, "param_value": float(gv), "predicted": float(pv)})

    fig.suptitle(f"Falsifiable dose-response predictions around the best fit ({donor})", fontsize=12)
    figp = out / f"predictions_{donor}.{plot_format}"
    fig.savefig(figp, dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv((out / f"predictions_{donor}.tsv"), sep="\t", index=False)
    print(f"[PREDICT] {donor}: wrote {figp.name} + predictions_{donor}.tsv "
          f"({len(targets)} metrics x {len(perturb)} params)", flush=True)
    return figp
