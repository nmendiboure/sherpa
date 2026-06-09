"""Posterior-predictive check: overlay the accepted-ensemble simulated DLC + DLE curves
against the experimental WT (WT error bars + the ensemble median and 10-90% band). The
credibility figure -- does the calibrated model reproduce the data, and with what spread."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch
from sherpa.analysis.io import loader as io_loader
from sherpa.analysis.reduce import dlc_kernel


def _load_curves(sim_dirs, uids, filament, donor, xc_by_uid, fit_method="pchip"):
    dlc, dle = [], []
    for uid in uids:
        d = sim_dirs.get(uid)
        if not d:
            continue
        sim = io_loader.load_simulation(uid, str(Path(d).parent), filament,
                                        donors=[donor], what=["dlc", "ecdf"], strict=False)
        mat = (sim.dlc or {}).get(donor)
        xc = xc_by_uid.get(uid)
        if mat and xc in mat:
            y = np.asarray(mat[xc], dtype=float)
            x = np.linspace(0, y.size - 1, y.size)
            dlc.append(dlc_kernel.fit_curve(x, y, method=fit_method, n_eval=y.size).fitted)
        ec = (sim.ecdf or {}).get(f"{donor}_t_recombination")
        if ec is not None:
            dle.append(np.asarray(ec, dtype=float))
    return dlc, dle


def _panel(ax, curves, exp_df, title, ylabel, color):
    if not curves:
        ax.set_axis_off()
        return
    n = min(c.size for c in curves)
    M = np.vstack([c[:n] for c in curves])
    x = np.linspace(0.0, 1.0, n)
    for c in M:
        ax.plot(x, c, color=color, alpha=0.04, lw=0.6)
    ax.fill_between(x, np.quantile(M, 0.10, axis=0), np.quantile(M, 0.90, axis=0),
                    color=color, alpha=0.20, label="sim 10-90%")
    ax.plot(x, np.median(M, axis=0), color=color, lw=2.2, label="sim median")
    ax.errorbar(exp_df["time_frac"], exp_df["mean"], yerr=exp_df.get("sd"),
                fmt="o", color="k", capsize=3, ms=5, label="WT")
    ax.set_title(title)
    ax.set_xlabel("normalized time")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)


def main(batch_dir, *, exp_dlc, exp_dle, donor=None, output_dir=None, calib_dir=None,
         infer_dir=None, top_n=100, plot_format="png"):
    import matplotlib.pyplot as plt
    import sherpa.utils as utils
    plt.rcParams.update(utils.MPL_CARLITO_FONT)

    batch_dir = Path(batch_dir).expanduser().resolve()
    sim_dirs, df_params, filament, donors, _nc, _ntp = io_batch.resolve_sim_dirs(batch_dir)
    donor = donor or donors[0]

    calib = Path(calib_dir) if calib_dir else (batch_dir / "analysis" / "calibration")
    infer = Path(infer_dir) if infer_dir else (batch_dir / "analysis" / "inference")
    # Posterior-predictive check is an inference artefact -> lives with the rest of `infer`.
    out = Path(output_dir) if output_dir else (batch_dir / "analysis" / "inference")
    out.mkdir(parents=True, exist_ok=True)

    acc_p = infer / f"abc_accepted_{donor}.tsv"
    if not acc_p.is_file():
        print(f"[PPC] skip {donor}: {acc_p.name} missing (run `sherpa infer` first)")
        return None
    uids = pd.read_csv(acc_p, sep="\t", dtype={"uid": str})["uid"].head(top_n).tolist()

    dlc_scores = pd.read_csv(calib / f"dlc_calibration_{donor}_scores.tsv", sep="\t", dtype={"uid": str})
    xc_by_uid = {u: int(x) for u, x in zip(dlc_scores["uid"], dlc_scores["crosslinker"])}

    exp_dlc_df = pd.read_csv(exp_dlc, sep="\t")
    exp_dle_df = pd.read_csv(exp_dle, sep="\t")
    dlc_curves, dle_curves = _load_curves(sim_dirs, uids, filament, donor, xc_by_uid)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    _panel(axes[0], dlc_curves, exp_dlc_df, f"DLC posterior-predictive ({donor}, n={len(dlc_curves)})",
           "D-loop-candidate signal", "#1f77b4")
    _panel(axes[1], dle_curves, exp_dle_df, f"DLE posterior-predictive ({donor}, n={len(dle_curves)})",
           "recombination ECDF", "#d62728")
    p = out / f"posterior_predictive_{donor}.{plot_format}"
    fig.savefig(p, dpi=180)
    plt.close(fig)
    print(f"[PPC] wrote {p}  (DLC {len(dlc_curves)} / DLE {len(dle_curves)} accepted curves vs WT)")
    return p
