"""Best-fit calibration overlays: for the top-N simulations by calibration distance,
overlay the simulated DLC curve / DLE ECDF on the experimental WT. The per-sim
counterpart of the ensemble posterior-predictive (figures/predictive.py) -- here you see
the individual best fits, not the accepted-ensemble band.

Reads only the score tables written by `calibrate` (no rescoring) and reloads just the
top-N curves, so it stays cheap. Wired to `sherpa calibrate --plot`."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch
from sherpa.analysis.io import loader as io_loader
from sherpa.analysis.reduce import dlc_kernel


def _grid(n: int):
    nc = max(1, math.ceil(math.sqrt(max(n, 1))))
    nr = max(1, math.ceil(max(n, 1) / nc))
    return nr, nc


def _sim_parent(sim_path: str) -> str:
    """load_simulation expects the dir CONTAINING <uid>/, i.e. the sim dir's parent."""
    return str(Path(sim_path).parent)


def _dlc_panel(ax, y_fit, exp_df, uid, score, peak_frac=None):
    x = np.linspace(0.0, 1.0, y_fit.size)
    ax.plot(x, y_fit, color="#1f77b4", lw=2, zorder=2, label="sim")
    ax.errorbar(exp_df["time_frac"], exp_df["mean"], yerr=exp_df.get("sd"),
                fmt="o", color="k", capsize=3, ms=4, zorder=3, label="WT")
    if peak_frac is not None and np.isfinite(peak_frac):
        ax.axvline(float(peak_frac), color="#888", ls="--", lw=0.8)
    ax.set_title(f"{uid}  (s={score:.3f})", fontsize=8)
    ax.grid(alpha=0.3)


def _dle_panel(ax, ecdf_sim, exp_df, uid, score):
    x = np.linspace(0.0, 1.0, ecdf_sim.size)
    ax.plot(x, ecdf_sim, color="#d62728", lw=2, label="sim")
    ax.errorbar(exp_df["time_frac"], exp_df["mean"], yerr=exp_df.get("sd"),
                fmt="o", color="k", capsize=3, ms=4, label="WT")
    ax.set_ylim(0.0, 1.02)
    ax.set_title(f"{uid}  (s={score:.3f})", fontsize=8)
    ax.grid(alpha=0.3)


def main(batch_dir, *, exp_dlc, exp_dle, donor=None, output_dir=None, calib_dir=None,
         top_n=12, fit_method="pchip", plot_format="png"):
    import matplotlib.pyplot as plt
    import sherpa.utils as utils
    plt.rcParams.update(utils.MPL_CARLITO_FONT)

    batch_dir = Path(batch_dir).expanduser().resolve()
    sim_dirs, _df_params, filament, donors, _nc, _ntp = io_batch.resolve_sim_dirs(batch_dir)
    donor = donor or (donors[0] if donors else None)

    calib = Path(calib_dir) if calib_dir else (batch_dir / "analysis" / "calibration")
    # Best-fit overlays live WITH the calibration stage they belong to.
    out = Path(output_dir) if output_dir else (batch_dir / "analysis" / "calibration")
    out.mkdir(parents=True, exist_ok=True)

    exp_dlc_df = pd.read_csv(exp_dlc, sep="\t")
    exp_dle_df = pd.read_csv(exp_dle, sep="\t")

    # ---------------- DLC best fits ----------------
    dlc_p = calib / f"dlc_calibration_{donor}_scores.tsv"
    if dlc_p.is_file():
        dlc = pd.read_csv(dlc_p, sep="\t", dtype={"uid": str}).head(int(top_n))
        nr, nc = _grid(len(dlc))
        fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.6 * nr), squeeze=False, constrained_layout=True)
        axx = axes.ravel()
        drawn = 0
        for k, (_, row) in enumerate(dlc.iterrows()):
            ax = axx[k]
            uid, xc = row["uid"], int(row["crosslinker"])
            if uid not in sim_dirs:
                ax.set_axis_off(); continue
            sim = io_loader.load_simulation(uid, _sim_parent(sim_dirs[uid]), filament,
                                            donors=[donor], what=["dlc"], strict=False)
            mat = (sim.dlc or {}).get(donor)
            if not mat or xc not in mat:
                ax.set_axis_off(); continue
            y = np.asarray(mat[xc], dtype=float)
            xg = np.linspace(0, y.size - 1, y.size)
            y_fit = dlc_kernel.fit_curve(xg, y, method=fit_method, n_eval=y.size).fitted
            peak_frac = (float(row["peak_idx"]) / max(1, y_fit.size - 1)) \
                if ("peak_idx" in row.index and pd.notna(row["peak_idx"])) else None
            _dlc_panel(ax, y_fit, exp_dlc_df, uid, float(row["score_total"]), peak_frac)
            drawn += 1
        for k in range(len(dlc), len(axx)):
            axx[k].set_axis_off()
        if drawn:
            axx[0].legend(fontsize=7, loc="best")
        fig.supxlabel("normalized time")
        fig.suptitle(f"DLC best fits vs WT — top {drawn} ({donor})", fontsize=12)
        p = out / f"bestfit_dlc_{donor}.{plot_format}"
        fig.savefig(p, dpi=180); plt.close(fig)
        print(f"[BESTFIT] wrote {p.name} ({drawn} curves)", flush=True)
    else:
        print(f"[BESTFIT] skip DLC {donor}: {dlc_p.name} missing (run `sherpa calibrate` first)")

    # ---------------- DLE best fits ----------------
    dle_p = calib / f"dle_calibration_{donor}_scores.tsv"
    if dle_p.is_file():
        dle = pd.read_csv(dle_p, sep="\t", dtype={"uid": str}).head(int(top_n))
        nr, nc = _grid(len(dle))
        fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.6 * nr), squeeze=False, constrained_layout=True)
        axx = axes.ravel()
        drawn = 0
        for k, (_, row) in enumerate(dle.iterrows()):
            ax = axx[k]
            uid = row["uid"]
            if uid not in sim_dirs:
                ax.set_axis_off(); continue
            sim = io_loader.load_simulation(uid, _sim_parent(sim_dirs[uid]), filament,
                                            donors=[donor], what=["ecdf"], strict=False)
            ec = (sim.ecdf or {}).get(f"{donor}_t_recombination")
            if ec is None:
                ax.set_axis_off(); continue
            _dle_panel(ax, np.asarray(ec, dtype=float), exp_dle_df, uid, float(row["score_total"]))
            drawn += 1
        for k in range(len(dle), len(axx)):
            axx[k].set_axis_off()
        if drawn:
            axx[0].legend(fontsize=7, loc="best")
        fig.supxlabel("normalized time")
        fig.suptitle(f"DLE best fits vs WT — top {drawn} ({donor})", fontsize=12)
        p = out / f"bestfit_dle_{donor}.{plot_format}"
        fig.savefig(p, dpi=180); plt.close(fig)
        print(f"[BESTFIT] wrote {p.name} ({drawn} curves)", flush=True)
    else:
        print(f"[BESTFIT] skip DLE {donor}: {dle_p.name} missing")

    return out
