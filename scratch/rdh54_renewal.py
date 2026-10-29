# C: whole classic cells (Simu, untouched loop), Rdh54 map fixed for the cell's life (classic) vs redrawn
# at every shed (jump, restart after an extension). Same seeds in both, compares DLC and DLE on LYS2.

import json
import os
import time
from multiprocessing import get_context
from os.path import join

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import sherpa.classic.classes.filament as fl
import sherpa.classic.classes.simulation as sm
import sherpa.classic.classes.tracker as tr
import visit_harness as vh

matplotlib.use("Agg")

SHED = fl.Filament.shed


def shed_and_redraw(self, t, tracker, *, frags, dloops):
    SHED(self, t, tracker, frags=frags, dloops=dloops)
    self.place_rdh54()


def cell(cell_id):
    S = vh.S
    sim = sm.Simu(uid=S.uid, rank=0, cell_id=cell_id, dataset=S.dataset, genome=S.genome,
                  filament=S.flt, donors=S.donors, directories=S.dirs)
    sim.run()
    trk = sim.tracker
    ext = [t for t, d in trk.extensions if d == 0]
    return (np.asarray(trk.donor_DLC[0, ::S.capture], dtype=np.int32),
            min(ext) if ext else -1, len(ext))


def run(mode, n_cells, workers=18):
    t0 = time.time()
    fl.Filament.shed = shed_and_redraw if mode == "redrawn" else SHED
    with get_context("fork").Pool(workers) as pool:
        res = pool.map(cell, range(n_cells), chunksize=8)
    fl.Filament.shed = SHED
    print(f"[C] {mode}: {n_cells} cells ({time.time() - t0:.0f} s)", flush=True)
    return (np.stack([r[0] for r in res]), np.array([r[1] for r in res]), np.array([r[2] for r in res]))


def figure(out, res, dt_min):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    colors = {"fixed": "k", "redrawn": "#d81e5b"}
    for mode, (dlc, t_ext, n_ext) in res.items():
        h = np.arange(dlc.shape[1]) * dt_min * vh.S.capture / 60
        ax[0].plot(h, (dlc > 0).mean(axis=0), color=colors[mode], label=mode)
        ax[1].plot(h, dlc.mean(axis=0), color=colors[mode], label=mode)
        steps = np.arange(dlc.shape[1]) * vh.S.capture
        ax[2].plot(h, ((t_ext[:, None] >= 0) & (t_ext[:, None] <= steps)).mean(axis=0), color=colors[mode], label=mode)
    ax[0].set(title="D-loop with LYS2", xlabel="time (h)", ylabel="fraction of cells")
    ax[1].set(title="D-loop length engaged with LYS2", xlabel="time (h)", ylabel="mean bp per cell")
    ax[2].set(title="D-loop extension on LYS2", xlabel="time (h)", ylabel="fraction of cells")
    for a in ax:
        a.legend(frameon=False, title="Rdh54 map")
    fig.tight_layout()
    fig.savefig(join(out, "rdh54_fixed_vs_redrawn.png"), dpi=130)
    fig.savefig(join(out, "rdh54_fixed_vs_redrawn.pdf"))


if __name__ == "__main__":
    I = "/home/nicolas/Documents/projects-data/sherpa/inputs"
    OUT = "/home/nicolas/Documents/projects-data/sherpa/outputs/reduced/rdh54_renewal/Lys2_LY"
    N_CELLS = 20000
    os.makedirs(OUT, exist_ok=True)

    capture = 60      # 2 min at dt = 2 s, as capture_every_min in the yaml
    vh.setup(yaml_path="yaml/Lys2_LY.yaml", fasta=f"{I}/genomes/S288c-Lys2.fa",
             npz_path=f"{I}/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw.npz",
             n_minutes=8 * 60, capture_every=capture)
    S = vh.S
    S.capture, S.uid = capture, "5ced0c54"      # hex: Simu seeds from int(uid[:8], 16)
    S.dataset = dict(S.conf, parameters=S.p)
    S.dirs = {k: join(OUT, "simu") for k in ("simu", "records", "trajs", "stats", "occup", "plots")}
    os.makedirs(S.dirs["simu"], exist_ok=True)
    for name in ("save_traj_npz", "save_stats_json", "save_dloops_npz"):
        setattr(tr.Tracker, name, lambda self, path: None)      # keep the tracker in memory only

    res = {mode: run(mode, N_CELLS) for mode in ("fixed", "redrawn")}
    figure(OUT, res, S.grid.dt_minutes)
    summary = {}
    for mode, (dlc, t_ext, n_ext) in res.items():
        done = t_ext >= 0
        summary[mode] = {"DLE_8h": float(done.mean()),
                         "t_ext_median_h": float(np.median(t_ext[done]) * S.grid.dt_minutes / 60) if done.any() else None,
                         "n_ext_mean": float(n_ext.mean()),
                         "dloop_frac_peak": float((dlc > 0).mean(axis=0).max()),
                         "dloop_bp_mean": float(dlc.mean())}
    with open(join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
