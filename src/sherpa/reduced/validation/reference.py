"""
Whole classic cells at near-instant resection, k = 1: the classic the reduced model is checked
against. Keeps per cell what the comparison reads, one folder per point with its cells.npz.

    main(out, overrides, n_cells, yaml_path, fasta, npz_path)
"""

import json
import os
import time
from multiprocessing import get_context
from os.path import join
from types import SimpleNamespace

import numpy as np
import yaml

import sherpa.classic.classes.donor as dn
import sherpa.classic.classes.filament as fl
import sherpa.classic.classes.genome as gn
import sherpa.classic.classes.kinetics as kn
import sherpa.classic.classes.simulation as sm
import sherpa.classic.classes.tracker as tr

S = SimpleNamespace()   # set once in setup(), shared by the forked workers
CAPTURE = 60            # 2 min at dt = 2 s


def setup(yaml_path, fasta, npz_path, overrides, n_minutes=8 * 60):
    with open(yaml_path) as fh:
        conf = yaml.safe_load(fh)
    p = dict(conf["parameters"], n_hours=n_minutes / 60.0, **overrides)
    p.pop("capture_every_min", None)
    p["capture_every"] = CAPTURE
    grid = kn.build_time_grid(p)
    p["n_timepoints"] = grid.n_timepoints

    npz = np.load(npz_path, allow_pickle=True)
    binsize = int(npz_path.split("_k8_")[1].split("bp")[0])
    chr_bins = [str(b) for b in npz["chr_bins"]]
    blacklist = list(np.flatnonzero(np.all(npz["hic"] == 0.0, axis=0)))
    genome = gn.Genome(fasta_path=fasta, binsize=binsize, blacklist_idx=blacklist, chr_bins=chr_bins)

    fc = conf["filament"]
    chrom, pos = fc["dsb_pos"].split(":")
    dsb = genome.bins_to_idx[f"{chrom}:{int(pos) // binsize * binsize}"]
    flt = fl.Filament(fc["name"], fc["sequence"], 8, kmer_spacing=p["kmer_spacing"],
                      n_timepoints=grid.n_timepoints, capture_every=CAPTURE)
    flt.setup_shared_data(kmerus=npz, hicmap=npz["hic"], dsb_bin_id=dsb, hic_epsilon=p["hic_epsilon"])
    flt.freeze_shared_arrays()
    flt.bind_dataset_params(
        koff1_adj=p["koff1_adj"], l_min=p["l_min"], koff1_clip_nt=p["koff1_clip_nt"],
        rdh54_per_kb=p["rdh54_per_kb"], rdh54_blocks_elongation=p.get("rdh54_blocks_elongation", True),
        r_off2=p["r_off2"], r_dext=p["r_dext"], n_dext=p["n_dext"], l_half=p["l_half"],
        koff2_ref_nt=p["koff2_ref_nt"], reject_stringency_S=p["reject_stringency_S"], time_grid=grid)

    donors = []
    for i, d in enumerate(conf["donors"]):
        don = dn.Donor.default()
        don.id, don.name, don.chr, don.strand, don.start, don.end = i, d["name"], d["chr"], d["strand"], d["start"], d["end"]
        don.set_positions(bin_size=binsize, genome=genome, k_size=8)
        donors.append(don)

    S.p, S.grid, S.genome, S.flt, S.donors, S.dsb = p, grid, genome, flt, donors, dsb
    S.dataset = dict(conf, parameters=p)
    S.n_keep = (grid.n_timepoints + CAPTURE - 1) // CAPTURE


def cell(cell_id):
    sim = sm.Simu(uid="7ab31c02", rank=0, cell_id=cell_id, dataset=S.dataset, genome=S.genome,
                  filament=S.flt, donors=S.donors, directories=S.dirs)
    sim.run()
    trk = sim.tracker
    first = [min((t for t, d in trk.extensions if d == i), default=-1) for i in range(len(S.donors))]
    n_hom = sum(1 for _, d in trk.extensions if d >= 0)
    mob = np.full(S.n_keep, -1, dtype=np.int32)         # the tracker cuts it at the stop
    m = np.asarray(trk.mobility[::CAPTURE], dtype=np.int32)
    mob[:len(m)] = m
    return np.asarray(trk.donor_DLC[:, ::CAPTURE], dtype=np.int32), first, n_hom, len(trk.extensions), mob


def main(out, overrides, n_cells, yaml_path, fasta, npz_path, workers=20):
    os.makedirs(out, exist_ok=True)
    setup(yaml_path, fasta, npz_path, overrides)
    S.dirs = {k: join(out, "simu") for k in ("simu", "records", "trajs", "stats", "occup", "plots")}
    os.makedirs(S.dirs["simu"], exist_ok=True)
    for name in ("save_traj_npz", "save_stats_json", "save_dloops_npz"):
        setattr(tr.Tracker, name, lambda self, path: None)
    t0 = time.time()
    with get_context("fork").Pool(workers) as pool:
        res = pool.map(cell, range(n_cells), chunksize=8)
    print(f"{n_cells} cells ({time.time() - t0:.0f} s)", flush=True)
    dlc = np.stack([r[0] for r in res], axis=1)                 # donors x cells x records
    t_ext = np.array([r[1] for r in res]).T                     # donors x cells, steps, -1 if none
    if len(dlc) == 1:                                           # one donor: cells x records
        dlc, t_ext = dlc[0], t_ext[0]
    np.savez_compressed(join(out, "cells.npz"), dlc=dlc, t_ext=t_ext, n_ext=np.array([r[2] for r in res]),
                        n_any=np.array([r[3] for r in res]), mobility=np.stack([r[4] for r in res]),
                        dt_min=S.grid.dt_minutes, capture=CAPTURE, dsb=S.dsb)
    print(json.dumps({"DLE_8h": (t_ext >= 0).mean(axis=-1).tolist(), "dlc_mean": dlc.mean().item()}), flush=True)
