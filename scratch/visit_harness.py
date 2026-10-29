# Visit harness: the classic Filament pinned in one Hi-C bin, no jump, empty start.
# Same step loop as Simu._run minus the telegraph; records the molecular state every step and every D-loop.

import json
import os
import random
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
from sherpa.reduced import cache
from sherpa.reduced.qmap.store import Qmap

# One row per step, state at the end of the step
STATE = (
    "front",            # resection front (sites [0, front) still dsDNA)
    "n_free",           # kon trials (open nt // (k + spacing))
    "kon", "kon_hom",   # kon this step, all / on a donor
    "n_frag", "n_frag_hom",
    "bp_frag_hom",
    "n_ready", "n_ready_hom",           # fragments with matched length >= l_min
    "n_dloop", "n_dloop_hom",
    "bp_dloop_hom",
)
DLOOP = ("visit", "t_micro", "t_creation", "t_disruption", "t_extension", "size", "n_mm", "donor")

S = SimpleNamespace()   # set once in setup(), shared by the forked workers


class Tracker(tr.Tracker):
    # counts the homologous kon (add_fragment is only called by kmer_sampling)
    __slots__ = ("kon_hom",)

    def add_fragment(self, t, donor_id, size):
        super().add_fragment(t, donor_id, size)
        if donor_id >= 0:
            self.kon_hom += 1


def setup(yaml_path, fasta, npz_path, n_minutes, overrides=None, capture_every=1):
    # overrides: yaml parameters replaced for this run (E: r_off2 = r_dext = 0).
    # capture_every (steps): 1 for visits, the yaml stride for whole cells (rdh54_renewal.py)
    with open(yaml_path) as fh:
        conf = yaml.safe_load(fh)
    p = dict(conf["parameters"], n_hours=n_minutes / 60.0, **(overrides or {}))
    p.pop("capture_every_min", None)
    p["capture_every"] = capture_every
    grid = kn.build_time_grid(p)
    p["n_timepoints"] = grid.n_timepoints
    S.conf = conf

    npz = np.load(npz_path, allow_pickle=True)
    binsize = int(npz_path.split("_k8_")[1].split("bp")[0])
    chr_bins = [str(b) for b in npz["chr_bins"]]
    blacklist = list(np.where(np.all(npz["hic"] == 0.0, axis=0))[0])
    genome = gn.Genome(fasta_path=fasta, binsize=binsize, blacklist_idx=blacklist, chr_bins=chr_bins)

    fc = conf["filament"]
    chrom, pos = fc["dsb_pos"].split(":")
    dsb = genome.bins_to_idx[f"{chrom}:{int(pos) // binsize * binsize}"]
    flt = fl.Filament(fc["name"], fc["sequence"], 8, kmer_spacing=p["kmer_spacing"],
                      n_timepoints=grid.n_timepoints, capture_every=capture_every)
    flt.setup_shared_data(kmerus=npz, hicmap=npz["hic"], dsb_bin_id=dsb, hic_epsilon=p["hic_epsilon"])
    flt.freeze_shared_arrays()
    flt.bind_dataset_params(
        koff1_adj=p["koff1_adj"], l_min=p["l_min"], koff1_clip_nt=p.get("koff1_clip_nt"),
        rdh54_per_kb=p["rdh54_per_kb"], rdh54_blocks_elongation=p.get("rdh54_blocks_elongation", True),
        r_off2=p["r_off2"], r_dext=p["r_dext"], n_dext=p.get("n_dext", 1), l_half=p["l_half"],
        koff2_ref_nt=p["koff2_ref_nt"], reject_stringency_S=p.get("reject_stringency_S", 1.0),
        time_grid=grid)

    donors = []
    for i, d in enumerate(conf["donors"]):
        don = dn.Donor.default()
        don.id, don.name, don.chr, don.strand, don.start, don.end = i, d["name"], d["chr"], d["strand"], d["start"], d["end"]
        don.set_positions(bin_size=binsize, genome=genome, k_size=8)
        donors.append(don)

    # per-step probabilities, as in Simu._build; ev is what Simu._sample_events reads
    p_off1_ready, p_dloop_ready = grid.competing_rates_to_probs(p["r_off1"], p["r_dloop"])
    S.ev = SimpleNamespace(filament=None, kon=grid.rate_to_prob(p["r_on"]), koff1=grid.rate_to_prob(p["r_off1"]),
                           p_koff1_ready=p_off1_ready, p_kdloop_ready=p_dloop_ready,
                           _sample_competing_events=sm.Simu._sample_competing_events)
    S.p, S.grid, S.genome, S.flt, S.donors, S.dsb = p, grid, genome, flt, donors, dsb
    S.bins_parsed = [(int(b.split(":")[0]), int(b.split(":")[1])) for b in chr_bins]
    S.names = chr_bins


def visit(args):
    # One visit: empty filament in bin `b` for the whole window. front0: initial resection front
    # (0 = fully resected); moving: the front advances at r_resec during the visit.
    b, seed, front0, moving = args
    np.random.seed(seed)
    random.seed(seed)
    p, grid, f = S.p, S.grid, S.flt.spawn_replicate()
    n = grid.n_timepoints
    trk = Tracker(cell_id=seed, fil_name=f.name, fil_size=f.size, tp=n, capture=1, bins=[],
                  donors=[d.name for d in S.donors], intra_bins_id=[], dsb_bin_id=-1)
    trk.kon_hom = 0
    ev = SimpleNamespace(**vars(S.ev))
    ev.filament = f

    f.resection_front = front0
    f.place_rdh54()
    f.move(b, force=True)
    f.update_open_sites_full()
    per_step = p["r_resec"] * grid.dt_minutes
    gap, l_min = p["mm_gap_rad51"], f.l_min

    state = np.zeros((n, len(STATE)), dtype=np.int32)
    for t in range(n):
        if moving and f.resection_front > 0:
            f.advance_resection(front0 - int(per_step * (t + 1)))
        f.extend_all_processively(genome=S.genome, tracker=trk, t=t, mismatch_gap=gap,
                                  r_elong=p["r_elong"], dt_minutes=grid.dt_minutes)
        n_free = f.get_population_sizes()[0]
        kon0, hom0 = trk.counter["n_kon"], trk.kon_hom
        koff1, kdloop, koff2, kdext, n_kon = sm.Simu._sample_events(ev)
        for _ in range(n_kon):
            f.kmer_sampling(t=t, donors=S.donors, bins_parsed=S.bins_parsed, tracker=trk)
        for uid in kdloop:
            f.dloop_formation(uid, t=t, tracker=trk, genome=S.genome, mismatch_gap=gap)
        for uid in koff1:
            f.fragment_disruption(uid, t=t, tracker=trk)
        for uid in koff2:
            f.dloop_disruption(uid, t=t, tracker=trk)
        for uid in kdext:
            if f.dext(uid, t=t, tracker=trk):
                f.move(b, force=True)       # restart_search went back to the DSB bin: stay pinned

        frags = f.fragments.values()
        hom = [fr for fr in frags if fr.donor_id >= 0]
        ready = f._dloop_ready
        dl_hom = [d for d in f.dloops.values() if d.donor_id >= 0]
        state[t] = (f.resection_front, n_free,
                    trk.counter["n_kon"] - kon0, trk.kon_hom - hom0,
                    len(f.fragments), len(hom), sum(fr.size for fr in hom),
                    len(ready), sum(1 for u in ready if f.fragments[u].donor_id >= 0),
                    len(f.dloops), len(dl_hom), sum(d.size for d in dl_hom))

    donor_idx = {d.name: d.id for d in S.donors}
    rows = [(0, r["t_microhomology"], r["t_creation"], r["t_disruption"], r["t_recombination"],
             r["size"], r["n_mismatches"], donor_idx.get(r["type"], -1)) for r in trk.dloops.values()]
    return state, np.array(rows, dtype=np.int32).reshape(-1, len(DLOOP))


def run_condition(out_root, label, b, n_visits, front0=0, moving=False, seed0=0, workers=18):
    t0 = time.time()
    seeds = [seed0 * 1_000_003 + b * 10_007 + i for i in range(n_visits)]
    with get_context("fork").Pool(workers) as pool:     # fork: workers inherit S (3.14 defaults to forkserver)
        res = pool.map(visit, [(b, s, front0, moving) for s in seeds], chunksize=4)
    state = np.stack([r[0] for r in res])
    dloops = [r[1] for r in res]
    for v, d in enumerate(dloops):
        d[:, 0] = v
    dloops = np.concatenate(dloops) if dloops else np.zeros((0, len(DLOOP)), dtype=np.int32)

    meta = cache.stamp({
        "block": "visit_harness", "version": 1, "key": label,
        "inputs": {"construction": S.flt.name},
        "params": {"bin": int(b), "n_visits": n_visits, "front0": int(front0), "moving": bool(moving),
                   "seed0": seed0, "dt_minutes": S.grid.dt_minutes,
                   "yaml": {k: v for k, v in S.p.items() if isinstance(v, (int, float, str, bool))}},
    })
    cols = {"state": state, **{f"dloop_{c}": dloops[:, i] for i, c in enumerate(DLOOP)}}
    stats = {"bin_name": S.names[b], "state_cols": STATE, "n_dloops": int(len(dloops)),
             "seconds": round(time.time() - t0, 1)}
    cache.save(join(out_root, label), cols, dict(meta, stats=stats))
    print(f"[VIS] {label}: bin {S.names[b]}, {n_visits} visits, {len(dloops)} D-loops "
          f"({time.time() - t0:.0f} s)", flush=True)


def pick_bins(qmap, targets):
    # bin whose q is the closest (in log) to each target
    q = qmap.homologous()
    ok = np.flatnonzero(q > 0)
    return {t: int(ok[np.argmin(np.abs(np.log(q[ok]) - np.log(t)))]) for t in targets}


if __name__ == "__main__":
    I = "/home/nicolas/Documents/projects-data/sherpa/inputs"
    OUT = "/home/nicolas/Documents/projects-data/sherpa/outputs/reduced/visit_harness/Lys2_LY"
    # A / B: reference parameters, 60 min visits.
    # E: D-loops never leave (koff2 = kdext = 0), so only their births are seen, 30 min visits.
    # F: rdh54_per_kb 0 / 2 / 5 / 20 (setup redone per value below).
    RUN = "F"
    n_minutes, overrides = {"A": (60, None), "E": (30, {"r_off2": 0.0, "r_dext": 0.0}), "F": (30, None)}[RUN]
    setup(yaml_path="yaml/Lys2_LY.yaml",
          fasta=f"{I}/genomes/S288c-Lys2.fa",
          npz_path=f"{I}/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw.npz",
          n_minutes=n_minutes, overrides=overrides)
    qmap = Qmap(f"{I}/qmap/Lys2_LY__AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb__5kb_raw__eps0.01")
    Q = qmap.homologous()
    assert qmap.dsb_bin == S.dsb

    # A: Q grid, filament fully resected, 60 min visits
    grid = pick_bins(qmap, [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1])
    grid = {"dsb": S.dsb, **{f"q{t:g}": b for t, b in grid.items()}, "donor": 140}
    # B: same Q, other neighbourhood. 139 = bin next to the donor (q 0.311 vs 0.308 in the donor bin),
    # and for q 1e-3 / 1e-2 a bin with the same q on another chromosome
    grid["donor_next"] = 139
    chrom = np.array([int(n.split(":")[0]) for n in S.names])
    for label in ("q0.001", "q0.01"):
        b = grid[label]
        other = np.flatnonzero((chrom != chrom[b]) & (Q > 0))
        grid[f"{label}_other"] = int(other[np.argmin(np.abs(np.log(Q[other]) - np.log(Q[b])))])
    os.makedirs(OUT, exist_ok=True)
    with open(join(OUT, "bins.json"), "w") as fh:
        json.dump({label: float(Q[b]) for label, b in grid.items()}, fh, indent=2)
    for label, b in grid.items():
        print(f"[VIS] {label:>10}  bin {b:>5}  {S.names[b]:>12}  q = {Q[b]:.3g}", flush=True)
    if RUN == "E":
        grid = {k: b for k, b in grid.items() if not k.endswith(("_other", "_next"))}
    if RUN != "F":
        for label, b in grid.items():
            run_condition(OUT, f"{RUN}_{label}", b, n_visits=2000)
    else:
        # F: Rdh54 density, everything else at the reference, 30 min visits
        for rdh in (0, 2, 5, 20):
            setup(yaml_path="yaml/Lys2_LY.yaml", fasta=f"{I}/genomes/S288c-Lys2.fa",
                  npz_path=f"{I}/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw.npz",
                  n_minutes=30, overrides={"rdh54_per_kb": rdh})
            for label in ("q0.001", "q0.01", "q0.1", "donor"):
                run_condition(OUT, f"F_rdh{rdh}_{label}", grid[label], n_visits=2000)
