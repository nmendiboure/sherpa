"""
A visit, run by the SHERPA classic Filament: fully resected, empty, pinned in one Hi-C bin for
n_minutes, no jump. Same step loop as Simu._run without the telegraph.

D-loops never leave (koff2 = kdext = 0): their births and sizes are the visit block (theta_M),
what becomes of them is the fate formulas (theta_N). Up to its first D-loop the visit is the
plain one, so S(tau | Q) comes out of the same run. On Lys2_LY at the reference, births + fate
give back the full visit within 4 % (scratch/anchored_phase.py).

Kept raw (one row per D-loop, per visit) so the kernel can be redone without running again;
the per-step state only as mean and mean square over the visits.
"""

import random
import time
from multiprocessing import get_context
from types import SimpleNamespace

import numpy as np
import yaml

import sherpa.classic.classes.donor as dn
import sherpa.classic.classes.filament as fl
import sherpa.classic.classes.genome as gn
import sherpa.classic.classes.kinetics as kn
import sherpa.classic.classes.simulation as sm
import sherpa.classic.classes.tracker as tr
from sherpa.reduced.params.registry import Registry
from sherpa.reduced.visit.store import DLOOP, ROADBLOCK, STATE, VISIT

# Fate switched off: what is measured is the births
FROZEN = {"r_off2": 0.0, "r_dext": 0.0}

S = SimpleNamespace()   # set by setup() and bind(), inherited by the forked workers


class Tracker(tr.Tracker):
    # counts the homologous kon (add_fragment is only called by kmer_sampling)
    __slots__ = ("kon_hom",)

    def add_fragment(self, t, donor_id, size):
        super().add_fragment(t, donor_id, size)
        if donor_id >= 0:
            self.kon_hom += 1


def setup(construction, fasta, npz_path, qmap, n_minutes=60, dt=None):
    # Everything theta does not touch: genome, Hi-C, filament seeds, donors, time grid.
    # The Hi-C floor is the one of the qmap, so q is what kmer_sampling draws from.
    with open(construction) as fh:
        conf = yaml.safe_load(fh)
    p = Registry().select("visit", "fate", "walls", "run").ref
    p.update(n_hours=n_minutes / 60.0, capture_every=1, hic_epsilon=float(qmap.params["hic_epsilon"]))
    p.pop("capture_every_min")
    if dt is not None:
        p["dt"] = float(dt)
    grid = kn.build_time_grid(p)

    npz = np.load(npz_path, allow_pickle=True)
    binsize = int(npz_path.split("_k8_")[1].split("bp")[0])
    chr_bins = [str(b) for b in npz["chr_bins"]]
    blacklist = list(np.flatnonzero(np.all(npz["hic"] == 0.0, axis=0)))
    genome = gn.Genome(fasta_path=fasta, binsize=binsize, blacklist_idx=blacklist, chr_bins=chr_bins)

    fc = conf["filament"]
    chrom, pos = fc["dsb_pos"].split(":")
    dsb = genome.bins_to_idx[f"{chrom}:{int(pos) // binsize * binsize}"]
    if dsb != qmap.dsb_bin:
        raise ValueError(f"DSB bin {dsb} in the npz, {qmap.dsb_bin} in the qmap: not the same bins")
    flt = fl.Filament(fc["name"], fc["sequence"], 8, kmer_spacing=p["kmer_spacing"],
                      n_timepoints=grid.n_timepoints, capture_every=1)
    flt.setup_shared_data(kmerus=npz, hicmap=npz["hic"], dsb_bin_id=dsb, hic_epsilon=p["hic_epsilon"])
    flt.freeze_shared_arrays()

    donors = []
    for i, d in enumerate(conf["donors"]):
        don = dn.Donor.default()
        don.id, don.name, don.chr, don.strand, don.start, don.end = i, d["name"], d["chr"], d["strand"], d["start"], d["end"]
        don.set_positions(bin_size=binsize, genome=genome, k_size=8)
        donors.append(don)

    S.base, S.grid, S.genome, S.flt, S.donors = p, grid, genome, flt, donors
    S.bins_parsed = [(int(b.split(":")[0]), int(b.split(":")[1])) for b in chr_bins]
    S.bin_names = chr_bins


def bind(theta):
    # theta: every visit parameter by name (ThetaM.full), the fate ones stay at ref and frozen
    p = dict(S.base, **theta, **FROZEN)
    grid = S.grid
    S.flt.bind_dataset_params(
        koff1_adj=p["koff1_adj"], l_min=p["l_min"], koff1_clip_nt=p["koff1_clip_nt"],
        rdh54_per_kb=p["rdh54_per_kb"], rdh54_blocks_elongation=p["rdh54_blocks_elongation"],
        r_off2=p["r_off2"], r_dext=p["r_dext"], n_dext=p["n_dext"], l_half=p["l_half"],
        koff2_ref_nt=p["koff2_ref_nt"], reject_stringency_S=p["reject_stringency_S"], time_grid=grid)
    # per-step probabilities as in Simu._build; ev is what Simu._sample_events reads
    p_off1_ready, p_dloop_ready = grid.competing_rates_to_probs(p["r_off1"], p["r_dloop"])
    S.ev = SimpleNamespace(filament=None, kon=grid.rate_to_prob(p["r_on"]), koff1=grid.rate_to_prob(p["r_off1"]),
                           p_koff1_ready=p_off1_ready, p_kdloop_ready=p_dloop_ready,
                           _sample_competing_events=sm.Simu._sample_competing_events)
    S.p = p


def visit(args):
    b, seed = args
    np.random.seed(seed)
    random.seed(seed)
    p, grid, f = S.p, S.grid, S.flt.spawn_replicate()
    n = grid.n_timepoints
    trk = Tracker(cell_id=seed, fil_name=f.name, fil_size=f.size, tp=n, capture=1, bins=[],
                  donors=[d.name for d in S.donors], intra_bins_id=[], dsb_bin_id=-1)
    trk.kon_hom = 0
    ev = SimpleNamespace(**dict(vars(S.ev), filament=f))

    f.resection_front = 0
    f.place_rdh54()
    f.move(b, force=True)
    f.update_open_sites_full()
    gap = p["mm_gap_rad51"]

    state = np.zeros((n, len(STATE)), dtype=np.int64)
    for t in range(n):
        f.extend_all_processively(genome=S.genome, tracker=trk, t=t, mismatch_gap=gap,
                                  r_elong=p["r_elong"], dt_minutes=grid.dt_minutes)
        n_free = f.get_population_sizes()[0]
        kon0, hom0 = trk.counter["n_kon"], trk.kon_hom
        koff1, kdloop, _, _, n_kon = sm.Simu._sample_events(ev)
        for _ in range(n_kon):
            f.kmer_sampling(t=t, donors=S.donors, bins_parsed=S.bins_parsed, tracker=trk)
        for uid in kdloop:
            f.dloop_formation(uid, t=t, tracker=trk, genome=S.genome, mismatch_gap=gap)
        for uid in koff1:
            f.fragment_disruption(uid, t=t, tracker=trk)

        hom = [fr.size for fr in f.fragments.values() if fr.donor_id >= 0]
        ready = f._dloop_ready
        dl_hom = [d.size for d in f.dloops.values() if d.donor_id >= 0]
        state[t] = (n_free, trk.counter["n_kon"] - kon0, trk.kon_hom - hom0,
                    len(f.fragments), len(hom), sum(hom),
                    len(ready), sum(1 for u in ready if f.fragments[u].donor_id >= 0),
                    len(f.dloops), len(dl_hom), sum(dl_hom))

    # nothing leaves, so every D-loop the tracker saw is still on the filament
    t_micro = {uid: r["t_microhomology"] for uid, r in trk.dloops.items()}
    rows = [(0, t_micro[d.uid], d.creation_time, d.size, d.n_mismatches, d.start,
             ROADBLOCK.index(d.roadblock), d.donor_id) for d in f.dloops.values()]
    return state, np.array(rows, dtype=np.int64).reshape(-1, len(DLOOP)), (trk.counter["n_kon"], trk.kon_hom)


def run(b, seeds, workers=1):
    # visits of one (theta, bin), bind() done -> columns of the Visit cache
    t0 = time.time()
    jobs = [(int(b), int(s)) for s in seeds]
    s1 = s2 = 0
    dl, tot = [], []

    def collect(res):
        # states summed as they come: 2000 visits x 1800 steps x 11 would be ~300 MB kept
        nonlocal s1, s2
        for v, (state, d, n) in enumerate(res):
            s1, s2 = s1 + state, s2 + state ** 2
            d[:, 0] = v
            dl.append(d)
            tot.append(n)

    if workers > 1:
        with get_context("fork").Pool(workers) as pool:     # fork: workers inherit S
            collect(pool.imap(visit, jobs, chunksize=max(1, len(jobs) // (8 * workers))))
    else:
        collect(map(visit, jobs))

    dl, tot = np.concatenate(dl), np.array(tot, dtype=np.int64)
    small = {"visit": np.int32, "n_mm": np.int16, "roadblock": np.int8, "donor": np.int16}
    cols = {f"dloop_{c}": dl[:, i].astype(small.get(c, np.int32)) for i, c in enumerate(DLOOP)}
    cols.update({f"visit_{c}": tot[:, i].astype(np.int32) for i, c in enumerate(VISIT)})
    cols["state_mean"] = (s1 / len(jobs)).astype(np.float32)
    cols["state_sq"] = (s2 / len(jobs)).astype(np.float32)
    hom = cols["dloop_donor"] >= 0
    stats = {"bin_name": S.bin_names[b], "n_dloops": int(len(dl)), "n_dloops_hom": int(hom.sum()),
             "visits_with_hom": int(np.unique(cols["dloop_visit"][hom]).size),
             "seconds": round(time.time() - t0, 1)}
    return cols, stats
