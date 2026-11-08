"""
Spatial map of one construction: what the filament sees from each Hi-C bin.

In SHERPA a kon seen from bin v draws a bin b with weight H[v, b] * pairs[b], then a
uniform pair inside b (kmer_sampling). So, before any dynamic blocking:

    Z[v]    = H[v] @ bin_pairs
    q[v, d] = H[v] @ donor_pairs[:, d] / Z[v]       P(kon on donor d | filament in v)

H is the hicmap with the hic_epsilon floor of setup_shared_data. jump1 lands
uniformly on the bins that have contacts (landing), jump2 goes back to dsb_bin.
Every spatial hypothesis lives here: change the Hi-C, the floor or the landing
rule and only this cache moves.

usage:
    python -m sherpa.reduced.qmap.build -K KMERUS -W WALLS -H HICMAP -y CONSTRUCTION.yaml -o CACHES
"""

import argparse
import json
import time
from os.path import basename, join

import numpy as np
import yaml

from sherpa.reduced import cache
from sherpa.reduced.hicmap.store import HicMap
from sherpa.reduced.kmerus.store import Kmerus
from sherpa.reduced.qmap.store import Qmap
from sherpa.reduced.walls.store import Walls


def read_construction(path):
    with open(path) as fh:
        conf = yaml.safe_load(fh)
    chrom, pos = conf["filament"]["dsb_pos"].split(":")
    return {
        "name": basename(path).rsplit(".", 1)[0],
        "filament": conf["filament"]["name"],
        "sequence": conf["filament"]["sequence"].lower(),
        "dsb": (int(chrom), int(pos)),
        "donors": [{k: d[k] for k in ("name", "chr", "strand", "start", "end")} for d in conf["donors"]],
        "hic_epsilon": float(conf.get("parameters", {}).get("hic_epsilon", 0.0)),
    }


def spatial_sha1(cons):
    # what a qmap depends on in a construction, beside the filament
    return cache.sha1(json.dumps({"dsb": cons["dsb"], "donors": cons["donors"]}, sort_keys=True).encode())


def describe(walls: Walls, hicmap: HicMap, cons, epsilon):
    return cache.stamp({
        "block": Qmap.BLOCK,
        "version": Qmap.VERSION,
        "key": f"{cons['name']}__{hicmap.meta['key']}__eps{epsilon:g}",
        "inputs": {"walls": walls.id, "hicmap": hicmap.id,
                   "construction": {"name": cons["name"], "sha1": spatial_sha1(cons)}},
        "params": {"hic_epsilon": float(epsilon)},
    })


def floored(H, epsilon):
    # Same floor as Filament.setup_shared_data: a zero contact gets epsilon times
    # what it would be if bins were independent, B[i, j] = s_i * s_j / S
    H = np.array(H, dtype=np.float64)
    if epsilon > 0:
        s = H.sum(axis=1)
        if s.sum() > 0:
            B = np.outer(s, s) / s.sum()
            zero = H == 0
            H[zero] = epsilon * B[zero]
    return H


def build(kmerus: Kmerus, walls: Walls, hicmap: HicMap, cons, epsilon):
    t0 = time.time()
    k = walls.ksize
    n_bins = len(hicmap)

    # Fasta chromosome sizes. Crick positions are strand-local, the bins are on watson.
    chr_size = np.zeros(256, dtype=np.int64)
    for c, s in kmerus.meta["stats"]["chromosomes"].items():
        chr_size[int(c)] = s
    other = np.asarray(hicmap.chr_size)
    differ = [c for c in range(1, len(other)) if other[c] and other[c] != chr_size[c]]
    if differ:
        print(f"[QMP] [WARN] chromosome sizes differ between fasta and cooler on chr {differ}: "
              f"bins near the chromosome ends may be off", flush=True)

    chrom = np.asarray(walls.chrom, dtype=np.int64)
    strand = np.asarray(walls.strand, dtype=np.int64)
    pos = np.asarray(walls.pos, dtype=np.int64)
    wpos = np.where(strand == 0, pos, chr_size[chrom] - pos - k)
    pair_bin = hicmap.bin_of(chrom, wpos)
    kept = pair_bin >= 0                 # SHERPA drops the loci whose bin is not in the cooler
    bin_pairs = np.bincount(pair_bin[kept], minlength=n_bins)

    # Donor = same chr, same strand, seed start inside [start, end] (Donor.is_matched).
    # is_matched also checks the bin against Donor.bins, which only holds the first and
    # last bin of the donor: same thing as long as a donor spans at most 2 bins.
    donors = []
    donor_pairs = np.zeros((n_bins, len(cons["donors"])), dtype=np.int64)
    for j, d in enumerate(cons["donors"]):
        m = kept & (chrom == d["chr"]) & (strand == d["strand"]) & (pos >= d["start"]) & (pos <= d["end"])
        donor_pairs[:, j] = np.bincount(pair_bin[m], minlength=n_bins)
        bins = np.flatnonzero(donor_pairs[:, j]).tolist()
        donors.append(dict(d, bins=bins, n_pairs=int(m.sum())))
        if len(bins) > 2:
            print(f"[QMP] [WARN] donor {d['name']} spans {len(bins)} bins, SHERPA only "
                  f"counts the first and last as homologous", flush=True)

    H = floored(hicmap.contacts, epsilon)
    z = H @ bin_pairs
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.where(z[:, None] > 0, (H @ donor_pairs) / z[:, None], 0.0)

    # jump1: uniform over the bins with at least one contact in the raw map
    has_contacts = ~np.all(np.asarray(hicmap.contacts) == 0, axis=0)
    landing = has_contacts / has_contacts.sum()

    dsb_bin = int(hicmap.bin_of(*cons["dsb"]))
    if dsb_bin < 0:
        raise ValueError(f"DSB {cons['dsb']} falls in no bin of the hicmap")
    print(f"[QMP] {kept.sum():,} / {len(kept):,} pairs binned, q(dsb) = {q[dsb_bin].sum():.3g} "
          f"({time.time() - t0:.1f} s)", flush=True)

    cols = {
        "pair_bin": pair_bin.astype(np.int32),
        "bin_pairs": bin_pairs,
        "donor_pairs": donor_pairs,
        "z": z,
        "q": q,
        "landing": landing,
    }
    stats = {
        "dsb_bin": dsb_bin,
        "donors": donors,
        "n_pairs_dropped": int((~kept).sum()),
        "chr_size_differ": differ,
    }
    return cols, stats


def main():
    p = argparse.ArgumentParser(description="Build the spatial map q of one construction.")
    p.add_argument("-K", "--kmerus", required=True, help="kmerus cache folder")
    p.add_argument("-W", "--walls", required=True, help="walls cache folder")
    p.add_argument("-H", "--hicmap", required=True, help="hicmap cache folder")
    p.add_argument("-y", "--construction", required=True, help="SHERPA yaml (filament, dsb_pos, donors)")
    p.add_argument("-o", "--out", required=True, help="caches root, writes <out>/qmap/<key>/")
    p.add_argument("--epsilon", type=float, default=None, help="Hi-C floor, default hic_epsilon of the yaml")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    kmerus, walls, hicmap = Kmerus(args.kmerus), Walls(args.walls), HicMap(args.hicmap)
    cons = read_construction(args.construction)
    if walls.meta["inputs"]["kmerus"] != kmerus.id:
        raise SystemExit("walls were not built from this kmerus")
    if walls.meta["inputs"]["filament"]["sha1"] != cache.sha1(cons["sequence"].encode()):
        raise SystemExit(f"walls are not built on the filament of {args.construction}")
    epsilon = cons["hic_epsilon"] if args.epsilon is None else args.epsilon

    meta = describe(walls, hicmap, cons, epsilon)
    out_dir = join(args.out, Qmap.BLOCK, meta["key"])
    if cache.is_built(out_dir, meta) and not args.force:
        print(f"[QMP] up to date -> {out_dir}", flush=True)
        return
    cols, stats = build(kmerus, walls, hicmap, cons, epsilon)
    cache.save(out_dir, cols, dict(meta, stats=stats))
    print(f"[QMP] saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
