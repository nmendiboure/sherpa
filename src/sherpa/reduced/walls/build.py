"""
Walls of the association table: for every (filament site, genomic locus) pair,
how far pairing can go if nothing else gets in the way.

Only the PERMANENT stops are computed here, the ones written in the sequences:
  3' side : MISMATCH (2 mismatches <= mm_gap apart), FILAMENT_END, DONOR_END
  5' side : filament start, donor start, mismatch pair (Rad54 sweep in dloop_formation)
Rdh54, other fragments / D-loops and the resection front change from cell to cell,
they stay in the simulation (visit).

Pairs come from the kmerus cache, ordered by filament site then genome order. No Hi-C
bin here: the same walls serve every resolution, qmap does the binning.

usage:
    python -m sherpa.reduced.walls.build -K CACHES/kmerus/S288c-Lys2_k8 -n LY -s SEQUENCES.yaml -o CACHES
"""

import argparse
import time
from os.path import join

import numpy as np
import yaml

from sherpa.reduced import cache
from sherpa.reduced.kmerus.store import Kmerus
from sherpa.reduced.walls.store import Walls

WINDOW = 16          # nt compared per pass on the 3' side
CHUNK = 1 << 18      # pairs per pass, keeps the (pairs x WINDOW) arrays ~30 MB

# 3' stop codes, same values as EdgeReason in the SHERPA Fragment
STOP3_DONOR_END = 2
STOP3_FILAMENT_END = 3
STOP3_MISMATCH = 4

# 5' stop codes
STOP5_FILAMENT = 0
STOP5_DONOR = 1
STOP5_MISMATCH = 2


def walls_3p(F, G, a, b, avail, boundary, gap):
    """
    Same walk as Filament._extension_rad51 with an infinite budget, for many pairs
    at once. a / b: first filament / genome index after the seed. avail: nt left
    before one of the sequences runs out. Returns (w3, stop3, n_mm3).
    """
    n = len(a)
    w3 = np.zeros(n, dtype=np.int64)
    n_mm = np.zeros(n, dtype=np.int64)
    stop = np.zeros(n, dtype=np.uint8)
    # last tolerated mismatch, as an offset from a. The seed is exact so no mismatch yet.
    last = np.full(n, -(1 << 40), dtype=np.int64)

    cols = np.arange(WINDOW)
    active = np.arange(n)
    done = 0
    while active.size:
        j = done + cols
        aa, bb, av = a[active], b[active], avail[active]
        valid = j[None, :] < av[:, None]
        fi = np.minimum(aa[:, None] + j, len(F) - 1)
        gi = np.minimum(bb[:, None] + j, len(G) - 1)
        mm = (F[fi] != G[gi]) & valid

        # For each column, the closest mismatch before it (this window or carried over).
        # A mismatch closer than gap to that one ends the extension.
        seen = np.maximum.accumulate(np.where(mm, j, -(1 << 40)), axis=1)
        seen = np.maximum(seen, last[active][:, None])
        prev = np.concatenate([last[active][:, None], seen[:, :-1]], axis=1)
        close = mm & (j - prev <= gap)

        hit = close.any(axis=1)
        end = ~hit & (av <= done + WINDOW)
        n_win = mm.sum(axis=1)

        # stopped on a mismatch: everything before column c is paired, the
        # mismatches before it were tolerated
        c = close.argmax(axis=1)
        r = active[hit]
        w3[r] = done + c[hit]
        n_mm[r] += np.cumsum(mm, axis=1)[hit, c[hit]] - 1
        stop[r] = STOP3_MISMATCH

        # ran out of sequence
        r = active[end]
        w3[r] = av[end]
        n_mm[r] += n_win[end]
        stop[r] = boundary[r]

        # still going: carry the count and the last mismatch to the next window
        go = ~(hit | end)
        r = active[go]
        n_mm[r] += n_win[go]
        last[r] = seen[go, -1]

        active = r
        done += WINDOW

    return w3, stop, n_mm


def walls_5p(F, G, s, gpos, floor, end, gap):
    """
    5' side of one pair, as dloop_formation does it: Rad54 sweeps 5' from the 3' end,
    and the D-loop starts after the first pair of mismatches closer than gap met on the
    way. floor is the first filament position that has donor in front of it.

    The seed is k exact nt and mm_gap < k + 1, so no such pair can straddle the seed:
    the 5' start does not depend on how far the fragment got on the 3' side.
    Returns (start, stop5, mismatch positions >= start).
    """
    f = F[floor:end + 1]
    g = G[gpos - (s - floor): gpos - (s - floor) + len(f)]
    mm = np.flatnonzero(f != g) + floor
    close = np.flatnonzero(np.diff(mm) <= gap)
    if close.size:
        start = int(mm[close[-1]]) + 1
        return start, STOP5_MISMATCH, mm[mm >= start]
    return floor, (STOP5_DONOR if floor > 0 else STOP5_FILAMENT), mm


def describe(kmerus: Kmerus, name, sequence, mm_gap, l_min_detail):
    return cache.stamp({
        "block": Walls.BLOCK,
        "version": Walls.VERSION,
        "key": f"{name}__{kmerus.meta['key']}__mm{mm_gap}",
        "inputs": {"kmerus": kmerus.id,
                   "filament": {"name": name, "sha1": cache.sha1(sequence.lower().encode())}},
        "params": {"mm_gap": int(mm_gap), "l_min_detail": int(l_min_detail)},
    })


def build(kmerus: Kmerus, sequence, mm_gap, l_min_detail):
    t0 = time.time()
    ksize = kmerus.ksize
    sequence = sequence.lower()

    site, gpos = kmerus.pairs(sequence)      # gpos: seed start in G
    row, pos = kmerus.locate(gpos)
    chrom, strand, gsize = kmerus.seq_chrom[row], kmerus.seq_strand[row], kmerus.seq_size[row]
    n = len(site)
    print(f"[WAL] pairs: {n:,} ({time.time() - t0:.1f} s)", flush=True)

    G = np.asarray(kmerus.genome)
    F = np.frombuffer(sequence.encode(), dtype=np.uint8)
    L = len(F)

    # Sanity: every seed must be an exact k-mer match, else positions are off
    seed = np.arange(ksize)
    bad = (F[site[:, None] + seed] != G[gpos[:, None] + seed]).any(axis=1)
    if bad.any():
        raise ValueError(f"{bad.sum()} seeds do not match the genome: kmerus cache is broken")

    # --- 3' side, all pairs ---
    a = site + ksize
    b = gpos + ksize
    avail_flt = L - a
    avail_don = gsize - (pos + ksize)
    avail = np.minimum(avail_flt, avail_don)
    # same tie rule as _extension_rad51
    boundary = np.where(avail_don <= avail_flt, STOP3_DONOR_END, STOP3_FILAMENT_END)

    w3 = np.empty(n, dtype=np.int64)
    stop3 = np.empty(n, dtype=np.uint8)
    n_mm3 = np.empty(n, dtype=np.int64)
    for i in range(0, n, CHUNK):
        sl = slice(i, i + CHUNK)
        w3[sl], stop3[sl], n_mm3[sl] = walls_3p(F, G, a[sl], b[sl], avail[sl], boundary[sl], mm_gap)
    print(f"[WAL] 3' walls done ({time.time() - t0:.1f} s)", flush=True)

    # --- 5' side + mismatch positions, only for pairs that can reach l_min ---
    detail_idx = np.flatnonzero(ksize + w3 - n_mm3 >= l_min_detail)
    nd = len(detail_idx)
    w5 = np.empty(nd, dtype=np.int64)
    stop5 = np.empty(nd, dtype=np.uint8)
    mm_ptr = np.zeros(nd + 1, dtype=np.int64)
    mm_list = []
    for r, i in enumerate(detail_idx):
        s = site[i]
        floor = max(0, s - pos[i])     # filament 5' end, or donor 5' end
        end = s + ksize - 1 + w3[i]
        start, stop5[r], mm = walls_5p(F, G, s, gpos[i], floor, end, mm_gap)
        w5[r] = s - start
        mm_list.append(mm)
        mm_ptr[r + 1] = mm_ptr[r] + len(mm)
    mm_pos = np.concatenate(mm_list) if mm_list else np.zeros(0, dtype=np.int64)
    print(f"[WAL] 5' walls on {nd:,} pairs (k + w3 - n_mm3 >= {l_min_detail}) "
          f"({time.time() - t0:.1f} s)", flush=True)

    # site, w3, n_mm3, w5 and mm_pos are all bounded by the filament length
    nt = np.uint16 if L <= 0xFFFF else np.uint32
    cols = {
        "site": site.astype(nt),
        "chrom": chrom.astype(np.uint8),
        "strand": strand.astype(np.uint8),
        "pos": pos.astype(np.uint32),
        "w3": w3.astype(nt),
        "stop3": stop3,
        "n_mm3": n_mm3.astype(nt),
        "detail_idx": detail_idx,
        "w5": w5.astype(nt),
        "stop5": stop5,
        "mm_ptr": mm_ptr,
        "mm_pos": mm_pos.astype(nt),
    }
    stats = {"ksize": ksize, "filament_size": L, "n_pairs": int(n), "n_detail": int(nd)}
    return cols, stats


def main():
    p = argparse.ArgumentParser(description="Build the walls cache of one filament.")
    p.add_argument("-K", "--kmerus", required=True, help="kmerus cache folder")
    p.add_argument("-n", "--name", required=True, help="filament name in the sequences file")
    p.add_argument("-s", "--sequences", required=True, help="yaml NAME: SEQUENCE")
    p.add_argument("-o", "--out", required=True, help="caches root, writes <out>/walls/<key>/")
    p.add_argument("--mm-gap", type=int, default=4)
    p.add_argument("--l-min", type=int, default=12, help="smallest l_min that will be asked")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    with open(args.sequences) as fh:
        sequence = yaml.safe_load(fh)[args.name]
    kmerus = Kmerus(args.kmerus)

    meta = describe(kmerus, args.name, sequence, args.mm_gap, args.l_min)
    out_dir = join(args.out, Walls.BLOCK, meta["key"])
    if cache.is_built(out_dir, meta) and not args.force:
        print(f"[WAL] up to date -> {out_dir}", flush=True)
        return
    cols, stats = build(kmerus, sequence, args.mm_gap, args.l_min)
    cache.save(out_dir, cols, dict(meta, stats=stats))
    print(f"[WAL] saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
