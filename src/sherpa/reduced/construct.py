"""
Everything that depends on the filament and the genome, not on theta: walls, qmap, Hi-C and what is
derived from them once. Detail rows are the pairs long enough to hold a D-loop; `site`, `m`, `w3`,
`w5`, `donor` and `bin` are per detail row. donor: index in the construction, -1 off-target.
"""

import numpy as np

from sherpa.reduced import cache
from sherpa.reduced.hicmap.store import HicMap
from sherpa.reduced.molecular.gas import rod_table
from sherpa.reduced.molecular.rates import K, adj
from sherpa.reduced.qmap.build import floored, read_construction, spatial_sha1
from sherpa.reduced.qmap.store import Qmap
from sherpa.reduced.walls.store import Walls


class Construct:
    def __init__(self, walls, qmap, hicmap):
        self.walls, self.qmap, self.hicmap = Walls(walls), Qmap(qmap), HicMap(hicmap)
        w, q = self.walls, self.qmap
        if w.ksize != K:
            raise ValueError(f"walls built with k = {w.ksize}, the model has k = {K}")
        if q.meta["inputs"]["walls"] != w.id or q.meta["inputs"]["hicmap"] != self.hicmap.id:
            raise ValueError("this qmap was not built on these walls and hicmap")
        self.donors = q.donors
        self.dsb = q.dsb_bin
        self.q = np.asarray(q.q)                                # n_bins x n_donors
        self.valid = np.flatnonzero(np.asarray(q.landing) > 0)  # bins a jump can land in
        self.landing = np.asarray(q.landing)

        chrom, strand, pos = (np.asarray(x) for x in (w.chrom, w.strand, w.pos))
        pair_donor = np.full(len(w), -1, dtype=np.int16)
        for i, d in enumerate(q.meta["stats"]["donors"]):
            pair_donor[(chrom == d["chr"]) & (strand == d["strand"]) & (pos >= d["start"]) & (pos <= d["end"])] = i
        self.pair_donor = pair_donor
        matched = w.matched3()
        site, w3 = np.asarray(w.site, dtype=np.int64), np.asarray(w.w3, dtype=np.int64)
        don = pair_donor >= 0
        self.n_sites = int(site.max()) + 1
        self.n_nt = self.n_sites + K - 1                        # sites are kmer starts
        self._pairs = site, w3, matched, don
        self.d_site, self.d_m = site[don], matched[don]

        idx = np.asarray(w.detail_idx)
        pair_bin = np.asarray(q.pair_bin)
        self.bin = pair_bin[idx]
        kept = self.bin >= 0                                    # dropped: no bin in the Hi-C
        self.donor = pair_donor[idx]
        self.is_don, self.is_off = (self.donor >= 0) & kept, (self.donor < 0) & kept
        self.m, self.site, self.w3 = matched[idx], site[idx], w3[idx]
        self.w5 = np.asarray(w.w5, dtype=np.int64)
        ptr = np.asarray(w.mm_ptr)
        row = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
        self._mm_key = np.sort(row * (self.n_nt + 1) + np.asarray(w.mm_pos, dtype=np.int64))
        self._contacts, self._q_off, self._background = None, {}, {}

    def check(self, yaml_path):
        # a yaml of another construction would run on these caches and say nothing
        cons = read_construction(yaml_path)
        if cache.sha1(cons["sequence"].encode()) != self.walls.meta["inputs"]["filament"]["sha1"]:
            raise ValueError(f"{yaml_path}: its filament is not the one of the walls {self.walls.meta['key']}")
        if spatial_sha1(cons) != self.qmap.meta["inputs"]["construction"]["sha1"]:
            raise ValueError(f"{yaml_path}: its DSB or donors are not those of the qmap {self.qmap.meta['key']}")

    @property
    def contacts(self):
        # n_bins x n_bins with the floor of the qmap, loaded on first use
        if self._contacts is None:
            self._contacts = floored(self.hicmap.contacts, float(self.qmap.params["hic_epsilon"]))
        return self._contacts

    def background(self, clip):
        # (rod table, share of the pairs per site, lifetime of a pair in 1 / r_off1), for this koff1 cap
        if clip not in self._background:
            site, w3, matched, don = self._pairs
            self._background[clip] = (*rod_table(site, w3, matched, don, clip), (1 / adj(matched[~don], clip)).mean())
        return self._background[clip]

    def n_mm(self, rows, lo, hi):
        # mismatches of each detail row inside [lo, hi] on the filament
        b = rows * (self.n_nt + 1)
        return np.searchsorted(self._mm_key, b + hi, side="right") - np.searchsorted(self._mm_key, b + lo, side="left")

    def q_off(self, l_min):
        # share of the kon seen from each bin landing on a non-donor pair able to reach l_min
        if l_min not in self._q_off:
            pb = np.asarray(self.qmap.pair_bin)
            ok = (pb >= 0) & (self.pair_donor < 0) & (self.walls.matched3() >= l_min)
            off = np.bincount(pb[ok], minlength=len(self.qmap)).astype(float)
            z = np.asarray(self.qmap.z)
            self._q_off[l_min] = np.where(z > 0, (self.contacts @ off) / np.where(z > 0, z, 1), 0.0)
        return self._q_off[l_min]
