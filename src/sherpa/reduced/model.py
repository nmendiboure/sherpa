"""
The two-layer model of one construction: a table per theta_M (kept, it is the expensive part), then
as many runs of cells as wanted.

    m = Model(Construct(walls, qmap, hicmap))
    res = m.run(params, 20000)          # params by registry name: Registry().from_sherpa(yaml block)
    cur = m.solve(params)               # the same on average, by the master equation: no noise, no single cell
"""

import warnings

from sherpa.reduced.molecular import table as tb
from sherpa.reduced.nuclear.cells import run
from sherpa.reduced.nuclear.master import solve
from sherpa.reduced.params.registry import Registry
from sherpa.reduced.params.theta import ThetaM


class Model:
    def __init__(self, construct, keep=64):
        self.C = construct
        self.names = [*ThetaM().names, "koff1_clip_nt"]     # what a table depends on
        self.keep = keep
        self.registry = Registry()
        self._told = set()
        self._tables = {}
        ref = self.registry.ref
        # what the code and the caches hold, a yaml saying otherwise would not be obeyed
        self.held = {k: ref[k] for k in ("koff1_adj", "kmer_spacing", "rdh54_blocks_elongation")}
        self.held |= {"mm_gap_rad51": construct.walls.params["mm_gap"], "hic_epsilon": construct.qmap.params["hic_epsilon"]}

    def table(self, p):
        key = tuple(float(p[n]) for n in self.names)
        if key not in self._tables:
            if len(self._tables) >= self.keep:
                self._tables.pop(next(iter(self._tables)))
            self._tables[key] = tb.build(p, self.C)
        return self._tables[key]

    def run(self, p, n_cells, seed=0, record=False):
        self.check(p)
        return run(p, self.C, self.table(p), n_cells, seed, record)

    def solve(self, p):
        self.check(p)
        return solve(p, self.C, self.table(p))

    def check(self, p):
        if not (p["shed_frags"] and p["anchor_dloops"]):
            raise ValueError("the model assumes shed_frags and anchor_dloops")
        for k, v in self.held.items():
            if p[k] != v:
                raise ValueError(f"{k} = {p[k]}: the model holds {v}" + (", set by its cache" if k in ("mm_gap_rad51", "hic_epsilon") else ""))
        if p["l_min"] < self.C.walls.l_min_detail:
            raise ValueError(f"l_min = {p['l_min']}: the walls only detail pairs down to {self.C.walls.l_min_detail}, "
                             "rebuild them with a smaller --l-min")
        for k, (lo, hi) in self.registry.outside(p).items():
            if (k, p[k]) not in self._told:     # once per value, a scan stays readable
                self._told.add((k, p[k]))
                warnings.warn(f"{k} = {p[k]} is outside its prior [{lo:g}, {hi:g}], nothing was checked there", stacklevel=3)
