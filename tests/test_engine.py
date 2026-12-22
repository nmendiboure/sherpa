"""The compiled engine against the Python one: same events, same state after each of them.

No random draw is involved: the test decides which event happens, and both engines apply it.
"""

import os
import random
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from numba import njit

import sherpa.model.engine.dloop as dl
import sherpa.model.engine.fragment as fr
import sherpa.model.engine.pool as pl
import sherpa.model.engine.sites as st
import sherpa.model.joints as jt
import sherpa.model.kinetics as kn
import sherpa.model.tracker as tr
from conftest import PARAMETERS
from sherpa.model.engine import bridge, compiler
from sherpa.model.engine.genome import Sequences
from sherpa.model.engine.pairs import Pairs
from sherpa.model.filament import Filament
from sherpa.model.indexset import IndexedSet

KSIZE, SPACING, MM_GAP, SIZE = 8, 1, 4, 400


# --- The events, compiled -------------------------------------------------------------------

@njit
def new_cell(size, front, rows, params):
    sites = st.new_sites(size, params)
    st.set_front(sites, front)
    return fr.new_fragments(size), dl.new_dloops(rows), sites


@njit
def grow_all(fragments, sites, seqs, params, rdh54):
    for i in range(fragments.growing.n[0] - 1, -1, -1):
        fr.grow(fragments, sites, seqs, params, rdh54, fragments.growing.keys[i])


@njit
def form(fragments, dloops, sites, seqs, params, rdh54, s, t):
    f = fragments.rows[s]
    start, n_mm = dl.span(dloops, sites, seqs, params, rdh54, s, f)
    if f.end - start + 1 - n_mm < params.l_commit:
        return
    live = fragments.live
    for i in range(live.n[0] - 1, -1, -1):
        o = live.keys[i]
        if o <= f.end and fragments.rows[o].end >= start:
            fr.unbind(fragments, sites, params, o)
    dl.invade(dloops, sites, seqs, params, s, f, start, n_mm, t)


@njit
def clip(dloops, params, i, t):
    dl.clip(dloops.rows[i], params, t)



# --- A filament and donors that diverge from it -----------------------------------------------

def world(seed, divergence, rdh54_blocks):
    """A filament, four sequences holding a mutated copy of it, and every k-mer pair."""
    rng = random.Random(seed)
    filament = "".join(rng.choices("acgt", k=SIZE))
    chroms = {}
    for c in (1, 2):
        chroms[c] = {}
        for strand in (0, 1):
            copy = "".join(rng.choice("acgt") if rng.random() < divergence else b for b in filament)
            # cut at both ends, so that the donor can run out before the filament
            copy = copy[rng.randrange(60):SIZE - rng.randrange(60)]
            chroms[c][strand] = (copy + "".join(rng.choices("acgt", k=rng.randrange(80)))).encode()
    row, offset, start = {}, [], 0
    for c, strands in chroms.items():
        for strand, seq in strands.items():
            row[c, strand] = len(offset)
            offset.append((start, len(seq)))
            start += len(seq)
    seqs = Sequences(np.frombuffer(filament.encode(), np.uint8),
                     np.frombuffer(b"".join(s for c in chroms.values() for s in c.values()), np.uint8),
                     np.array(offset, np.int64))
    pairs = [(s, pos, r, r % 3 - 1, c, strand)
             for (c, strand), r in row.items()
             for s in range(SIZE - KSIZE + 1)
             for pos in range(len(chroms[c][strand]) - KSIZE + 1)
             if chroms[c][strand][pos:pos + KSIZE] == filament[s:s + KSIZE].encode()]

    flt = Filament("f", filament, KSIZE, SPACING, 10, 1)
    rates = {k: PARAMETERS[k] for k in ("k_off1", "k_dloop", "koff1_adj", "l_commit", "rdh54_per_kb",
                                        "k_off2", "k_dext", "k_clip", "l_flap", "l_ref", "l_half", "s_mm")}
    flt.bind_dataset_params(**rates, rdh54_blocks_elongation=rdh54_blocks,
                            time_grid=kn.build_time_grid(PARAMETERS))
    columns = [np.array(x) for x in list(zip(*pairs))[:4]]
    table = Pairs(columns[0].astype(np.uint16), columns[1].astype(np.int32),
                  columns[2].astype(np.int16), columns[3].astype(np.int8), np.zeros(1, np.int64))
    return rng, flt, SimpleNamespace(chr_sequences_bytes=chroms), seqs, table, pairs


def bind_python(flt, pair, t):
    """Filament.kmer_sampling for a chosen pair."""
    s, pos, _, donor, chr_, strand = pair
    f = jt.Fragment(uid=s, creation_time=t)
    f.start, f.end, f.size = s, s + KSIZE - 1, KSIZE
    f.donor_chr, f.donor_strand, f.donor_id = chr_, strand, donor
    f.donor_start, f.donor_end = pos, pos + KSIZE - 1
    flt._add_fragment(f)
    flt._extending.add(s)
    flt.rates.set_fragment_fates(f)
    flt.sites.fill(f.start, f.end)


def assert_same_state(flt, fragments, dloops, sites):
    assert sites.covers.tolist() == flt.sites.counts
    assert (sites.n_free[0], sites.front[0]) == (flt.sites.n_open, flt.sites.front)
    live = set(fragments.live.keys[:fragments.live.n[0]].tolist())
    assert live == set(flt.fragments)
    assert set(fragments.growing.keys[:fragments.growing.n[0]].tolist()) == flt._extending
    # a table made by compiled code comes back without `row.field`: the view restores it
    rows = fragments.rows.view(fr.FRAGMENT)
    for s, a in flt.fragments.items():
        b = rows[s]
        assert (a.creation_time, a.end, a.n_mismatches, a.donor_start, a.donor_id) == (
            b.t0, b.end, b.n_mm, b.donor_start, b.donor)
        assert (a.p_off, a.p_any) == (b.p_off, b.p_any)
        if a.wall_end >= 0:
            assert (a.wall_end, a.edge_position) == (b.wall, b.blocker)
    assert set(dloops.live.keys[:dloops.live.n[0]].tolist()) == set(flt.dloops)
    for i, a in flt.dloops.items():
        b = dloops.rows[i]
        assert (a.creation_time, a.start, a.end, a.n_mismatches, a.tail_3p, a.needs_clip) == (
            b.t0, b.start, b.end, b.n_mm, b.tail_3p, bool(b.needs_clip))
        assert (a.p_off, a.p_any) == pytest.approx((b.p_off, b.p_any), rel=1e-12)
    starts = set(flt.fragments) | {d.start for d in flt.dloops.values()}
    assert set(np.flatnonzero(sites.starts).tolist()) == starts


@pytest.mark.parametrize("divergence, rdh54_blocks", [(0.0, True), (0.05, True), (0.15, False)])
def test_same_history_same_state(divergence, rdh54_blocks):
    """Cells lived event by event in both engines."""
    seen = dict.fromkeys(("blocked", "dloop", "clip", "reversal", "swept", "mismatch"), 0)
    for seed in range(12):
        rng, template, genome, seqs, table, pairs = world(seed, divergence, rdh54_blocks)
        params = bridge.to_params(template.rates, KSIZE, SPACING, MM_GAP)
        flt = template.spawn_replicate()
        tracker = tr.Tracker(0, "f", SIZE, 1000, 1, [], ["A", "B"], [], 0)
        flt._rdh54 = sorted(rng.randrange(SIZE) for _ in range(rng.choice((0, 2, 5))))
        rdh54 = np.array(flt._rdh54, np.int64)
        front = rng.choice((0, 150, SIZE))
        flt.resection_front = front
        flt.update_open_sites_full()
        fragments, dloops, sites = new_cell(SIZE, front, np.zeros(200, dl.DLOOP), params)

        for t in range(1, 80):
            front -= rng.randrange(20)
            flt.advance_resection(front)
            st.advance_front(sites, front)

            for _ in range(3):                                          # kon
                pair = rng.randrange(len(pairs))
                if flt.sites.counts[pairs[pair][0]] == 0:
                    bind_python(flt, pairs[pair], t)
                    fr.bind(fragments, sites, table, params, pair, 0, t)

            flt.extend_to_walls(genome, tracker, t, MM_GAP)             # growth
            grow_all(fragments, sites, seqs, params, rdh54)
            seen["blocked"] += any(f.edge_position >= 0 for f in flt.fragments.values())
            seen["mismatch"] += any(f.n_mismatches for f in flt.fragments.values())
            assert_same_state(flt, fragments, dloops, sites)

            if flt.fragments and rng.random() < 0.4:                    # kdloop
                s, before = rng.choice(sorted(flt.fragments)), len(flt.fragments)
                n = len(tracker.dloops)
                flt.dloop_formation(s, t, tracker, genome, MM_GAP)
                form(fragments, dloops, sites, seqs, params, rdh54, s, t)
                seen["dloop"] += len(tracker.dloops) - n
                seen["swept"] += before - len(flt.fragments) > 1

            if flt.fragments and rng.random() < 0.5:                    # koff1
                s = rng.choice(sorted(flt.fragments))
                flt.fragment_disruption([s], t, tracker)
                fr.unbind(fragments, sites, params, s)

            for i in sorted(flt.dloops):                                # kclip, koff2
                if flt.dloops[i].needs_clip and rng.random() < 0.2:
                    flt.dloop_clip(i, t, tracker)
                    clip(dloops, params, i, t)
                    seen["clip"] += 1
                if rng.random() < 0.2:
                    flt.dloop_disruption(i, t, tracker)
                    dl.dissolve(dloops, sites, params, i)
                    seen["reversal"] += 1
            assert_same_state(flt, fragments, dloops, sites)

    # a test that never met an event proves nothing about it
    assert all(n > 0 for event, n in seen.items() if event != "mismatch" or divergence), seen


# --- Pool --------------------------------------------------------------------------------------

def test_pool_behaves_like_indexedset():
    rng, pool, reference = random.Random(0), pl.new_pool(50), IndexedSet()
    for _ in range(2_000):
        key, adding = rng.randrange(50), rng.random() < 0.5
        (pl.add if adding else pl.discard)(pool, key)
        (reference.add if adding else reference.discard)(key)
        assert pool.keys[:pool.n[0]].tolist() == list(reference)
        assert pl.contains(pool, key) == (key in reference)
    pl.clear(pool)
    assert pool.n[0] == 0 and (pool.where == -1).all()


@njit
def count_samples(pool, k, n_draws, seed):
    np.random.seed(seed)
    out, count, twice = np.empty(k, np.int32), np.zeros(len(pool.where), np.int64), 0
    for _ in range(n_draws):
        for i in range(pl.sample(pool, k, out)):
            count[out[i]] += 1
            for j in range(i):
                twice += out[i] == out[j]
    return count, twice


def test_sample_draws_distinct_members_all_equally_likely():
    pool = pl.new_pool(40)
    members = [3, 8, 11, 20, 21, 39]
    for key in members:
        pl.add(pool, key)
    count, twice = count_samples(pool, 3, 60_000, 1)
    assert twice == 0
    assert np.flatnonzero(count).tolist() == members
    assert count[members] == pytest.approx(30_000, rel=0.03)            # 8 standard deviations


def test_sample_never_returns_more_than_the_pool():
    pool, out = pl.new_pool(10), np.zeros(10, np.int32)
    pl.add(pool, 4)
    assert pl.sample(pool, 5, out) == 1 and out[0] == 4


# --- Cache ---------------------------------------------------------------------------------------

EVENTS = "from pkg.compiler import inline\n\n@inline\ndef kon():\n    return {}\n"
LOOP = "from pkg.compiler import compiled\nfrom pkg.events import kon\n\n@compiled\ndef run_cell():\n    return kon()\n"
SHOW = "from pkg.loop import run_cell; print(run_cell(), sum(run_cell.stats.cache_hits.values()))"


def test_the_cache_follows_a_change_in_an_imported_file(tmp_path):
    """What numba alone misses: run_cell is cached, kon changes in another file."""
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "loop.py").write_text(LOOP)
    shutil.copy(compiler.__file__, package)

    def run(value):
        """What run_cell returns, and whether it was read back from the disk."""
        (package / "events.py").write_text(EVENTS.format(value))
        env = {**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"}
        env.pop("NUMBA_CACHE_DIR", None)
        out = subprocess.run([sys.executable, "-c", SHOW], env=env, capture_output=True, text=True,
                             check=True).stdout
        return tuple(int(x) for x in out.split())

    assert run(1) == (1, 0)
    assert run(1) == (1, 1)         # same code: read back
    assert run(200) == (200, 0)     # kon changed: compiled again
    assert run(1) == (1, 1)         # back to the first version: its folder is still there


def test_bounds_checking_has_its_own_signature(monkeypatch):
    before = compiler.signature()
    monkeypatch.setattr(compiler.config, "BOUNDSCHECK", 1)
    assert compiler.signature() != before
