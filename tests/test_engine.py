"""The bricks of the engine: the filament event by event, the pools, the cache.

The state of the filament is checked against a naive computation, from the sequences alone.
"""

import os
import pickle
import random
import shutil
import subprocess
import sys

import numpy as np
import pytest
from numba import njit, typeof
from numba.core import config as numba_config

import sherpa.model.engine.dloop as dl
import sherpa.model.engine.fragment as fr
import sherpa.model.engine.pool as pl
import sherpa.model.engine.sites as st
import sherpa.model.kinetics as kn
from conftest import PARAMETERS
from sherpa.model.engine import bridge, compiler, loop
from sherpa.model.engine.genome import Sequences
from sherpa.model.engine.pairs import Pairs
from sherpa.model.engine.params import Params
from sherpa.model.rates import Rates
from test_run import fingerprint, run, sim_dirs

KSIZE, SPACING, MM_GAP, SIZE = 8, 1, 4, 400
FROM_RATES = ("frag_fates", "p_frag_max", "koff2", "s_mm", "k_clip", "k_dext", "dt", "l_commit",
              "l_flap", "rdh54_blocks")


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

    names = ("k_off1", "k_dloop", "koff1_adj", "l_commit", "rdh54_per_kb", "k_off2", "k_dext",
             "k_clip", "l_flap", "l_ref", "l_half", "s_mm")
    rates = Rates(ksize=KSIZE, size=SIZE, rdh54_blocks_elongation=rdh54_blocks,
                  time_grid=kn.build_time_grid(PARAMETERS), **{k: PARAMETERS[k] for k in names})
    columns = [np.array(x) for x in list(zip(*pairs))[:4]]
    table = Pairs(columns[0].astype(np.uint16), columns[1].astype(np.int32),
                  columns[2].astype(np.int16), columns[3].astype(np.int8), np.zeros(1, np.int64))
    return rng, rates, seqs, table, pairs


def mismatches(seqs, seq, shift, first, last):
    """The mismatches of the filament with its donor from nt `first` to `last`, None where the
    donor ends. `shift`: place on the donor - place on the filament."""
    start, size = seqs.offset[seq]
    return [seqs.filament[q] != seqs.bases[start + q + shift] if 0 <= q + shift < size else None
            for q in range(first, last + 1)]


def reach(seqs, seq, shift, q, step, limit):
    """Pair from nt q on, one nt at a time (step +1 or -1), up to `limit`: the last nt paired."""
    previous = None
    while q != limit + step:
        (mm,) = mismatches(seqs, seq, shift, q, q)
        if mm is None or (mm and previous is not None and abs(q - previous) <= MM_GAP):
            break
        previous = q if mm else previous
        q += step
    return q - step


def check(fragments, dloops, sites, seqs, rates, rdh54, front, blocks):
    """The whole state after the growth, computed again from the place and the donor of each
    joint."""
    # a table made by compiled code comes back without `row.field`: the view restores it
    rows = fragments.rows.view(fr.FRAGMENT)
    live = fragments.live.keys[:fragments.live.n[0]].tolist()
    growing = set(fragments.growing.keys[:fragments.growing.n[0]].tolist())
    joints = [(s, int(rows[s].end)) for s in live]
    joints += [(int(d.start), int(d.end)) for d in alive(dloops)]
    joints.sort()
    assert all(a[1] < b[0] for a, b in zip(joints, joints[1:]))         # no overlap
    starts = [a for a, _ in joints]
    assert np.flatnonzero(sites.starts).tolist() == starts

    covers = [sum(a - KSIZE + 1 - SPACING <= i <= b + SPACING for a, b in joints) + (i < front)
              for i in range(SIZE - KSIZE + 1)]
    assert sites.covers.tolist() == covers
    assert (sites.n_free[0], sites.front[0]) == (covers.count(0), front)

    for s in live:
        f = rows[s]
        shift = f.donor_start - s
        limit = min([r - 1 for r in rdh54 if blocks and r > s + KSIZE - 1] + [SIZE - 1])
        wall = reach(seqs, f.seq, shift, s + KSIZE, 1, limit)
        assert f.wall == wall
        assert f.end == min([wall] + [a - 1 for a in starts if a > s])
        assert (s in growing) == (f.end < wall) == (f.blocker >= 0)
        assert f.n_mm == sum(mismatches(seqs, f.seq, shift, s, f.end))
        assert (f.p_off, f.p_any) == tuple(rates.frag_fates[f.end - s + 1 - f.n_mm])


def alive(dloops):
    return [dloops.rows[i] for i in dloops.live.keys[:dloops.live.n[0]].tolist()]


def check_new_dloop(d, f, s, others, seqs, params, rates, rdh54, front):
    """D-loop d, just formed by fragment f that started at s."""
    shift = f["donor_start"] - s
    first = max([front] + [r + 1 for r in rdh54 if r <= f["end"]]
                + [o.end + 1 for o in others if o.end < s])
    assert (d.start, d.end) == (reach(seqs, d.seq, shift, f["end"], -1, first), f["end"])
    assert d.n_mm == sum(mismatches(seqs, d.seq, shift, d.start, d.end))
    assert d.tail_3p == SIZE - 1 - reach(seqs, d.seq, shift, d.end + 1, 1, SIZE - 1)
    assert d.needs_clip == (d.tail_3p >= rates.l_flap)
    assert d.end - d.start + 1 - d.n_mm >= rates.l_commit


def check_fates(d, rates):
    """koff2 against the next step, kclip or kdext."""
    koff2 = rates.koff2[d.end - d.start + 1 - d.n_mm] * rates.s_mm ** d.n_mm
    p_off, p_next = rates.time_grid.competing_rates_to_probs(
        koff2, rates.k_clip if d.needs_clip else rates.k_dext)
    assert (d.p_off, d.p_any) == pytest.approx((p_off, p_off + p_next), rel=1e-12)


@pytest.mark.parametrize("divergence, rdh54_blocks", [(0.0, True), (0.05, True), (0.15, False)])
def test_every_event_leaves_the_right_state(divergence, rdh54_blocks):
    """Cells lived event by event. The test decides what happens: no random draw in the engine."""
    seen = dict.fromkeys(("blocked", "dloop", "refused", "clip", "reversal", "swept", "mismatch"), 0)
    for seed in range(12):
        rng, rates, seqs, table, pairs = world(seed, divergence, rdh54_blocks)
        cell_level = {name: kind() for name, kind in Params.__annotations__.items()
                      if name not in FROM_RATES}
        params = bridge.to_params(rates, **{
            **cell_level, "ksize": KSIZE, "spacing": SPACING, "mm_gap": MM_GAP})
        rdh54 = np.array(sorted(rng.randrange(SIZE) for _ in range(rng.choice((0, 2, 5)))), np.int64)
        front = rng.choice((0, 150, SIZE))
        fragments, dloops, sites = new_cell(SIZE, front, np.zeros(200, dl.DLOOP), params)
        rows = fragments.rows.view(fr.FRAGMENT)

        def live():
            return sorted(fragments.live.keys[:fragments.live.n[0]].tolist())

        for t in range(1, 80):
            front = max(front - rng.randrange(20), 0)
            st.advance_front(sites, front)

            for _ in range(3):                                          # kon
                pair = rng.randrange(len(pairs))
                if sites.covers[pairs[pair][0]] == 0:
                    fr.bind(fragments, sites, table, params, pair, 0, t)

            grow_all(fragments, sites, seqs, params, rdh54)             # growth
            seen["blocked"] += any(rows[s].blocker >= 0 for s in live())
            seen["mismatch"] += any(rows[s].n_mm for s in live())
            check(fragments, dloops, sites, seqs, rates, rdh54, front, rdh54_blocks)

            if live() and rng.random() < 0.4:                           # kdloop
                s, before = rng.choice(live()), len(live())
                f, others = {k: int(rows[s][k]) for k in ("end", "donor_start")}, alive(dloops)
                n = dloops.n[0]
                form(fragments, dloops, sites, seqs, params, rdh54, s, t)
                if dloops.n[0] > n:
                    d = dloops.rows[n]
                    check_new_dloop(d, f, s, others, seqs, params, rates, rdh54, front)
                    assert not [x for x in live() if x <= d.end and rows[x].end >= d.start]
                    seen["dloop"] += 1
                    seen["swept"] += before - len(live()) > 1
                else:
                    assert len(live()) == before
                    seen["refused"] += 1

            if live() and rng.random() < 0.5:                           # koff1
                fr.unbind(fragments, sites, params, rng.choice(live()))

            for i in sorted(dloops.live.keys[:dloops.live.n[0]].tolist()):   # kclip, koff2
                if dloops.rows[i].needs_clip and rng.random() < 0.2:
                    clip(dloops, params, i, t)
                    assert (dloops.rows[i].needs_clip, dloops.rows[i].t_clip) == (0, t)
                    seen["clip"] += 1
                check_fates(dloops.rows[i], rates)
                if rng.random() < 0.2:
                    dl.dissolve(dloops, sites, params, i)
                    seen["reversal"] += 1

    # a test that never met an event proves nothing about it
    assert all(n > 0 for event, n in seen.items() if event != "mismatch" or divergence), seen


# --- A whole cell ---------------------------------------------------------------------------------

def test_a_full_table_of_dloops_changes_nothing(monkeypatch, tiny_genome, make_config, tmp_path):
    """The cell starts again with more room and the same seed. And run_cell was compiled once:
    warm_up announced the right types, or every worker would compile it again."""
    config = make_config(n_cells=3)
    batches = {}
    for rows in (256, 1):
        monkeypatch.setattr(bridge, "DLOOP_ROWS", rows)
        batches[rows] = run(monkeypatch, tiny_genome, config, tmp_path / str(rows), "-K")
    a, b = ([fingerprint(d) for d in sim_dirs(batches[rows])] for rows in (256, 1))
    assert a == b
    if not numba_config.DISABLE_JIT:
        assert len(loop.run_cell.signatures) == 1


def test_a_worker_that_is_not_forked_does_not_compile_again(monkeypatch, tiny_genome, make_config,
                                                            tmp_path):
    """macOS: the inputs go through pickle. For numba a read-only array is another type, and
    pickle loses this status."""
    seen, warm_up = [], bridge.warm_up
    monkeypatch.setattr(bridge, "warm_up", lambda inputs: (seen.append(inputs), warm_up(inputs)))
    run(monkeypatch, tiny_genome, make_config(n_cells=1), tmp_path / "out")
    (inputs,) = seen
    assert typeof(pickle.loads(pickle.dumps(inputs))) == typeof(inputs)


# --- Pool --------------------------------------------------------------------------------------

def test_pool_behaves_like_a_set():
    rng, pool, reference = random.Random(0), pl.new_pool(50), set()
    for _ in range(2_000):
        key, adding = rng.randrange(50), rng.random() < 0.5
        (pl.add if adding else pl.discard)(pool, key)
        (reference.add if adding else reference.discard)(key)
        members = pool.keys[:pool.n[0]].tolist()
        assert len(members) == len(reference) and set(members) == reference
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
