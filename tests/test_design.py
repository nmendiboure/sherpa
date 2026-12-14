"""Design of experiments: create_dataset in its three modes."""

import pandas as pd
import pytest

import sherpa.design as design


def _data(**params):
    base = {"seed_zero": 1999, "n_cells": 10, "k_off1": 0.7,
            "frags_on_move": "drop", "dloops_on_move": "anchor"}
    return {"parameters": {**base, **params}}


def _values(datasets, *keys):
    return [tuple(d["parameters"][k] for k in keys) for d in datasets]


def _uids(datasets):
    return {design.get_unique_hashuid({k: v for k, v in d["parameters"].items()
                                   if k not in design._UID_IGNORE_KEYS}) for d in datasets}


# --- small helpers -----------------------------------------------------------

@pytest.mark.parametrize("u, m, expected", [(0.0, 4, 0), (0.24, 4, 0), (0.25, 4, 1),
                                            (0.999, 4, 3), (1.0, 4, 3), (-0.1, 4, 0)])
def test_u_to_index(u, m, expected):
    assert design._u_to_index(u, m) == expected


@pytest.mark.parametrize("n, expected", [(0, 1), (1, 1), (2, 2), (3, 4), (1000, 1024), (1024, 1024)])
def test_next_pow2(n, expected):
    assert design._next_pow2(n) == expected


def test_coherent_refuses_drop_dloops_keep_frags():
    assert not design._coherent({"dloops_on_move": "drop", "frags_on_move": "keep"})
    assert design._coherent({"dloops_on_move": "keep", "frags_on_move": "keep"})
    assert design._coherent({"dloops_on_move": "drop", "frags_on_move": "drop"})


def test_sanitize_param_casts_to_declared_type():
    assert design._sanitize_param("n_cells", "12") == 12
    assert design._sanitize_param("k_on", "1") == 1.0
    assert design._sanitize_param("rdh54_blocks_elongation", "True") is True
    assert design._sanitize_param("dloops_on_move", " Anchor ") == "anchor"
    assert design._sanitize_param("not_a_param", "x") == "x"


# --- sequential ----------------------------------------------------------------

def test_no_variable_parameter_gives_one_dataset():
    data = _data(k_on=1.2)
    datasets, meta = design.create_dataset(data)
    assert datasets == [data] and meta is None


def test_sequential_pairs_lists_one_to_one():
    datasets, _ = design.create_dataset(_data(k_on=[1.0, 2.0, 3.0], k_dloop=[0.1, 0.2, 0.3]))
    assert _values(datasets, "k_on", "k_dloop") == [(1.0, 0.1), (2.0, 0.2), (3.0, 0.3)]


def test_sequential_refuses_lists_of_unequal_length():
    with pytest.raises(ValueError, match="same length"):
        design.create_dataset(_data(k_on=[1.0, 2.0], k_dloop=[0.1, 0.2, 0.3]))


# --- factorial -----------------------------------------------------------------

def test_factorial_is_the_full_grid():
    datasets, _ = design.create_dataset(_data(k_on=[1.0, 2.0], k_dloop=[0.1, 0.2, 0.3]),
                                     mode="factorial")
    assert sorted(_values(datasets, "k_on", "k_dloop")) == [
        (k, d) for k in (1.0, 2.0) for d in (0.1, 0.2, 0.3)]


def test_factorial_skips_incoherent_moves():
    datasets, _ = design.create_dataset(_data(frags_on_move=["drop", "keep"],
                                           dloops_on_move=["drop", "keep"]),
                                     mode="factorial")
    assert ("keep", "drop") not in _values(datasets, "frags_on_move", "dloops_on_move")
    assert len(datasets) == 3


def test_factorial_has_no_cap():
    datasets, _ = design.create_dataset(_data(k_on=[float(i) for i in range(50)],
                                              k_dloop=[float(i) for i in range(100)]),
                                        mode="factorial")
    assert len(datasets) == 5000


def test_factorial_parts_are_a_disjoint_cover():
    data = _data(k_on=[1.0, 2.0, 3.0], k_dloop=[0.1, 0.2, 0.3, 0.4])
    full, _ = design.create_dataset(data, mode="factorial")
    parts = [_uids(design.create_dataset(data, mode="factorial",
                                      part_id=p, n_parts=3)[0]) for p in range(3)]
    assert set.union(*parts) == _uids(full)
    assert sum(len(p) for p in parts) == len(full)


def test_existing_uids_are_excluded():
    data = _data(k_on=[1.0, 2.0, 3.0])
    full, _ = design.create_dataset(data, mode="factorial")
    done = pd.DataFrame({"uid": sorted(_uids(full[:1])), "seed_zero": [1999]})
    rest, _ = design.create_dataset(data, mode="factorial", df_existing_params=done)
    assert _values(rest, "k_on") == [(2.0,), (3.0,)]


def test_existing_with_another_seed_is_refused():
    done = pd.DataFrame({"uid": ["0" * 16], "seed_zero": [1]})
    with pytest.raises(ValueError, match="seed_zero"):
        design.create_dataset(_data(k_on=[1.0, 2.0]), mode="factorial",
                           df_existing_params=done)


# --- qmc -----------------------------------------------------------------------

QMC_DATA = dict(k_on=[0.5, 1.0, 1.5, 2.0], k_dloop=[0.1, 0.2, 0.3, 0.4],
                tau_cut=[10.0, 20.0, 30.0, 40.0])


def test_qmc_is_pinned():
    """The scrambled Sobol stream decides which points a batch holds, and later shards
    continue it block by block: a change of scipy that moves it breaks that continuity."""
    datasets, meta = design.create_dataset(_data(**QMC_DATA), mode="qmc", n_points=8)
    assert _values(datasets, "k_on", "k_dloop", "tau_cut") == [
        (0.5, 0.3, 10.0), (2.0, 0.2, 30.0), (1.5, 0.4, 20.0), (1.0, 0.1, 40.0),
        (1.0, 0.4, 30.0), (1.5, 0.1, 10.0), (2.0, 0.3, 40.0), (0.5, 0.2, 20.0)]
    assert meta == {"cursor_start": 0, "cursor_end": 8, "n_points": 8, "n_sets": 8,
                    "n_collisions": 0, "n_incoherent": 0, "n_excluded": 0}


def test_qmc_block_is_balanced():
    """8 points on 4-level grids: every level of every parameter exactly twice."""
    datasets, _ = design.create_dataset(_data(**QMC_DATA), mode="qmc", n_points=8)
    for key in QMC_DATA:
        counts = pd.Series([d["parameters"][key] for d in datasets]).value_counts()
        assert sorted(counts) == [2, 2, 2, 2]


def test_qmc_blocks_continue_the_stream():
    """Block [8, 16) holds the points a draw of 16 meets at ranks 8..15: what --shard-id and
    --cursor-start rely on to extend a study without redrawing it."""
    fine = [i / 1000 for i in range(1000)]          # fine grids: no snapping collision
    data = _data(k_on=fine, k_dloop=fine)
    whole, _ = design.create_dataset(data, mode="qmc", n_points=16)
    later, meta = design.create_dataset(data, mode="qmc", n_points=8, cursor_start=8)
    assert _values(later, "k_on", "k_dloop") == _values(whole, "k_on", "k_dloop")[8:]
    assert (meta["cursor_start"], meta["cursor_end"]) == (8, 16)


def test_qmc_counts_grid_collisions():
    """Two levels each: 8 points fall on at most 4 grid points, each kept once."""
    datasets, meta = design.create_dataset(_data(k_on=[1.0, 2.0], k_dloop=[0.1, 0.2]),
                                           mode="qmc", n_points=8)
    assert len(datasets) == meta["n_sets"] == 4 and meta["n_collisions"] == 4


@pytest.mark.parametrize("n_points, match", [(6, "8"), (18000, "16384 or 32768"), (0, "power of 2")])
def test_qmc_refuses_a_number_of_points_that_is_not_a_power_of_2(n_points, match):
    with pytest.raises(ValueError, match=match):
        design.create_dataset(_data(**QMC_DATA), mode="qmc", n_points=n_points)


def test_qmc_refuses_a_block_off_its_boundary():
    with pytest.raises(ValueError, match="start at a multiple of 8"):
        design.create_dataset(_data(**QMC_DATA), mode="qmc", n_points=8, cursor_start=4)


@pytest.mark.parametrize("points, block", [(8192, 0), (8192, 1), (16, 3)])
@pytest.mark.parametrize("n_shards", [1, 2, 4, 8])
def test_shards_cut_the_study_into_equal_balanced_blocks(points, block, n_shards):
    """The shards of a study tile [block x points, (block+1) x points), each a block of
    points/S points on its own boundary."""
    blocks = [design.sobol_shard(points, block, k, n_shards) for k in range(n_shards)]
    assert blocks[0][0] == block * points
    assert all(n == points // n_shards and first % n == 0 for first, n in blocks)
    assert all(a[0] + a[1] == b[0] for a, b in zip(blocks, blocks[1:]))
    assert blocks[-1][0] + blocks[-1][1] == (block + 1) * points


@pytest.mark.parametrize("points, block, shard, n_shards, match", [
    (12000, 0, 0, 8, "8192 or 16384"),
    (8192, 0, 0, 6, "4 or 8 shards"),
    (8, 0, 0, 16, "at most 8 shards"),
    (8192, 0, 8, 8, "shards are 0 to 7"),
    (8192, -1, 0, 1, "block must be >= 0"),
])
def test_sobol_shard_refuses_what_would_unbalance_the_study(points, block, shard, n_shards, match):
    with pytest.raises(ValueError, match=match):
        design.sobol_shard(points, block, shard, n_shards)


def test_partition_outside_factorial_is_refused():
    with pytest.raises(ValueError, match="factorial"):
        design.create_dataset(_data(k_on=[1.0, 2.0]), mode="qmc", n_points=2, n_parts=2)
