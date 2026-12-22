"""The parameter sets of run, grid and scan, and their uid."""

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
    return {design.parameters_uid(d["parameters"]) for d in datasets}


# --- the uid of a set ---------------------------------------------------------
# It names the folder of a simulation and gives its seeds: these values must never move.

def test_uid_is_pinned():
    assert design.parameters_uid({"k_on": 1.2, "k_off1": 0.7}) == "9f18d63adafc1f8f"
    assert design.uid_to_seed_int("ffffffff00000000") == 2**32 - 1
    assert design.uid_to_seed_int("0000000a12345678") == 10


def test_uid_is_the_model_only():
    """Neither the order of the yaml, nor what does not change the model."""
    uid = design.parameters_uid({"k_on": 1.2, "k_off1": 0.7})
    assert uid == design.parameters_uid({"k_off1": 0.7, "k_on": 1.2})
    assert uid == design.parameters_uid({"k_on": 1.2, "k_off1": 0.7, "n_cells": 10, "seed_zero": 1,
                                         "dump_every": 60})
    assert uid != design.parameters_uid({"k_on": 1.3, "k_off1": 0.7})


def test_uid_reads_a_number_not_its_writing():
    """Else `sherpa run` and `sherpa grid`, which casts its lists, name the same set differently."""
    fixed = _data(k_on=1, l_commit=20.0, rdh54_blocks_elongation=True)
    in_a_grid = _data(k_on=[1.0, 2.0], l_commit=20, rdh54_blocks_elongation=True)
    assert _uids(design.run_sets(fixed)) == _uids(design.grid_sets(in_a_grid)[:1])


def test_grid_refuses_more_jobs_than_combinations():
    with pytest.raises(ValueError, match="4 jobs for 2 combinations: at most 2"):
        design.grid_sets(_data(k_on=[1.0, 2.0]), job=1, n_jobs=4)
    with pytest.raises(ValueError, match="2 jobs for 1 combinations"):
        design.grid_sets(_data(k_on=1.0), job=2, n_jobs=2)


def test_a_value_written_twice_is_refused():
    twice = _data(l_commit=[15, 20, 15.0], k_on=[1.0, 2.0])
    with pytest.raises(ValueError, match="l_commit: 15 is several times"):
        design.grid_sets(twice)
    with pytest.raises(ValueError, match="l_commit: 15 is several times"):
        design.scan_sets(twice, 8)


# --- the values of a set --------------------------------------------------------

def test_coherent_refuses_drop_dloops_keep_frags():
    assert not design.coherent({"dloops_on_move": "drop", "frags_on_move": "keep"})
    assert design.coherent({"dloops_on_move": "keep", "frags_on_move": "keep"})
    assert design.coherent({"dloops_on_move": "drop", "frags_on_move": "drop"})


# --- run ----------------------------------------------------------------

def test_no_variable_parameter_gives_one_dataset():
    data = _data(k_on=1.2)
    assert design.run_sets(data) == design.grid_sets(data) == [data]
    assert design.scan_sets(data, 8) == ([data], None)


def test_run_pairs_lists_one_to_one():
    datasets = design.run_sets(_data(k_on=[1.0, 2.0, 3.0], k_dloop=[0.1, 0.2, 0.3]))
    assert _values(datasets, "k_on", "k_dloop") == [(1.0, 0.1), (2.0, 0.2), (3.0, 0.3)]


def test_run_refuses_lists_of_unequal_length():
    with pytest.raises(ValueError, match="same length"):
        design.run_sets(_data(k_on=[1.0, 2.0], k_dloop=[0.1, 0.2, 0.3]))


# --- grid -----------------------------------------------------------------

def test_grid_is_the_full_grid():
    datasets = design.grid_sets(_data(k_on=[1.0, 2.0], k_dloop=[0.1, 0.2, 0.3]))
    assert sorted(_values(datasets, "k_on", "k_dloop")) == [
        (k, d) for k in (1.0, 2.0) for d in (0.1, 0.2, 0.3)]


def test_grid_skips_incoherent_moves():
    datasets = design.grid_sets(_data(frags_on_move=["drop", "keep"],
                                      dloops_on_move=["drop", "keep"]))
    assert ("keep", "drop") not in _values(datasets, "frags_on_move", "dloops_on_move")
    assert len(datasets) == 3


def test_grid_jobs_are_a_disjoint_cover():
    data = _data(k_on=[1.0, 2.0, 3.0], k_dloop=[0.1, 0.2, 0.3, 0.4])
    full = design.grid_sets(data)
    jobs = [_uids(design.grid_sets(data, k, 3)) for k in (1, 2, 3)]
    assert set.union(*jobs) == _uids(full)
    assert sum(len(p) for p in jobs) == len(full)


# --- the values of a scan ----------------------------------------------------------

def test_a_range_gives_equal_steps_or_equal_ratios():
    assert design.range_values(0, 3, "linear", 4) == [0, 1, 2, 3]
    assert design.range_values(0.01, 10, "log", 4) == [0.01, 0.1, 1, 10]
    assert design.range_values(0.05, 3, "log", 16)[:4] == [0.05, 0.0657, 0.0863, 0.113]
    assert len(set(design.range_values(100, 100.5, "linear", 16))) == 16      # narrow: more digits


def test_a_whole_number_is_never_twice_in_a_scan():
    """16 values from 12 to 20 fall several times on 15: it is tested once, as every other one."""
    def values(*given):
        return design.scan_values({"l_commit": list(given)}, 16)["l_commit"]

    assert values(12, 20, "linear") == list(range(12, 21))
    assert values(1, 100, "log") == [1, 2, 3, 5, 6, 9, 12, 16, 22, 29, 40, 54, 74, 100]
    assert len(values(12, 36, "linear")) == 16
    with pytest.raises(ValueError, match="l_commit must be a whole number"):
        values(12.5, 36, "linear")


def test_scan_values_follow_the_type_of_the_parameter():
    given = {"k_on": [0.5, 2, "log"], "l_commit": [12, 36, "linear"], "mm_gap_rad51": [0, 9, "linear"],
             "frags_on_move": ["drop", "keep"], "rdh54_blocks_elongation": [True, False], "k_clip": 0.05}
    values = design.scan_values(given, 16)
    assert len(values["k_on"]) == len(values["l_commit"]) == 16
    assert values["mm_gap_rad51"] == list(range(10))                     # no more integers than that
    assert all(isinstance(v, int) for v in values["l_commit"])
    unchanged = ("frags_on_move", "rdh54_blocks_elongation", "k_clip")
    assert all(values[key] == given[key] for key in unchanged)


@pytest.mark.parametrize("given, n, match", [
    ([0.5, 1, 2], 16, "in a scan, write"),
    ([0.5, 2], 16, "in a scan, write"),
    ([0.5, 2, "lin"], 16, "in a scan, write"),
    ([2, 0.5, "log"], 16, "min must be below max"),
    ([0, 2, "log"], 16, "above 0 in log"),
    ([0.5, 2, "log"], 1, "whole number >= 2"),
    ([0.5, 2, "log"], 16.5, "whole number >= 2"),
])
def test_scan_refuses_a_wrong_range(given, n, match):
    with pytest.raises(ValueError, match=match):
        design.scan_values({"k_on": given}, n)


# --- scan -----------------------------------------------------------------------

SCAN_DATA = dict(k_on=[0.5, 1.0, 1.5, 2.0], k_dloop=[0.1, 0.2, 0.3, 0.4],
                tau_cut=[10.0, 20.0, 30.0, 40.0])


def test_scan_is_pinned():
    """The scrambled Sobol stream decides which points a batch holds, and later jobs
    continue it block by block: a change of scipy that moves it breaks that continuity."""
    datasets, meta = design.scan_sets(_data(**SCAN_DATA), 8)
    assert _values(datasets, "k_on", "k_dloop", "tau_cut") == [
        (0.5, 0.3, 10.0), (2.0, 0.2, 30.0), (1.5, 0.4, 20.0), (1.0, 0.1, 40.0),
        (1.0, 0.4, 30.0), (1.5, 0.1, 10.0), (2.0, 0.3, 40.0), (0.5, 0.2, 20.0)]
    assert meta == {"cursor_start": 0, "cursor_end": 8, "n_points": 8, "n_sets": 8,
                    "n_collisions": 0, "n_incoherent": 0}


def test_scan_block_is_balanced():
    """8 points on 4-level grids: every level of every parameter exactly twice."""
    datasets, _ = design.scan_sets(_data(**SCAN_DATA), 8)
    for key in SCAN_DATA:
        counts = pd.Series([d["parameters"][key] for d in datasets]).value_counts()
        assert sorted(counts) == [2, 2, 2, 2]


def test_scan_blocks_continue_the_stream():
    """Block [8, 16) holds the points a draw of 16 meets at ranks 8..15: what --job and
    `scan: block:` rely on to extend a study without redrawing it."""
    fine = [i / 1000 for i in range(1000)]          # fine grids: no snapping collision
    data = _data(k_on=fine, k_dloop=fine)
    whole, _ = design.scan_sets(data, 16)
    later, meta = design.scan_sets(data, 8, 8)
    assert _values(later, "k_on", "k_dloop") == _values(whole, "k_on", "k_dloop")[8:]
    assert (meta["cursor_start"], meta["cursor_end"]) == (8, 16)


def test_scan_counts_grid_collisions():
    """Two levels each: 8 points fall on at most 4 grid points, each kept once."""
    datasets, meta = design.scan_sets(_data(k_on=[1.0, 2.0], k_dloop=[0.1, 0.2]), 8)
    assert len(datasets) == meta["n_sets"] == 4 and meta["n_collisions"] == 4


@pytest.mark.parametrize("n_points, match", [(6, "8"), (18000, "16384 or 32768"), (0, "power of 2")])
def test_scan_refuses_a_number_of_points_that_is_not_a_power_of_2(n_points, match):
    with pytest.raises(ValueError, match=match):
        design.scan_sets(_data(**SCAN_DATA), n_points)


def test_scan_refuses_a_block_off_its_boundary():
    with pytest.raises(ValueError, match="start at a multiple of 8"):
        design.scan_sets(_data(**SCAN_DATA), 8, 4)


@pytest.mark.parametrize("points, block", [(8192, 0), (8192, 1), (16, 3)])
@pytest.mark.parametrize("n_jobs", [1, 2, 4, 8])
def test_jobs_cut_the_study_into_equal_balanced_blocks(points, block, n_jobs):
    """The jobs of a study tile [block x points, (block+1) x points), each a block of
    points/N points on its own boundary."""
    blocks = [design.sobol_job(points, block, k, n_jobs) for k in range(1, n_jobs + 1)]
    assert blocks[0][0] == block * points
    assert all(n == points // n_jobs and first % n == 0 for first, n in blocks)
    assert all(a[0] + a[1] == b[0] for a, b in zip(blocks, blocks[1:]))
    assert blocks[-1][0] + blocks[-1][1] == (block + 1) * points


@pytest.mark.parametrize("points, block, job, n_jobs, match", [
    (12000, 0, 1, 8, "8192 or 16384"),
    (4096.5, 0, 1, 1, "points: must be a whole number"),
    (4096, 0.5, 1, 1, "block: must be a whole number"),
    (8192, 0, 1, 6, "4 or 8 jobs"),
    (8, 0, 1, 16, "at most 8 jobs"),
    (8192, 0, 9, 8, "jobs are 1 to 8"),
    (8192, -1, 1, 1, "block must be >= 0"),
])
def test_sobol_job_refuses_what_would_unbalance_the_study(points, block, job, n_jobs, match):
    with pytest.raises(ValueError, match=match):
        design.sobol_job(points, block, job, n_jobs)
