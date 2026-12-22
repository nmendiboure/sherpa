"""End to end on the tiny genome: `sherpa run`, then aggregate, compress, extract, merge.

test_run_matches_golden compares every record of a seeded run with a fingerprint kept
in tests/golden/tiny_run.json. It fails on ANY change of the simulated numbers: the
point when refactoring or upgrading numpy/scipy/pandas, where nothing should move.
After a deliberate change of the model, regenerate it and commit the new file:

    SHERPA_UPDATE_GOLDEN=1 pytest tests/test_run.py
"""

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
from os.path import basename, exists, isdir, join

import numpy as np
import pandas as pd
import pytest

import sherpa.cli as main

GOLDEN = join(os.path.dirname(__file__), "golden", "tiny_run.json")
AVERAGES = join(os.path.dirname(__file__), "golden", "python_averages.json")

AGGR_PLOTS = ["dlc_aggregated", "dloops_sizes_hist", "dloops_period_hist", "ecdf",
              "fraction_bp_total", "bins_contacts_aggregated", "4c_profiles"]


def sherpa(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["sherpa", *map(str, argv)])
    main.main()


def run(monkeypatch, tiny_genome, config, outdir, *extra):
    """`sherpa run`, or `sherpa grid` / `sherpa scan` when extra starts with that command."""
    command = "run"
    if extra and extra[0] in ("grid", "scan"):
        command, extra = extra[0], extra[1:]
    sherpa(monkeypatch, command, "-f", tiny_genome["fasta"], "-k", tiny_genome["kmerus"],
           "-o", outdir, "-y", config, "-N", "batch", *extra)
    return join(outdir, "batch")


def sim_dirs(batch):
    return sorted(d for d in glob.glob(join(batch, "*")) if isdir(d))


# --- fingerprint -----------------------------------------------------------------

def _digest(obj: bytes) -> str:
    return hashlib.sha256(obj).hexdigest()[:16]


def _npz_digest(path):
    h = hashlib.sha256()
    with np.load(path, allow_pickle=False) as z:
        for key in sorted(z.files):
            a = z[key]
            if a.dtype.kind == "f":
                a = np.round(a.astype(np.float64), 9)
            h.update(f"{key}|{a.dtype.str}|{a.shape}|".encode())
            h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def fingerprint(sim_dir) -> dict:
    """{record path: digest of its content} for every record of one simulation."""
    out = {}
    for path in sorted(glob.glob(join(sim_dir, "records", "**", "*"), recursive=True)):
        rel = os.path.relpath(path, sim_dir)
        if path.endswith(".npz"):
            out[rel] = _npz_digest(path)
        elif path.endswith(".json"):
            with open(path, encoding="utf-8") as fh:
                out[rel] = _digest(json.dumps(json.load(fh), sort_keys=True).encode())
        elif path.endswith(".tsv.gz"):
            out[rel] = _digest(pd.read_csv(path, sep="\t").to_csv(float_format="%.9g").encode())
    return out


# --- tests -----------------------------------------------------------------------

def test_run_writes_a_batch(monkeypatch, tiny_genome, make_config, tmp_path):
    batch = run(monkeypatch, tiny_genome, make_config(), tmp_path / "out", "--keep-traj")
    (sim,) = sim_dirs(batch)
    uid = basename(sim)

    space = pd.read_csv(join(batch, "parameters_space.tsv"), sep="\t", dtype={"uid": str})
    done = pd.read_csv(join(batch, "completed_datasets.tsv"), sep="\t", dtype={"uid": str})
    assert space["uid"].tolist() == [uid]
    assert done["uid"].tolist() == [uid]
    assert len(glob.glob(join(sim, "records", "trajectories", "*.npz"))) == 4
    assert len(glob.glob(join(sim, "records", "statistics", "*_stats_cell_*.json"))) == 4

    with open(glob.glob(join(sim, "records", "statistics", "*_stats_cell_0.json"))[0]) as fh:
        summary = json.load(fh)["summary"]
    assert summary["n_kon"] > 0 and summary["n_dloops"] > 0   # the run did something
    # the contacts are saved without their zeros
    with np.load(glob.glob(join(sim, "records", "trajectories", "*_cell_0.npz"))[0]) as traj:
        nt = traj["bins_contacts_nt"]
        assert (nt > 0).all() and round(nt.sum() / 60, 3) == summary["nt_in_contact"]   # 60 dumps after 0


def test_sequential_run_prunes_aggregated_records(monkeypatch, tiny_genome, make_config, tmp_path):
    batch = run(monkeypatch, tiny_genome, make_config(), tmp_path / "out", "-A")
    (sim,) = sim_dirs(batch)
    assert not exists(join(sim, "records", "trajectories"))
    assert glob.glob(join(sim, "records", "aggregated", "*_summary_stats.tsv.gz"))


def aggregated(batch) -> dict:
    """{uid/record: digest} of what the aggregation of each simulation leaves."""
    return {(basename(sim), path): digest for sim in sim_dirs(batch)
            for path, digest in fingerprint(sim).items() if "aggregated" in path}


@pytest.mark.parametrize("workers", ["1", "3"])
def test_batches_give_the_same_results_as_single_cells(monkeypatch, tiny_genome, make_config,
                                                       tmp_path, workers):
    """With -A alone the workers add up their cells; with -K too, each cell has its files and the
    aggregation reads them one by one. Two donors: the two halves of the usual one."""
    import yaml
    config = make_config(k_on=[0.6, 1.2], n_cells=30)
    with open(config) as fh:
        conf = yaml.safe_load(fh)
    donor, = conf["donors"]
    middle = (donor["start"] + donor["end"]) // 2
    conf["donors"] = [donor | {"name": "LEFT", "end": middle}, donor | {"name": "RIGHT", "start": middle}]
    with open(config, "w") as fh:
        yaml.safe_dump(conf, fh)
    single = run(monkeypatch, tiny_genome, config, tmp_path / "single", "grid", "-A", "-K", "-w", "3")
    batches = run(monkeypatch, tiny_genome, config, tmp_path / "batches", "grid", "-A", "-w", workers)
    assert len(aggregated(single)) > 10
    assert any("RIGHT_dlc_raw" in path for _, path in aggregated(single))
    assert aggregated(batches) == aggregated(single)


def test_contacts_on_the_broken_chromosome(monkeypatch, tiny_genome, make_config, tmp_path):
    """Counted from the first cell of the first batch: the totals exist before the cell does."""
    import sherpa.records.aggregate as ag
    pooled, pool_cells = [], ag._pool_cells
    monkeypatch.setattr(ag, "_pool_cells", lambda meta: pooled.append(pool_cells(meta)) or pooled[-1])
    run(monkeypatch, tiny_genome, make_config(n_cells=3), tmp_path / "batches", "-A", "-w", "1")
    run(monkeypatch, tiny_genome, make_config(n_cells=3), tmp_path / "single", "-A", "-K", "-w", "1")
    batches, single = pooled
    assert single.nt_intra.any()
    np.testing.assert_array_equal(batches.nt_intra, single.nt_intra)


@pytest.mark.parametrize("change, message", [({"k_onn": 1.0}, "unknown: k_onn"),
                                             ({"dump_every": 45}, "dump_every .* not a multiple"),
                                             ({"n_hours": 1.99}, "n_hours .* not a multiple"),
                                             ({"frags_on_move": "Keep"}, "frags_on_move must be")])
def test_a_wrong_yaml_is_refused(monkeypatch, tiny_genome, make_config, tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        run(monkeypatch, tiny_genome, make_config(**change), tmp_path / "out")


@pytest.mark.parametrize("change, message", [({"dlc_smoothing": 1}, "unknown: dlc_smoothing"),
                                             ({"smoothing_4c": 100}, "smoothing_4c .* not a multiple"),
                                             ({"hours_4c": [1, 3]}, "hours_4c")])
def test_wrong_plots_are_refused(monkeypatch, tiny_genome, make_config, tmp_path, change, message):
    """Before the first cell, not once everything is simulated."""
    import yaml
    config = make_config()
    with open(config) as fh:
        conf = yaml.safe_load(fh)
    conf["plots"]["aggr"] |= change
    with open(config, "w") as fh:
        yaml.safe_dump(conf, fh)
    with pytest.raises(ValueError, match=message):
        run(monkeypatch, tiny_genome, config, tmp_path / "out")


def test_the_same_yaml_serves_for_several_sizes_of_bins():
    from conftest import AGGR, PARAMETERS
    from sherpa.model.kinetics import build_time_grid
    from sherpa.records.aggregate import plot_windows
    grid = build_time_grid(PARAMETERS)
    assert [plot_windows(AGGR, grid, size)["convolution_4c"] for size in (5_000, 10_000, 20_000)] == [2, 1, 0]


def test_dump_every_only_changes_the_curves(monkeypatch, tiny_genome, make_config, tmp_path):
    """The tables are exact to a step dt; a curve recorded less often is the same curve."""
    fine, coarse = (sim_dirs(run(monkeypatch, tiny_genome, make_config(f"{s}.yaml", dump_every=s),
                                 tmp_path / str(s), "-A"))[0] for s in (2, 120))
    assert basename(fine) == basename(coarse)
    records = join("records", "aggregated", "TINY_")
    dloops, stats = (tuple(pd.read_csv(join(sim, records + name), sep="\t") for sim in (fine, coarse))
                     for name in ("dloops.tsv.gz", "summary_stats.tsv.gz"))
    pd.testing.assert_frame_equal(*dloops)
    known = ~stats[0].iloc[:, 0].str.startswith("nt_in_contact")      # an average of the dumps
    pd.testing.assert_frame_equal(stats[0][known], stats[1][known])
    for name in ("ecdf_aggr", "frac_bp_aggr", "DONOR_dlc_crosslinked_aggr", "bins_aggr", "mi_aggr"):
        with np.load(join(fine, f"{records}{name}.npz")) as a, \
                np.load(join(coarse, f"{records}{name}.npz")) as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key][::60] if a[key].ndim else a[key], b[key], key)


def test_the_curves_agree_with_the_table_of_dloops(monkeypatch, tiny_genome, make_config, tmp_path):
    """At each dump, the nt in D-loops of a cell are those of its D-loops present at this time."""
    (sim,) = sim_dirs(run(monkeypatch, tiny_genome, make_config(n_cells=20), tmp_path / "out", "-K"))
    dumps, seen = np.arange(61) * 120, 0
    for path in glob.glob(join(sim, "records", "statistics", "*_dloops_cell_*.npz")):
        traj = path.replace("statistics", "trajectories").replace("_dloops_", "_track_traj_")
        with np.load(path) as d, np.load(traj) as t:
            on_donor = d["type"] == "DONOR"
            here = (d["t_creation"][:, None] <= dumps) & (dumps < (d["t_creation"] + d["period"])[:, None])
            nt = (here * (d["size"] * on_donor)[:, None]).sum(axis=0)
            never_left = np.maximum(d["t_disruption"], d["t_dext"]) == -1
            if not never_left.any():
                np.testing.assert_array_equal(t["DONOR_DLC"], nt)
                seen += nt.any()
    assert seen > 3


def test_totals_of_the_cells(monkeypatch, tiny_genome, make_config, tmp_path):
    """Merging the files of two batches leaves exactly what adding the cells one by one does. The
    contacts on the broken chromosome, which only a figure shows, are counted again from the matrix."""
    from sherpa.records.aggregate import _load_metadata, _pool_cells
    from sherpa.records.totals import batch_path
    (sim,) = sim_dirs(run(monkeypatch, tiny_genome, make_config(n_cells=7), tmp_path / "out", "-K"))
    meta = _load_metadata(sim)
    whole = _pool_cells(meta)
    for cells in ([0, 1, 2], [3, 4, 5, 6]):
        part = _pool_cells(meta | {"cells_list": cells, "n_cells": len(cells)})
        part.save(batch_path(meta["trajs_dir"], meta["filament_name"], cells[0]))
    merged = _pool_cells(_load_metadata(sim))

    def content(totals):
        return {**vars(totals), "dloops": {k: np.concatenate(v) for k, v in totals.dloops.items()}}
    np.testing.assert_equal(content(merged), content(whole))
    assert whole.n == 7 and whole.nt_intra.any() and (whole.nt_intra < whole.nt).any()

    shape = whole.contacts.shape
    for row, c in enumerate(whole.cells):
        with np.load(glob.glob(join(sim, "records", "trajectories", f"*_cell_{c}.npz"))[0]) as traj:
            matrix = np.zeros(shape, int)
            matrix.ravel()[traj["bins_contacts_at"]] = traj["bins_contacts_nt"]
        assert (whole.nt[row] == matrix.sum(axis=1)).all()
        assert (whole.nt_intra[row] == matrix[:, meta["intra_bins_ids"]].sum(axis=1)).all()


def test_batches_cover_every_cell_once():
    from sherpa.run.orchestrator import cut_batches
    for n_cells, size, alone in ((1, 1, []), (10, 3, []), (10, 3, [0, 4, 5, 9]), (7, 50, [3])):
        batches = cut_batches(n_cells, size, alone)
        assert [c for cells in batches for c in cells] == list(range(n_cells))
        assert max(map(len, batches)) <= size
        assert all(range(c, c + 1) in batches for c in alone)


def test_a_failed_batch_is_not_counted_twice(monkeypatch, tiny_genome, make_config, tmp_path):
    """A cell fails: the rest of its batch is kept. The same command, with other workers and so
    other batches, starts the simulation again and counts each cell once."""
    from sherpa.records.totals import batch_files, cells_of
    config = make_config(n_cells=30)
    with monkeypatch.context() as m:
        crash(m, lambda cell, p: cell == 8)
        with pytest.raises(SystemExit):
            run(m, tiny_genome, config, tmp_path / "a", "-A", "-w", "3")
    (sim,) = sim_dirs(tmp_path / "a" / "batch")
    kept = [c for path in batch_files(join(sim, "records", "trajectories")) for c in cells_of(path)]
    assert kept == [c for c in range(30) if c != 8]

    again = run(monkeypatch, tiny_genome, config, tmp_path / "a", "-A", "-w", "1")
    direct = run(monkeypatch, tiny_genome, config, tmp_path / "b", "-A", "-w", "3")
    assert aggregated(again) == aggregated(direct)


def test_records_are_kept_when_not_aggregated(monkeypatch, tiny_genome, make_config, tmp_path):
    """Without -A nothing has pooled the cells yet: removing them would lose the run."""
    batch = run(monkeypatch, tiny_genome, make_config(n_cells=2), tmp_path / "out")
    (sim,) = sim_dirs(batch)
    assert len(glob.glob(join(sim, "records", "trajectories", "*.npz"))) == 2


def test_sequential_run_honours_compress(monkeypatch, tiny_genome, make_config, tmp_path):
    batch = run(monkeypatch, tiny_genome, make_config(n_cells=2), tmp_path / "out", "-C", "-A")
    assert len(glob.glob(join(batch, "*.tar"))) == 1 and not sim_dirs(batch)


def test_tmpdir_writes_on_scratch(monkeypatch, tiny_genome, make_config, tmp_path):
    """-T writes in the scratch directory, then archives into the batch."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    batch = run(monkeypatch, tiny_genome, make_config(n_cells=2), tmp_path / "out",
                "-A", "-T", scratch)
    assert len(glob.glob(join(batch, "*.tar"))) == 1
    assert not os.listdir(scratch)


def test_cells_overrides_the_yaml(monkeypatch, tiny_genome, make_config, tmp_path):
    """-n 2 runs 2 cells of a 4-cell yaml, under the same uid; the batch's yaml copy says 2."""
    config = make_config()
    full = run(monkeypatch, tiny_genome, config, tmp_path / "full", "-K")
    short = run(monkeypatch, tiny_genome, config, tmp_path / "short", "-K", "-n", "2")
    (sim,) = sim_dirs(short)
    assert [basename(d) for d in sim_dirs(full)] == [basename(sim)]
    assert len(glob.glob(join(sim, "records", "trajectories", "*.npz"))) == 2
    space = pd.read_csv(join(short, "parameters_space.tsv"), sep="\t")
    assert space["n_cells"].tolist() == [2]
    with open(join(short, basename(config))) as fh:
        assert "n_cells: 2" in fh.read()


def test_run_on_one_worker_runs_in_this_process(monkeypatch, tiny_genome, make_config, tmp_path):
    """-w 1: no pool, every cell in the main process (what profile and a debugger need)."""
    import sherpa.run.executor as ex
    monkeypatch.setattr(ex, "make_pool", lambda *a, **k: pytest.fail("a pool was started"))
    batch = run(monkeypatch, tiny_genome, make_config(n_cells=2), tmp_path / "out", "-K", "-w", "1")
    (sim,) = sim_dirs(batch)
    assert len(glob.glob(join(sim, "records", "trajectories", "*.npz"))) == 2


def test_records_do_not_depend_on_the_number_of_workers(monkeypatch, tiny_genome, make_config,
                                                         tmp_path):
    """A cell's seed depends on (seed_zero, uid, cell) only: one worker or three, cells taken
    in any order, every record is the same."""
    config = make_config(k_on=[0.6, 1.2], n_cells=5)
    one = run(monkeypatch, tiny_genome, config, tmp_path / "one", "grid",
              "-K", "-A", "-w", "1")
    three = run(monkeypatch, tiny_genome, config, tmp_path / "three", "grid",
                "-K", "-A", "-w", "3")
    assert [basename(d) for d in sim_dirs(one)] == [basename(d) for d in sim_dirs(three)]
    for a, b in zip(sim_dirs(one), sim_dirs(three)):
        assert fingerprint(a) == fingerprint(b)
    assert sorted(completed_uids(one)) == sorted(completed_uids(three)) == \
        [basename(d) for d in sim_dirs(one)]


@pytest.mark.parametrize("key", ["k_off2", "l_ref", "s_mm"])
def test_a_yaml_without_a_parameter_is_refused(monkeypatch, tiny_genome, make_config, tmp_path, key):
    import yaml
    config = make_config()
    with open(config) as fh:
        conf = yaml.safe_load(fh)
    del conf["parameters"][key]
    with open(config, "w") as fh:
        yaml.safe_dump(conf, fh)
    with pytest.raises(ValueError, match=f"missing: {key}"):
        run(monkeypatch, tiny_genome, config, tmp_path / "out")


def test_run_is_reproducible(monkeypatch, tiny_genome, make_config, tmp_path):
    config = make_config()
    a = run(monkeypatch, tiny_genome, config, tmp_path / "a", "--keep-traj", "-A")
    b = run(monkeypatch, tiny_genome, config, tmp_path / "b", "--keep-traj", "-A")
    (sim_a,), (sim_b,) = sim_dirs(a), sim_dirs(b)
    assert basename(sim_a) == basename(sim_b)
    assert fingerprint(sim_a) == fingerprint(sim_b)


def test_another_seed_gives_another_run(monkeypatch, tiny_genome, make_config, tmp_path):
    a = run(monkeypatch, tiny_genome, make_config("a.yaml"), tmp_path / "a", "--keep-traj")
    b = run(monkeypatch, tiny_genome, make_config("b.yaml", seed_zero=2000), tmp_path / "b",
            "--keep-traj")
    assert fingerprint(sim_dirs(a)[0]) != fingerprint(sim_dirs(b)[0])


def test_run_matches_golden(monkeypatch, tiny_genome, make_config, tmp_path):
    batch = run(monkeypatch, tiny_genome, make_config(), tmp_path / "out", "--keep-traj", "-A")
    (sim,) = sim_dirs(batch)
    got = {"uid": basename(sim), "records": fingerprint(sim)}

    if os.environ.get("SHERPA_UPDATE_GOLDEN"):
        os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
        with open(GOLDEN, "w", encoding="utf-8") as fh:
            json.dump(got, fh, indent=2, sort_keys=True)
            fh.write("\n")
        pytest.skip(f"golden rewritten: {GOLDEN}")

    with open(GOLDEN, encoding="utf-8") as fh:
        expected = json.load(fh)
    assert got["uid"] == expected["uid"], "the UID of the reference run moved"
    changed = sorted(k for k in expected["records"] | got["records"]
                     if expected["records"].get(k) != got["records"].get(k))
    assert not changed, f"records differ from the golden run: {changed}"


def summaries(batch) -> pd.DataFrame:
    """One row per cell: its counts and times, and its curves at half and at the end of the run."""
    rows = []
    for path in glob.glob(join(batch, "*", "records", "statistics", "*_stats_cell_*.json")):
        with open(path, encoding="utf-8") as fh:
            row = json.load(fh)["summary"]
        traj = path.replace("statistics", "trajectories").replace("_stats_", "_track_traj_")
        with np.load(traj.replace(".json", ".npz")) as z:
            for curve in ("n_fragments", "n_bp_total", "n_bp_ontarget", "DONOR_DLC"):
                n = len(z[curve])
                row |= {f"{curve} half": z[curve][n // 2], f"{curve} end": z[curve][-1]}
        rows.append(row)
    # "" and inf: the event never happened, count it as later than any other (2 h is 7,200 s)
    cells = pd.DataFrame(rows).drop(columns="donor_1st_dext").replace({"": 2e4, np.inf: 2e4})
    return cells.astype(float)


@pytest.mark.parametrize("on_move", ["drop anchor", "keep keep", "drop drop"])
def test_averages_match_the_python_engine(monkeypatch, tiny_genome, make_config, tmp_path, on_move):
    """The law of the model, whatever the order of the random draws. AVERAGES holds those of the
    Python engine, the one of sherpa 1 (docs/development.md). The seeds are fixed, so this test
    always gives the same answer."""
    update = bool(os.environ.get("SHERPA_UPDATE_AVERAGES"))
    n_ref, n_cells = 4000, 1000
    frags, dloops = on_move.split()
    config = make_config(n_cells=n_ref if update else n_cells, frags_on_move=frags, dloops_on_move=dloops)
    cells = summaries(run(monkeypatch, tiny_genome, config, tmp_path / "out", "-K", "-w", "4"))
    got = {name: [x.mean(), x.var()] for name, x in cells.items()}
    with open(AVERAGES, encoding="utf-8") as fh:
        reference = json.load(fh)
    if update:
        reference[on_move] = got
        with open(AVERAGES, "w", encoding="utf-8") as fh:
            json.dump(reference, fh, indent=1, sort_keys=True)
            fh.write("\n")
        pytest.skip(f"averages rewritten: {AVERAGES}")

    assert got.keys() == reference[on_move].keys()
    z = {}
    for name, (mean, var) in got.items():
        ref_mean, ref_var = reference[on_move][name]
        error = np.sqrt(var / n_cells + ref_var / n_ref)
        z[name] = abs(mean - ref_mean) / error if mean != ref_mean else 0.0
    assert len(z) > 25                       # it did compare something
    assert max(z.values()) < 4, sorted(z.items(), key=lambda kv: -kv[1])[:5]


def test_factorial_sweep_runs_every_point(monkeypatch, tiny_genome, make_config, tmp_path):
    config = make_config(k_on=[0.6, 1.2], n_cells=2)
    batch = run(monkeypatch, tiny_genome, config, tmp_path / "out", "grid")
    space = pd.read_csv(join(batch, "parameters_space.tsv"), sep="\t", dtype={"uid": str})
    assert sorted(space["k_on"]) == [0.6, 1.2]
    assert sorted(basename(d) for d in sim_dirs(batch)) == sorted(space["uid"])


def test_scan_jobs_read_consecutive_sobol_blocks(monkeypatch, tiny_genome, make_config, tmp_path):
    """A study of 8 points (`scan:` in the yaml) in two jobs, each in its folder: blocks [0, 4)
    and [4, 8), no parameter set in common, and sobol_design.json names the next block."""
    fine = [round(0.5 + i / 100, 2) for i in range(100)]      # fine grid: no collision
    config = make_config(k_on=fine, k_dloop=fine, n_cells=1)
    with open(config, "a", encoding="utf-8") as fh:
        fh.write("\nscan:\n  points: 8\n  block: 0\n")
    uids, cursors = [], []
    for k in (1, 2):
        batch = run(monkeypatch, tiny_genome, config, tmp_path, "scan", "--job", f"{k}/2")
        job = join(batch, f"job_{k}")
        uids.append(set(pd.read_csv(join(job, "parameters_space.tsv"), sep="\t",
                                    dtype={"uid": str})["uid"]))
        with open(join(job, "sobol_design.json")) as fh:
            meta = json.load(fh)
        cursors.append((meta["cursor_start"], meta["cursor_end"], meta["points"], meta["next_block"]))
    assert len(uids[0]) == len(uids[1]) == 4 and not uids[0] & uids[1]
    assert cursors == [(0, 4, 8, 1), (4, 8, 8, 1)]

    sherpa(monkeypatch, "merge", "-o", tmp_path / "merged", "-b", batch)
    manifest = pd.read_csv(tmp_path / "merged" / "manifest.tsv", sep="\t", dtype={"uid": str})
    assert set(manifest["uid"]) == uids[0] | uids[1] and set(manifest["job"]) == {"job_1", "job_2"}


def test_a_job_needs_the_name_of_its_study(monkeypatch, tiny_genome, make_config, tmp_path):
    with pytest.raises(ValueError, match="needs -N"):
        sherpa(monkeypatch, "grid", "-f", tiny_genome["fasta"], "-k", tiny_genome["kmerus"],
               "-o", tmp_path / "out", "-y", make_config(k_on=[0.6, 1.2]), "--job", "1/2")
    assert not exists(tmp_path / "out")


def test_the_same_command_resumes_its_batch(monkeypatch, tiny_genome, make_config, tmp_path,
                                            capsys):
    """Run again on the same batch: the completed sets are skipped; a set missing from
    completed_datasets.tsv (a killed job) runs again, the others are kept."""
    config = make_config(k_on=[0.6, 1.2], k_dloop=[0.2, 0.2], n_cells=1)
    batch = run(monkeypatch, tiny_genome, config, tmp_path)
    done = join(batch, "completed_datasets.tsv")
    first = pd.read_csv(done, sep="\t", dtype={"uid": str})
    assert len(first) == 2

    run(monkeypatch, tiny_genome, config, tmp_path)
    assert "nothing left to run" in capsys.readouterr().out

    first.head(1).to_csv(done, sep="\t", index=False)          # one set lost
    run(monkeypatch, tiny_genome, config, tmp_path)
    assert "1 parameter sets already completed, 1 to run" in capsys.readouterr().out
    again = pd.read_csv(done, sep="\t", dtype={"uid": str})
    assert sorted(again["uid"]) == sorted(first["uid"])


def test_a_merged_batch_moves_with_its_jobs(monkeypatch, tiny_genome, make_config, tmp_path):
    """manifest.tsv is relative: the study can be moved, and a missing simulation is an error."""
    here, there = tmp_path / "here", tmp_path / "there"
    batch = run(monkeypatch, tiny_genome, make_config(k_on=[0.6, 1.2], n_cells=2), here, "grid", "-A")
    sherpa(monkeypatch, "merge", "-o", here / "merged", "-b", batch)
    os.rename(here, there)
    sherpa(monkeypatch, "importance", "-b", there / "merged", "-w", "1")
    assert exists(there / "merged" / "importance" / "importance_table.tsv")

    shutil.rmtree(sim_dirs(there / os.path.relpath(batch, here))[0])
    with pytest.raises(FileNotFoundError, match="1 of the 2 simulations"):
        sherpa(monkeypatch, "importance", "-b", there / "merged", "-w", "1")


def test_importance_on_a_batch_too_small_to_rank(monkeypatch, tiny_genome, make_config, tmp_path):
    """Two simulations, far below the forest's minimum: importance ends without error, writes
    the table header, draws nothing."""
    config = make_config(k_on=[0.6, 1.2], n_cells=2)
    batch = run(monkeypatch, tiny_genome, config, tmp_path / "out", "grid", "-A")
    ana = tmp_path / "ana"
    sherpa(monkeypatch, "importance", "-b", batch, "-o", ana, "-w", "1")
    table = ana / "importance" / "importance_table.tsv"
    assert pd.read_csv(table, sep="\t").empty
    assert list(pd.read_csv(table, sep="\t").columns)[:2] == ["target", "param"]
    assert not glob.glob(str(ana / "importance" / "*.pdf"))
    sherpa(monkeypatch, "importance", "-b", batch, "-o", ana, "-w", "1")   # cached table, figures only


def test_aggregate_draws_figures(monkeypatch, tiny_genome, make_config, tmp_path):
    import yaml
    config = make_config()
    with open(config) as fh:
        conf = yaml.safe_load(fh)
    conf["plots"]["aggr"]["list"] = AGGR_PLOTS
    with open(config, "w") as fh:
        yaml.safe_dump(conf, fh)

    batch = run(monkeypatch, tiny_genome, config, tmp_path / "out", "--keep-traj")
    (sim,) = sim_dirs(batch)
    sherpa(monkeypatch, "aggregate", "-s", sim, "--format", "png", "-k", tiny_genome["kmerus"])
    assert glob.glob(join(sim, "plots", "**", "*.png"), recursive=True)


def test_figures_drawn_together_are_the_same(monkeypatch, tiny_genome, make_config, tmp_path):
    """A `run` draws its figures on every core; -w 1 draws them one after the other."""
    import yaml
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")           # the date matplotlib writes in a PDF
    config = make_config()
    with open(config) as fh:
        conf = yaml.safe_load(fh)
    conf["plots"]["format"], conf["plots"]["aggr"]["list"] = "pdf", AGGR_PLOTS
    with open(config, "w") as fh:
        yaml.safe_dump(conf, fh)
    drawn = []
    for workers in ("1", "3"):
        (sim,) = sim_dirs(run(monkeypatch, tiny_genome, config, tmp_path / workers, "-A", "-w", workers))
        paths = glob.glob(join(sim, "plots", "*.pdf"))
        drawn.append({basename(path): open(path, "rb").read() for path in paths})
    assert len(drawn[0]) > 10
    assert drawn[0] == drawn[1]


def test_an_error_in_a_figure_is_not_lost():
    from sherpa.plots.parallel import Figures

    def plot(fail):
        if fail:
            raise ValueError("test figure")
    for n_workers in (1, 2):
        figures = Figures()
        for fail in (False, True, False):
            figures.add(plot, fail=fail)
        with pytest.raises(ValueError, match="test figure"):
            figures.draw(n_workers)


TESTS = os.path.dirname(__file__)


def completed_uids(batch):
    return pd.read_csv(join(batch, "completed_datasets.tsv"), sep="\t", dtype={"uid": str})["uid"].tolist()


def crash(monkeypatch, when, how="raise"):
    """Make the cells for which when(cell_id, parameters) holds fail: raise a KeyError (an
    error of the cell), or kill their worker process (as the kernel does out of memory). The
    pool forks after this, so its workers inherit it."""
    import signal

    import sherpa.model.simulation as sm
    import sherpa.run.executor as ex
    init = sm.CellSimulation.__init__

    def crashing_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if when(self.cell_id, self.params):
            if how == "kill":
                assert ex.worker_id() > 0, "would kill the test process"
                os.kill(os.getpid(), signal.SIGKILL)
            raise KeyError(f"test crash on cell {self.cell_id}")

    monkeypatch.setattr(sm.CellSimulation, "__init__", crashing_init)


def test_compress_extract_merge_from_the_command_line(monkeypatch, tiny_genome, make_config,
                                                      tmp_path):
    """The cluster chain, through `python -m sherpa` as the bash/ scripts call it: run -w 2 -C
    prunes the records and leaves <uid>.tar, extract restores <uid>/, merge writes the
    manifest the analyses read."""
    out = tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [join(os.path.dirname(TESTS), "src"), os.environ.get("PYTHONPATH", "")])}
    argv = ["run", "-f", tiny_genome["fasta"], "-k", tiny_genome["kmerus"], "-o", str(out),
            "-y", make_config(n_cells=3), "-N", "batch", "-w", "2", "-C", "-A"]
    proc = subprocess.run([sys.executable, "-W", "error::DeprecationWarning", "-m", "sherpa",
                           *map(str, argv)], env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    batch = join(out, "batch")
    archives = glob.glob(join(batch, "*.tar*"))
    assert len(archives) == 1 and not sim_dirs(batch)
    uid = basename(archives[0]).split(".")[0]

    sherpa(monkeypatch, "extract", "-b", batch, "--workers", "1")
    assert [basename(d) for d in sim_dirs(batch)] == [uid]
    assert not glob.glob(join(batch, "*.tar*"))
    sim = join(batch, uid)
    assert not exists(join(sim, "records", "trajectories"))          # pruned, no --keep-traj
    assert glob.glob(join(sim, "records", "aggregated", "*_summary_stats.tsv.gz"))

    merged = tmp_path / "merged"
    sherpa(monkeypatch, "merge", "-o", merged, "-b", batch)
    manifest = pd.read_csv(join(merged, "manifest.tsv"), sep="\t", dtype={"uid": str})
    assert manifest["uid"].tolist() == [uid]
    assert os.path.samefile(join(merged, manifest["sim_path"].iloc[0]), join(batch, uid))


@pytest.mark.parametrize("workers", ["1", "3"])
def test_a_crashed_cell_fails_its_simulation_only(monkeypatch, capsys, tiny_genome, make_config,
                                                  tmp_path, workers):
    """One cell raises: the job ends (no hang) with status 1. Its simulation, short of a cell,
    is neither aggregated nor marked completed, its other records are kept; the other
    simulation is run, aggregated and marked completed."""
    crash(monkeypatch, lambda cell, p: cell == 1 and float(p["k_on"]) == 0.6)
    config = make_config(k_on=[0.6, 1.2], n_cells=4)
    with pytest.raises(SystemExit) as exit_:
        run(monkeypatch, tiny_genome, config, tmp_path / "out", "grid",
            "-A", "-w", workers)
    assert exit_.value.code == 1
    batch = join(tmp_path / "out", "batch")
    space = pd.read_csv(join(batch, "parameters_space.tsv"), sep="\t", dtype={"uid": str})
    ok_uid, = space.loc[space["k_on"] == 1.2, "uid"]
    bad_uid, = space.loc[space["k_on"] == 0.6, "uid"]
    assert completed_uids(batch) == [ok_uid]
    assert glob.glob(join(batch, ok_uid, "records", "aggregated", "*_summary_stats.tsv.gz"))
    assert not exists(join(batch, bad_uid, "records", "aggregated"))
    assert len(glob.glob(join(batch, bad_uid, "records", "trajectories", "*.npz"))) == 3
    out = capsys.readouterr().out
    assert "KeyError: 'test crash on cell 1'" in out and "failed" in out and bad_uid in out


def test_the_same_command_redoes_only_the_failed(monkeypatch, tiny_genome, make_config, tmp_path):
    """The recovery the failure message advises."""
    config = make_config(k_on=[0.6, 1.2], n_cells=2)
    argv = (tiny_genome, config, tmp_path, "grid", "-A", "-w", "2")
    with monkeypatch.context() as m:
        crash(m, lambda cell, p: float(p["k_on"]) == 0.6)
        with pytest.raises(SystemExit):
            run(m, *argv)
    assert len(completed_uids(tmp_path / "batch")) == 1
    crash(monkeypatch, lambda cell, p: float(p["k_on"]) == 1.2)     # done: must not run again
    run(monkeypatch, *argv)
    assert len(completed_uids(tmp_path / "batch")) == 2


def test_a_killed_worker_fails_its_simulations_and_the_run_goes_on(monkeypatch, capsys,
                                                                   tiny_genome, make_config,
                                                                   tmp_path):
    """A worker killed (out of memory): the pool is restarted, the simulations it held fail,
    the job ends with status 1 instead of hanging, and what was not running is still run."""
    crash(monkeypatch, lambda cell, p: cell == 0 and float(p["k_on"]) == 0.6, how="kill")
    # far more cells than the queue holds ahead (8): some must still wait when the death is seen
    config = make_config(k_on=[round(0.6 + 0.1 * i, 1) for i in range(16)], n_cells=2)
    with pytest.raises(SystemExit) as exit_:
        run(monkeypatch, tiny_genome, config, tmp_path / "out", "grid",
            "-A", "-w", "2")
    assert exit_.value.code == 1
    batch = join(tmp_path / "out", "batch")
    space = pd.read_csv(join(batch, "parameters_space.tsv"), sep="\t", dtype={"uid": str})
    bad_uid, = space.loc[space["k_on"] == 0.6, "uid"]
    done = completed_uids(batch)
    assert bad_uid not in done
    assert done, "the simulations queued after the break were not run"
    for uid in done:
        assert glob.glob(join(batch, uid, "records", "aggregated", "*_summary_stats.tsv.gz"))
    assert "the worker pool broke (1/3)" in capsys.readouterr().out


def test_a_pool_that_keeps_dying_stops_the_run(monkeypatch, capsys, tiny_genome, make_config,
                                               tmp_path):
    """Every cell kills its worker: after three broken pools the run stops, every simulation
    failed, status 1."""
    crash(monkeypatch, lambda cell, p: True, how="kill")
    # far more tasks than the queue holds ahead (8): some are left after each broken pool
    config = make_config(k_on=[round(0.6 + 0.1 * i, 1) for i in range(20)], n_cells=2)
    with pytest.raises(SystemExit) as exit_:
        run(monkeypatch, tiny_genome, config, tmp_path / "out", "grid", "-A", "-w", "2")
    assert exit_.value.code == 1
    assert completed_uids(join(tmp_path / "out", "batch")) == []
    assert "the worker pool broke 3 times: stopping" in capsys.readouterr().out


def test_a_broken_archive_is_kept(monkeypatch, tiny_genome, make_config, tmp_path):
    """extract unpacks the others, leaves nothing half unpacked, and ends with an error."""
    batch = run(monkeypatch, tiny_genome, make_config(k_on=[0.6, 1.2], n_cells=1), tmp_path,
                "grid", "-C")
    broken, good = sorted(glob.glob(join(batch, "*.tar")))
    with open(broken, "r+b") as fh:
        fh.truncate(os.path.getsize(broken) // 2)
    with pytest.raises(SystemExit):
        sherpa(monkeypatch, "extract", "-b", batch, "-w", "1")
    assert exists(broken) and not exists(good)
    assert [d + ".tar" for d in sim_dirs(batch)] == [good]
