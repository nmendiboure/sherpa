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

import sherpa.main as main

GOLDEN = join(os.path.dirname(__file__), "golden", "tiny_run.json")

AGGR_PLOTS = {
    "crosslinkers": [250, 500, 1000, 2000],
    "dlc_smoothing": 1,
    "step_4c_hour": [1, 2],
    "step_4c_smoothing": 4,
    "convolution_4c": 4,
    "bin_size_4c": 1_000,
    "list": ["dlc_aggregated", "dloops_sizes_hist", "dloops_period_hist", "ecdf",
             "fraction_bp_total", "bins_contacts_aggregated"],
}


def sherpa(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["sherpa", *map(str, argv)])
    main.main()


def run(monkeypatch, tiny_genome, config, outdir, *extra):
    sherpa(monkeypatch, "run", "-f", tiny_genome["fasta"], "-k", tiny_genome["kmerus"],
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


def test_sequential_run_prunes_aggregated_records(monkeypatch, tiny_genome, make_config, tmp_path):
    batch = run(monkeypatch, tiny_genome, make_config(), tmp_path / "out", "-A")
    (sim,) = sim_dirs(batch)
    assert not exists(join(sim, "records", "trajectories"))
    assert glob.glob(join(sim, "records", "aggregated", "*_summary_stats.tsv.gz"))


def test_records_are_kept_when_not_aggregated(monkeypatch, tiny_genome, make_config, tmp_path):
    """Without -A nothing has pooled the cells yet: removing them would lose the run."""
    batch = run(monkeypatch, tiny_genome, make_config(n_cells=2), tmp_path / "out")
    (sim,) = sim_dirs(batch)
    assert len(glob.glob(join(sim, "records", "trajectories", "*.npz"))) == 2


def test_sequential_run_honours_compress(monkeypatch, tiny_genome, make_config, tmp_path):
    batch = run(monkeypatch, tiny_genome, make_config(n_cells=2), tmp_path / "out", "-C", "-A")
    assert len(glob.glob(join(batch, "*.tar"))) == 1 and not sim_dirs(batch)


def test_tmpdir_without_mpi(monkeypatch, tiny_genome, make_config, tmp_path):
    """-T writes in the scratch directory, then archives into the batch."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    batch = run(monkeypatch, tiny_genome, make_config(n_cells=2), tmp_path / "out",
                "-A", "-T", scratch)
    assert len(glob.glob(join(batch, "*.tar"))) == 1
    assert not os.listdir(scratch)


@pytest.mark.parametrize("on", ["cells", "datasets"])
def test_parallel_mode_on_one_rank_runs_the_cells(monkeypatch, tiny_genome, make_config, tmp_path, on):
    batch = run(monkeypatch, tiny_genome, make_config(n_cells=2), tmp_path / "out", "-K", "-P", on)
    (sim,) = sim_dirs(batch)
    assert len(glob.glob(join(sim, "records", "trajectories", "*.npz"))) == 2


def test_unknown_parallelize_on_is_refused(monkeypatch, tiny_genome, make_config, tmp_path):
    with pytest.raises(SystemExit) as exit_:
        run(monkeypatch, tiny_genome, make_config(), tmp_path / "out", "-P", "cell")
    assert exit_.value.code == 2
    assert not os.path.exists(tmp_path / "out")      # refused before anything is written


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


def test_factorial_sweep_runs_every_point(monkeypatch, tiny_genome, make_config, tmp_path):
    config = make_config(k_on=[0.6, 1.2], n_cells=2)
    batch = run(monkeypatch, tiny_genome, config, tmp_path / "out", "-m", "factorial", "-B", "10")
    space = pd.read_csv(join(batch, "parameters_space.tsv"), sep="\t", dtype={"uid": str})
    assert sorted(space["k_on"]) == [0.6, 1.2]
    assert sorted(basename(d) for d in sim_dirs(batch)) == sorted(space["uid"])


def test_importance_on_a_batch_too_small_to_rank(monkeypatch, tiny_genome, make_config, tmp_path):
    """Two simulations, far below the forest's minimum: importance ends without error, writes
    the table header, draws nothing. A header-less table left by an older run is skipped too."""
    config = make_config(k_on=[0.6, 1.2], n_cells=2)
    batch = run(monkeypatch, tiny_genome, config, tmp_path / "out", "-m", "factorial", "-B", "10", "-A")
    ana = tmp_path / "ana"
    sherpa(monkeypatch, "importance", "-b", batch, "-o", ana, "-t", "1")
    table = ana / "importance" / "importance_table.tsv"
    assert pd.read_csv(table, sep="\t").empty
    assert list(pd.read_csv(table, sep="\t").columns)[:2] == ["target", "param"]
    assert not glob.glob(str(ana / "importance" / "*.pdf"))

    table.write_text("\n")                                 # what the old code wrote
    sherpa(monkeypatch, "importance", "-b", batch, "-o", ana, "-t", "1")   # cached table, figures only


def test_aggregate_draws_figures(monkeypatch, tiny_genome, make_config, tmp_path):
    import yaml
    config = make_config()
    with open(config) as fh:
        conf = yaml.safe_load(fh)
    conf["plots"]["aggr"] = AGGR_PLOTS
    with open(config, "w") as fh:
        yaml.safe_dump(conf, fh)

    batch = run(monkeypatch, tiny_genome, config, tmp_path / "out", "--keep-traj")
    (sim,) = sim_dirs(batch)
    sherpa(monkeypatch, "aggregate", "-s", sim, "-f", "png", "-k", tiny_genome["kmerus"])
    assert glob.glob(join(sim, "plots", "**", "*.png"), recursive=True)


MPIEXEC = shutil.which("mpiexec", path=os.path.dirname(sys.executable)) or shutil.which("mpiexec")
TESTS = os.path.dirname(__file__)
needs_mpi = pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not found")


def mpi_run(n_ranks, tiny_genome, config, outdir, *extra, crash=None):
    """`mpiexec -n n_ranks sherpa run ...` in a subprocess; crash='cell=1' or 'k_on=0.6' makes
    that simulation raise (tests/crashing_sherpa.py). Returns the CompletedProcess."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [join(os.path.dirname(TESTS), "src"), os.environ.get("PYTHONPATH", "")])}
    entry = ["-m", "sherpa.main"]
    if crash:
        env["SHERPA_TEST_CRASH"] = crash
        entry = [join(TESTS, "crashing_sherpa.py")]
    argv = ["run", "-f", tiny_genome["fasta"], "-k", tiny_genome["kmerus"], "-o", str(outdir),
            "-y", config, "-N", "batch", *map(str, extra)]
    return subprocess.run([MPIEXEC, "-n", str(n_ranks), sys.executable, *entry, *argv],
                          env=env, capture_output=True, text=True, timeout=300)


def completed_uids(batch):
    return pd.read_csv(join(batch, "completed_datasets.tsv"), sep="\t", dtype={"uid": str})["uid"].tolist()


@needs_mpi
def test_mpi_compress_extract_merge(monkeypatch, tiny_genome, make_config, tmp_path):
    """The cluster chain, under mpiexec -n 2: run -P cells -C prunes the records and leaves
    <uid>.tar, extract restores <uid>/, merge writes the manifest the analyses read."""
    out = tmp_path / "out"
    proc = mpi_run(2, tiny_genome, make_config(n_cells=3), out, "-P", "cells", "-C", "-A")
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
    assert os.path.samefile(manifest["sim_path"].iloc[0], join(batch, uid))


@needs_mpi
def test_mpi_cells_crash_fails_the_job(tiny_genome, make_config, tmp_path):
    """-P cells, one cell raises: the job ends (no hang) with status 1, and the simulation,
    short of a cell, is neither aggregated nor marked completed; its records are kept."""
    out = tmp_path / "out"
    proc = mpi_run(3, tiny_genome, make_config(n_cells=4), out, "-P", "cells", "-A",
                   crash="cell=1")
    assert proc.returncode == 1, proc.stdout[-2000:] + proc.stderr[-2000:]
    batch = join(out, "batch")
    (sim,) = sim_dirs(batch)
    assert "failed" in proc.stdout and basename(sim) in proc.stdout
    assert completed_uids(batch) == []
    assert not exists(join(sim, "records", "aggregated"))
    assert len(glob.glob(join(sim, "records", "trajectories", "*.npz"))) == 3


@needs_mpi
def test_mpi_datasets_crash_spares_the_other_sets(tiny_genome, make_config, tmp_path):
    """-P datasets, one parameter set raises: the other one is run, aggregated and marked
    completed; the job still ends with status 1 and names the failed uid."""
    out = tmp_path / "out"
    proc = mpi_run(3, tiny_genome, make_config(k_on=[0.6, 1.2], n_cells=2), out,
                   "-m", "factorial", "-B", "10", "-P", "datasets", "-A", crash="k_on=0.6")
    assert proc.returncode == 1, proc.stdout[-2000:] + proc.stderr[-2000:]
    batch = join(out, "batch")
    space = pd.read_csv(join(batch, "parameters_space.tsv"), sep="\t", dtype={"uid": str})
    ok_uid, = space.loc[space["k_on"] == 1.2, "uid"]
    bad_uid, = space.loc[space["k_on"] == 0.6, "uid"]
    assert completed_uids(batch) == [ok_uid]
    assert glob.glob(join(batch, ok_uid, "records", "aggregated", "*_summary_stats.tsv.gz"))
    assert not exists(join(batch, bad_uid, "records", "aggregated"))
    assert bad_uid in proc.stdout


@needs_mpi
def test_mpi_rerun_with_existing_redoes_only_the_failed(tiny_genome, make_config, tmp_path):
    """The recovery the failure message advises: -E completed_datasets.tsv skips what ended."""
    config = make_config(k_on=[0.6, 1.2], n_cells=2)
    first = mpi_run(3, tiny_genome, config, tmp_path / "a", "-m", "factorial", "-B", "10",
                    "-P", "datasets", "-A", crash="k_on=0.6")
    assert first.returncode == 1
    done = join(tmp_path / "a", "batch", "completed_datasets.tsv")
    again = mpi_run(3, tiny_genome, config, tmp_path / "b", "-m", "factorial", "-B", "10",
                    "-P", "datasets", "-A", "-E", done)
    assert again.returncode == 0, again.stdout[-2000:] + again.stderr[-2000:]
    space = pd.read_csv(join(tmp_path / "b", "batch", "parameters_space.tsv"), sep="\t")
    assert space["k_on"].tolist() == [0.6]
