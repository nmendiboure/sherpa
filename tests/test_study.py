"""A study on the cluster: jobs, archives, merge, then the analyses."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from helpers import (
    cell_files,
    completed,
    is_aggregated,
    read_table,
    sherpa,
    simulations,
)

SRC = Path(__file__).parents[1] / "src"


def test_the_jobs_of_a_scan(run, make_config, tmp_path):
    """8 points in two jobs, each in its folder: the points 0 to 3 and 4 to 7, no parameter set in
    common. sobol_design.json gives the next block, merge joins the jobs."""
    config = make_config(k_on=[0.5, 2, "log"], k_dloop=[0.5, 2, "log"], n_cells=1,
                         scan={"points": 8, "block": 0, "values": 100})
    for job in ("1/2", "2/2"):
        batch = run(config, "--job", job, command="scan")
    designs = [json.loads((batch / job / "sobol_design.json").read_text()) for job in ("job_1", "job_2")]
    assert [(d["cursor_start"], d["cursor_end"], d["points"], d["next_block"]) for d in designs] == [
        (0, 4, 8, 1), (4, 8, 8, 1)]
    first, second = (set(completed(batch / job)) for job in ("job_1", "job_2"))
    assert len(first) == len(second) == 4 and not first & second

    sherpa("merge", "-o", tmp_path / "merged", "-b", batch)
    manifest = read_table(tmp_path / "merged" / "manifest.tsv")
    assert set(manifest["uid"]) == first | second and set(manifest["job"]) == {"job_1", "job_2"}


def test_from_the_run_to_the_merge(make_config, tiny_genome, tmp_path):
    """The chain of the bash scripts: run -C leaves <uid>.tar, extract gives back <uid>/, merge
    writes the manifest that the analyses read."""
    argv = ["run", "-f", tiny_genome["fasta"], "-k", tiny_genome["kmerus"], "-o", tmp_path,
            "-y", make_config(), "-N", "batch", "-w", "2", "-C", "-A"]
    python = [sys.executable, "-W", "error::DeprecationWarning", "-m", "sherpa"]
    done = subprocess.run([*python, *map(str, argv)], env={**os.environ, "PYTHONPATH": str(SRC)},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    batch = tmp_path / "batch"
    archive, = batch.glob("*.tar")
    assert not simulations(batch)
    with pytest.raises(FileNotFoundError, match="sherpa extract"):
        sherpa("importance", "-b", batch, "-w", 1)

    sherpa("extract", "-b", batch, "-w", 1)
    sim, = simulations(batch)
    assert sim.name == archive.stem and not archive.exists()
    assert is_aggregated(sim) and not cell_files(sim)

    sherpa("merge", "-o", tmp_path / "merged", "-b", batch)
    manifest = read_table(tmp_path / "merged" / "manifest.tsv")
    assert manifest["uid"].tolist() == [sim.name]
    assert (tmp_path / "merged" / manifest["sim_path"].item()).samefile(sim)
    with pytest.raises(ValueError, match="already a merge"):
        sherpa("merge", "-o", tmp_path / "again", "-b", tmp_path / "merged")


def test_a_broken_archive_is_kept(run, make_config):
    """extract unpacks the others, leaves nothing half unpacked, and ends with an error."""
    batch = run(make_config(k_on=[0.6, 1.2], n_cells=1), "-C", command="grid")
    broken, good = sorted(batch.glob("*.tar"))
    with open(broken, "r+b") as fh:
        fh.truncate(broken.stat().st_size // 2)
    with pytest.raises(SystemExit):
        sherpa("extract", "-b", batch, "-w", 1)
    assert broken.exists() and not good.exists()
    assert [sim.name for sim in simulations(batch)] == [good.stem]


def test_a_merged_study_can_be_moved(run, make_config, tmp_path):
    """The paths of manifest.tsv are relative. A simulation that is missing is an error."""
    batch = run(make_config(k_on=[0.6, 1.2], n_cells=2), "-A", command="grid", out="here")
    sherpa("merge", "-o", tmp_path / "here" / "merged", "-b", batch)
    (tmp_path / "here").rename(tmp_path / "there")
    merged = tmp_path / "there" / "merged"
    sherpa("importance", "-b", merged, "-w", 1)
    assert (merged / "importance" / "importance_table.tsv").exists()

    shutil.rmtree(simulations(tmp_path / "there" / "batch")[0])
    with pytest.raises(FileNotFoundError, match="1 of the 2 simulations"):
        sherpa("importance", "-b", merged, "-w", 1)


def test_importance_on_a_study_too_small_to_rank(run, make_config, tmp_path):
    """Two simulations: an empty table, no figure, no error. The second time reads the table."""
    batch = run(make_config(k_on=[0.6, 1.2], n_cells=2), "-A", command="grid")
    for _ in range(2):
        sherpa("importance", "-b", batch, "-o", tmp_path, "-w", 1, "--explain")
        table = read_table(tmp_path / "importance" / "importance_table.tsv")
        assert table.empty and list(table.columns)[:2] == ["metric", "param"]
        assert not list((tmp_path / "importance").glob("*.pdf"))
