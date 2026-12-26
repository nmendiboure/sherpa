"""`sherpa run`: what it writes, its options, the yamls it refuses."""

import json

import numpy as np
import pytest
from helpers import (
    cell_files,
    cells_in_batches,
    completed,
    is_aggregated,
    read_table,
    sherpa,
    simulations,
)

# --- What it writes ----------------------------------------------------------------------------

def test_a_batch(run, make_config):
    batch = run(make_config(), "-K")
    sim, = simulations(batch)
    assert read_table(batch / "parameters_space.tsv")["uid"].tolist() == completed(batch) == [sim.name]
    assert len(cell_files(sim)) == 4

    summary = json.loads(next(sim.glob("records/statistics/*_stats_cell_0.json")).read_text())["summary"]
    assert summary["n_kon"] > 0 and summary["n_dloops"] > 0         # the cell did something
    with np.load(next(sim.glob("records/trajectories/*_cell_0.npz"))) as curves:
        contacts = curves["bins_contacts_nt"]                       # saved without their zeros
    assert (contacts > 0).all()
    assert round(contacts.sum() / 60, 3) == summary["nt_in_contact"]     # 60 dumps after 0


@pytest.mark.parametrize("options, batches, cells, aggregated", [
    ([], True, False, False),
    (["-K"], True, True, False),
    (["-A"], False, False, True),
    (["-A", "-K"], True, True, True),
])
def test_what_is_left(run, make_config, options, batches, cells, aggregated):
    """The batches until they are aggregated, the files of each cell with -K. `aggregate` then
    needs the batches only."""
    sim, = simulations(run(make_config(), *options))
    assert cells_in_batches(sim) == ([0, 1, 2, 3] if batches else [])
    assert len(cell_files(sim)) == (4 if cells else 0)
    assert is_aggregated(sim) == aggregated
    if batches:
        sherpa("aggregate", "-s", sim)
        assert is_aggregated(sim) and cells_in_batches(sim) == [0, 1, 2, 3]
    else:
        with pytest.raises(FileNotFoundError, match="run with -K"):
            sherpa("aggregate", "-s", sim)


# --- Its options -------------------------------------------------------------------------------

def test_cells_replaces_the_number_of_the_yaml(run, make_config):
    """-n 2 on a yaml of 4 cells: same uid, and the copy of the yaml says 2."""
    full = run(make_config(), "-K", out="full")
    short = run(make_config(), "-K", "-n", 2, out="short")
    sim, = simulations(short)
    assert sim.name == simulations(full)[0].name
    assert len(cell_files(sim)) == 2
    assert read_table(short / "parameters_space.tsv")["n_cells"].tolist() == [2]
    assert "n_cells: 2" in (short / "config.yaml").read_text()


@pytest.mark.parametrize("command, change, bar", [("run", {}, True), ("grid", {"k_on": [1, 2]}, False)])
def test_only_run_has_a_bar(run, make_config, monkeypatch, capsys, command, change, bar):
    monkeypatch.setattr("sherpa.run.orchestrator.in_terminal", lambda: True)
    run(make_config(**change), "-w", 2, command=command)
    out, err = capsys.readouterr()
    assert ("4/4 cells" in err) == bar and ("[PROG ]" in out) != bar


def test_tmpdir_works_elsewhere_and_brings_back_an_archive(run, make_config, tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    batch = run(make_config(), "-A", "-T", scratch)
    assert len(list(batch.glob("*.tar"))) == 1 and not simulations(batch)
    assert not list(scratch.iterdir())


def test_a_job_needs_the_name_of_its_study(make_config, tiny_genome, tmp_path):
    with pytest.raises(ValueError, match="needs -N"):
        sherpa("grid", "-f", tiny_genome["fasta"], "-k", tiny_genome["kmerus"],
               "-o", tmp_path / "out", "-y", make_config(k_on=[0.6, 1.2]), "--shard", "1/2")
    assert not (tmp_path / "out").exists()


# --- The yamls it refuses, before the first cell -------------------------------------------------

@pytest.mark.parametrize("change, message", [
    ({"without": "k_off2"}, "missing: k_off2"),
    ({"k_onn": 1.0}, "unknown: k_onn"),
    ({"seed_zero": [1, 2]}, "seed_zero: one value"),
    ({"kmer_spacing": [0, 1]}, "kmer_spacing: one value"),
    ({"k_on": [1, 2, "log"]}, "k_on: .* is for `sherpa scan`"),
    ({"scan": {"points": 8, "values": 16}}, "is the yaml of a scan"),
    ({"frags_on_move": "Keep"}, "frags_on_move must be"),
    ({"k_on": [0.5, -1]}, "k_on must be >= 0"),
    ({"l_commit": 7}, "l_commit must be >= 8, the k-mers"),
    ({"dump_every": 45}, "dump_every .* not a multiple"),
    ({"n_hours": 1.99}, "n_hours .* not a multiple"),
    ({"plots": {"dlc_smoothing": 1}}, "unknown: dlc_smoothing"),
    ({"plots": {"smoothing_4c": 100}}, "smoothing_4c .* not a multiple"),
    ({"plots": {"hours_4c": [1, 3]}}, "hours_4c"),
])
def test_a_wrong_yaml_is_refused(run, make_config, tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        run(make_config(**change))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("command, change, message", [
    ("run", {"k_on": [1, 2], "k_off1": [1, 2, 3]}, "the same length"),
    ("grid", {"k_on": [1, 2, 1.0]}, "k_on: 1.0 is several times"),
    ("scan", {"frags_on_move": ["drop", "drop"], "scan": {"points": 2, "values": 16}}, "drop is several"),
])
def test_wrong_lists_write_nothing_either(run, make_config, tmp_path, command, change, message):
    with pytest.raises(ValueError, match=message):
        run(make_config(**change), command=command)
    assert not (tmp_path / "out").exists()
