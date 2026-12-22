"""What makes two simulations the same, and what sherpa refuses to put together."""

import shutil

import pytest
import yaml
from conftest import DONOR, PARAMETERS
from helpers import completed, fingerprint, read_table, sherpa, simulations

import sherpa.design as design
import sherpa.parameters as prm
from sherpa.records.config import check_combinable, differences, read_config

# Another valid value for every parameter
OTHER = {k: 2 * v for k, v in PARAMETERS.items() if not isinstance(v, (bool, str))} | {
    "dt": 1, "kmer_spacing": 2, "koff1_adj": 0.5, "rdh54_blocks_elongation": False, "frags_on_move": "keep",
    "dloops_on_move": "keep"}


def changed(config, section, **values):
    return {**config, section: {**config[section], **values}}


# --- The uid -----------------------------------------------------------------------------------

def test_the_uid_holds_every_parameter_but_three():
    assert OTHER.keys() == PARAMETERS.keys() == prm.PARAMETERS.keys()
    uid = design.parameters_uid(PARAMETERS)
    ignored = {k for k, v in OTHER.items() if design.parameters_uid({**PARAMETERS, k: v}) == uid}
    assert ignored == {"n_cells", "seed_zero", "dump_every"} == set(prm.NOT_IN_UID)


# --- The same results --------------------------------------------------------------------------

def test_the_config_of_a_batch_gives_the_same_results(run, make_config):
    """config.yaml is the yaml, comments kept: it can be run again."""
    path = make_config()
    path.write_text("# my comment\n" + path.read_text())
    first = run(path, "-K", "-n", 2, out="first")
    again = run(first / "config.yaml", "-K", out="again")
    assert (first / "config.yaml").read_text() == (again / "config.yaml").read_text()
    assert (first / "config.yaml").read_text().startswith("# my comment")
    assert fingerprint(*simulations(first)) == fingerprint(*simulations(again))


def test_a_config_made_with_something_else_warns(capsys, run, make_config):
    first = run(make_config(), out="first") / "config.yaml"
    first.write_text(first.read_text().replace("bin_size: 5000", "bin_size: 1000"))
    run(first, out="again")
    assert "bin_size 1000, now 5000" in capsys.readouterr().out


def test_run_and_grid_give_the_same_simulation(run, make_config):
    alone, = simulations(run(make_config(k_on=2), "-K", out="run"))
    grid = run(make_config(k_on=[1, 2]), "-K", command="grid", out="grid")
    assert fingerprint(alone) == fingerprint(grid / alone.name)


def test_more_cells_begin_with_the_same_ones(run, make_config):
    few, many = (fingerprint(*simulations(run(make_config(n_cells=n), "-K", out=str(n))))
                 for n in (2, 5))
    few = {name: digest for name, digest in few.items() if "_cell_" in name}
    assert few and few.items() <= many.items()


# --- The same command again, on the same batch ------------------------------------------------------

@pytest.fixture
def batch(run, make_config):
    return run(make_config())


def test_no_parameter_can_change(batch, run, make_config):
    before = (batch / "config.yaml").read_text(), completed(batch)
    for key, value in OTHER.items():
        with pytest.raises(ValueError, match=f"parameters: {key}: .* -> "):
            run(make_config(**{key: value}))
    assert ((batch / "config.yaml").read_text(), completed(batch)) == before


@pytest.mark.parametrize("change, message", [
    ({"filament": {"name": "OTHER"}}, "filament: name: TINY -> OTHER"),
    ({"filament": {"sequence": "ACGT" * 75}}, "filament: sequence"),
    ({"filament": {"dsb_pos": "1:20000"}}, "filament: dsb_pos"),
    ({"donors": [DONOR | {"start": DONOR["start"] + 1}]}, "donors: DONOR: start: 10000 -> 10001"),
    ({"donors": [DONOR, DONOR | {"name": "SECOND"}]}, "donors: .*'SECOND'"),
    ({"plots": {"smoothing_4c": 240}}, "plots: aggr: smoothing_4c: 480 -> 240"),
])
def test_neither_can_the_rest_of_the_yaml(batch, run, make_config, change, message):
    with pytest.raises(ValueError, match=message):
        run(make_config(**change))


def test_nor_the_genome_and_the_number_of_cells(batch, tiny_genome, make_config, run, tmp_path):
    with pytest.raises(ValueError, match="n_cells: 4 -> 2"):
        run(make_config(), "-n", 2)
    genome = tmp_path / "other.fa"
    genome.write_text(open(tiny_genome["fasta"]).read().replace("A", "C", 1))
    with pytest.raises(ValueError, match="made_with: genome: tiny.fa -> other.fa"):
        sherpa("run", "-f", genome, "-k", tiny_genome["kmerus"], "-y", make_config(),
               "-o", batch.parent, "-N", batch.name)


@pytest.mark.parametrize("change", [
    {}, {"name": "renamed.yaml"}, {"dt": 2.0, "n_hours": 2.0}, {"plot_format": "pdf"},
    {"plots": {"list": ["ecdf"]}},
])
def test_what_makes_no_difference_resumes(batch, capsys, run, make_config, change):
    run(make_config(**change))
    assert "nothing left to run" in capsys.readouterr().out
    assert [path.name for path in batch.glob("*.yaml")] == ["config.yaml"]


def test_another_block_extends_a_scan(run, make_config):
    """The first one stays in the tables. Other values, or another range, are another scan."""
    def scan(high=2, **block):
        ranges = {"k_on": [0.5, high, "log"], "k_dloop": [0.5, 2, "linear"]}
        return run(make_config(scan={"points": 4, "values": 100, **block}, n_cells=1, **ranges),
                   command="scan")

    batch = scan(block=0)
    first = set(completed(batch))
    with pytest.raises(ValueError, match="scan: values: 100 -> 16"):
        scan(block=1, values=16)
    with pytest.raises(ValueError, match="parameters: k_on: .*2, 'log'.* -> .*3, 'log'"):
        scan(block=1, high=3)
    scan(block=1)
    assert first < set(completed(batch)) and len(completed(batch)) == 8
    assert sorted(read_table(batch / "parameters_space.tsv")["uid"]) == completed(batch)
    assert [sim.name for sim in simulations(batch)] == completed(batch)


# --- merge, combine ----------------------------------------------------------------------------------

def test_merge_takes_other_parameters_only(run, make_config, tmp_path):
    first = run(make_config(), "-A", out="first")

    def merge(**change):
        shutil.rmtree(tmp_path / "second", ignore_errors=True)
        second = run(make_config(**change), "-A", out="second")
        sherpa("merge", "-o", tmp_path / "merged", "-b", first, "-b", second)

    merge(k_on=2)
    assert len(completed(tmp_path / "merged")) == 2
    assert read_config(tmp_path / "merged")["made_with"] == read_config(first)["made_with"]
    for change, message in (({"n_cells": 2}, "n_cells: 4 -> 2"), ({"seed_zero": 1}, "seed_zero"),
                            ({"dump_every": 60}, "dump_every"), ({"dt": 1}, "dt: 2 -> 1"),
                            ({"filament": {"sequence": "ACGT" * 75}}, "filament: sequence"),
                            ({"plots": {"crosslinkers": [500]}}, "crosslinkers")):
        with pytest.raises(ValueError, match=message):
            merge(**change)


def test_merge_prefers_the_finished_copy(run, make_config, tmp_path):
    """The same simulation, cut short in the first batch and complete in the second."""
    cut_short, complete = (run(make_config(), "-A", out=out) for out in ("a", "b"))
    header = (cut_short / "completed_datasets.tsv").read_text().splitlines()[0]
    (cut_short / "completed_datasets.tsv").write_text(header + "\n")
    sherpa("merge", "-o", tmp_path / "merged", "-b", cut_short, "-b", complete)
    place, = read_table(tmp_path / "merged" / "manifest.tsv")["sim_path"]
    assert (tmp_path / "merged" / place).resolve().parent == complete


def test_combine_takes_other_constructs_only(batch):
    first = read_config(batch)
    other = changed(first, "filament", name="L", sequence="ACGT")
    other = changed(other, "made_with", genome="S288c-Can1.fa", genome_sha1="0")
    check_combinable(first, {**other, "donors": [DONOR | {"name": "CAN1"}]}, "LY and L")
    scans = [{**config, "scan": {"points": 8, "values": n}} for config, n in ((first, 16), (other, 18))]
    with pytest.raises(ValueError, match="scan: values: 16 -> 18"):
        check_combinable(*scans, "LY and L")
    for change in ({"bin_size": 1000}, {"hic_map": "other.mcool"}, {"balanced": True},
                   {"sherpa": "3.0.0"}):
        with pytest.raises(ValueError, match=f"LY and L .*(\n.*)*{next(iter(change))}"):
            check_combinable(first, changed(other, "made_with", **change), "LY and L")


def test_another_engine_only_warns(batch, capsys):
    first = read_config(batch)
    check_combinable(first, changed(first, "made_with", engine="other"), "LY and L")
    assert "the code of the engine changed" in capsys.readouterr().out


def test_two_configs_that_only_look_different():
    config = {"parameters": {"dt": 2}, "donors": [DONOR], "scan": {"points": 8}}
    assert not differences(config, yaml.safe_load(yaml.safe_dump(config)))
    assert not differences(config, {**config, "parameters": {"dt": 2.0}})
    assert differences(config, {**config, "scan": {"points": 16}}) == {"scan: points": "8 -> 16"}
