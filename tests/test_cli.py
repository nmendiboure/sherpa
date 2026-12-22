"""The command line, as the cluster scripts use it.

These tests pin what each command RECEIVES for a given command line, not how it is
parsed: `parse` hides the parser.
"""

import sys

import pytest

import sherpa.cli as main

COMMANDS = ["aggregate", "compress", "kmerize", "merge", "extract", "importance",
            "calibrate", "compare", "combine", "profile", "run", "scan", "grid"]


def parse(command: str, argv: list[str]) -> dict:
    """{option name: value} that `sherpa <command> <argv>` hands to its command, names
    without dashes (--keep-traj -> keep_traj)."""
    args = vars(main.build_parser().parse_args([command, *argv]))
    assert args.pop("command") == command
    assert args.pop("command_class") is main.COMMANDS[command]
    return args


def test_every_command_is_registered():
    assert sorted(main.COMMANDS) == sorted(COMMANDS)


RUN_REQUIRED = ["-f", "g.fa", "-k", "kmerus", "-o", "out", "-y", "conf.yaml"]


def test_run_defaults():
    a = parse("run", RUN_REQUIRED)
    assert (a["fasta"], a["kmerus"], a["output"], a["yaml"]) == ("g.fa", "kmerus", "out", "conf.yaml")
    assert a["cells"] is None
    assert a["name"] is None and a["tmpdir"] is None
    assert a["workers"] is None
    assert not a["aggregate"] and not a["compress"] and not a["keep_traj"]
    # the design options belong to `scan` and `grid`
    assert not {"points", "job"} & set(a)


@pytest.mark.parametrize("argv, key, value", [
    (["-n", "1"], "cells", 1),
    (["--cells", "50"], "cells", 50),
    (["-N", "X0100"], "name", "X0100"),
    (["-w", "4"], "workers", 4),
    (["--workers", "4"], "workers", 4),
    (["-T", "/scratch"], "tmpdir", "/scratch"),
    (["-A"], "aggregate", True),
    (["-C"], "compress", True),
    (["-K"], "keep_traj", True),
    (["--keep-traj"], "keep_traj", True),
])
def test_run_options(argv, key, value):
    assert parse("run", RUN_REQUIRED + argv)[key] == value


SCAN_REQUIRED = RUN_REQUIRED


def test_scan_defaults():
    """The points come from the yaml (`scan:`): the command line needs none."""
    a = parse("scan", SCAN_REQUIRED)
    assert a["points"] is None and a["job"] is None
    assert a["cells"] is None and a["workers"] is None


@pytest.mark.parametrize("argv, key, value", [
    (["--points", "1024"], "points", 1024),
    (["--job", "2/4"], "job", (2, 4)),
    (["-j", "4/4"], "job", (4, 4)),
    (["-n", "10"], "cells", 10),
    (["-w", "4"], "workers", 4),
    (["-A"], "aggregate", True),
])
def test_scan_options(argv, key, value):
    assert parse("scan", SCAN_REQUIRED + argv)[key] == value


def test_grid_defaults_and_jobs():
    a = parse("grid", RUN_REQUIRED)
    assert a["job"] is None and "points" not in a
    a = parse("grid", RUN_REQUIRED + ["--job", "1/3", "-n", "5"])
    assert (a["job"], a["cells"]) == ((1, 3), 5)


@pytest.mark.parametrize("command", ["run", "scan", "grid"])
def test_simulations_require_their_inputs(command):
    with pytest.raises(SystemExit):
        parse(command, ["-f", "g.fa", "-k", "kmerus", "-o", "out", "-p", "8"])


@pytest.mark.parametrize("command, argv", [
    ("run", ["--points", "8"]),
    ("run", ["-n", "ten"]), ("run", ["-w", "two"]),
    ("run", ["--no-such-option"]),
    ("scan", ["-p", "ten"]), ("grid", ["-p", "8"]),
])
def test_simulations_refuse_bad_values(command, argv, capsys):
    with pytest.raises(SystemExit) as exit_:
        parse(command, RUN_REQUIRED + argv)
    assert exit_.value.code == 2
    assert "error" in capsys.readouterr().err


@pytest.mark.parametrize("command, argv", [
    ("scan", ["--job", "0/8"]), ("scan", ["--job", "9/8"]), ("grid", ["--job", "3"]),
    ("grid", ["--job", "a/b"]), ("grid", ["--job", "1/0"]), ("run", ["--job", "1/2"]),
])
def test_job_is_k_of_n(command, argv, capsys):
    with pytest.raises(SystemExit):
        parse(command, RUN_REQUIRED + argv)
    assert "job" in capsys.readouterr().err


def test_options_are_not_abbreviated():
    """--poin, --work...: one name per option."""
    with pytest.raises(SystemExit):
        parse("scan", SCAN_REQUIRED + ["--poin", "8"])


def test_aggregate():
    a = parse("aggregate", ["-s", "sim"])
    assert (a["simu"], a["format"], a["kmerus"]) == ("sim", "pdf", None)
    assert parse("aggregate", ["-s", "sim", "--format", "png", "-k", "km"])["format"] == "png"


def test_compress():
    assert parse("compress", ["-s", "sim"])["remove"] is False
    assert parse("compress", ["-s", "sim", "-r"])["remove"] is True


def test_kmerize():
    a = parse("kmerize", ["--binning", "10kb", "-f", "g.fa", "--ksize", "8", "-m", "m.mcool", "-o", "out"])
    assert (a["binning"], a["fasta"], a["ksize"], a["mcool"], a["output"]) == \
        ("10kb", "g.fa", 8, "m.mcool", "out")
    assert not a["force"] and not a["plot_hic"] and not a["balanced"]
    a = parse("kmerize", ["-f", "g.fa", "-m", "m.mcool", "-o", "out"])
    assert (a["binning"], a["ksize"]) == ("5kb", 8)


def test_repeatable_options_take_one_or_several_values():
    one_by_one = parse("compare", ["-o", "out", "-c", "c1", "-c", "c2", "-c", "c3"])
    at_once = parse("compare", ["-o", "out", "-c", "c1", "c2", "c3"])
    assert one_by_one["calib"] == at_once["calib"] == ["c1", "c2", "c3"]


def test_merge_and_extract_take_several_batches():
    assert parse("merge", ["-o", "out", "-b", "b1", "-b", "b2"])["batch"] == ["b1", "b2"]
    a = parse("extract", ["-b", "b1", "-b", "b2", "--keep-tar", "-w", "4"])
    assert (a["batch"], a["keep_tar"], a["workers"]) == (["b1", "b2"], True, 4)
    assert parse("extract", ["-b", "b1"])["workers"] is None


def test_importance():
    a = parse("importance", ["-b", "batch"])
    assert (a["batch"], a["output"], a["workers"], a["explain"], a["recompute"]) == \
        ("batch", None, None, False, False)


def test_calibrate():
    a = parse("calibrate", ["-b", "batch", "-N", "DLC_JS", "--dlc", "dlc.tsv", "-w", "1"])
    assert (a["batch"], a["name"], a["dlc"], a["dle"], a["workers"]) == \
        ("batch", "DLC_JS", "dlc.tsv", None, 1)
    assert a["stages"] == "all" and a["dlc_smoothing_k"] is None and not a["sem"]
    assert parse("calibrate", ["-b", "b", "-N", "N", "--4c2h", "x.tsv"])["exp_4c_2h"] == "x.tsv"


def test_compare_and_combine():
    a = parse("compare", ["-o", "out", "-c", "c1", "-c", "c2"])
    assert (a["calib"], a["p_point"], a["set"], a["donor"]) == (["c1", "c2"], 5, "all", None)
    a = parse("combine", ["-o", "out", "-N", "L_LY", "-c", "c1", "-c", "c2"])
    assert (a["name"], a["min_common"], a["top"], a["same_y"]) == ("L_LY", 30, 10, False)


def test_an_option_means_the_same_in_every_command():
    """-w is the workers everywhere, -N the name...: one short option, one long name, and back."""
    parsers = main.build_parser()._subparsers._group_actions[0].choices
    shorts, longs = {}, {}
    for parser in parsers.values():
        for option in parser._actions:
            if len(option.option_strings) == 2:
                short, long = option.option_strings
                assert shorts.setdefault(short, long) == long
                assert longs.setdefault(long, short) == short


@pytest.mark.parametrize("command", COMMANDS)
def test_every_command_has_a_help(command, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["sherpa", command, "--help"])
    with pytest.raises(SystemExit) as exit_:
        main.main()
    assert exit_.value.code in (None, 0)
    assert "usage" in capsys.readouterr().out.lower()


def test_version(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["sherpa", "--version"])
    with pytest.raises(SystemExit) as exit_:
        main.main()
    assert exit_.value.code in (None, 0)
    assert capsys.readouterr().out.startswith("sherpa ")


def test_unknown_command_fails(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["sherpa", "frobnicate"])
    with pytest.raises(SystemExit) as exit_:
        main.main()
    assert exit_.value.code not in (None, 0)


# --- scan: points from the yaml, jobs, nodes --------------------------------------

def _scan_args(tmp_path, scan_block, argv=()):
    conf = tmp_path / "scan.yaml"
    conf.write_text(scan_block + "parameters: {k_on: [1, 2]}\n", encoding="utf-8")
    return main.build_parser().parse_args(["scan", *RUN_REQUIRED[:-1], str(conf), *argv])


@pytest.mark.parametrize("block, argv, expected", [
    ("scan: {points: 8192}\n", [], (8192, 0, 0)),
    ("scan: {points: 8192, block: 1}\n", [], (8192, 1, 8192)),
    ("scan: {points: 8192}\n", ["--job", "4/8"], (8192, 0, 3072)),
    ("scan: {points: 8192, block: 2}\n", ["-p", "16"], (16, 2, 32)),
])
def test_scan_reads_points_and_block_in_the_yaml(tmp_path, block, argv, expected):
    from sherpa.cli.simulate import _scan_block
    assert _scan_block(_scan_args(tmp_path, block, argv)) == expected


@pytest.mark.parametrize("block, argv, match", [
    ("", [], "no `scan: points:`"),
    ("scan: {points: 12000}\n", [], "8192 or 16384"),
    ("scan: {points: 8192}\n", ["--job", "1/6"], "4 or 8 jobs"),
])
def test_scan_stops_before_writing_anything(tmp_path, block, argv, match):
    from sherpa.cli.simulate import _scan_block
    with pytest.raises(ValueError, match=match):
        _scan_block(_scan_args(tmp_path, block, argv))


@pytest.mark.parametrize("nodes, command, n_jobs, match", [
    ("4", "run", 1, "--nodes=1"),
    ("4", "scan", 1, "one per node"),
    ("4", "grid", 8, "one per node"),
])
def test_several_nodes_need_one_job_per_node(monkeypatch, nodes, command, n_jobs, match):
    from sherpa.cli.simulate import _check_one_node
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", nodes)
    with pytest.raises(ValueError, match=match):
        _check_one_node(command, n_jobs)


def test_one_node_or_one_job_per_node_passes(monkeypatch):
    from sherpa.cli.simulate import _check_one_node
    monkeypatch.delenv("SLURM_JOB_NUM_NODES", raising=False)
    monkeypatch.delenv("SLURM_NNODES", raising=False)
    _check_one_node("run", 1)
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "4")
    _check_one_node("scan", 4)
