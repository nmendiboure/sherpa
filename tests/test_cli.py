"""The command line: what each command receives for a given line, as the cluster scripts write it."""

import pytest

import sherpa.cli as cli
from sherpa.cli.simulate import Scan, _check_one_node

INPUTS = "-f g.fa -k kmerus -y conf.yaml -o out"


@pytest.mark.parametrize("line, received", [
    ("kmerize -f g.fa -m m.mcool -o out",
     dict(fasta="g.fa", mcool="m.mcool", output="out", binning="5kb", ksize=8, force=False,
          plot_hic=False, balanced=False)),
    ("kmerize -f g.fa -m m.mcool -o out --binning 10kb --ksize 9", dict(binning="10kb", ksize=9)),

    (f"run {INPUTS}",
     dict(fasta="g.fa", kmerus="kmerus", yaml="conf.yaml", output="out", name=None, cells=None,
          workers=None, tmpdir=None, aggregate=False, compress=False, keep_traj=False)),
    (f"run {INPUTS} -N X0100 -n 50 -w 4 -T /scratch -A -C -K",
     dict(name="X0100", cells=50, workers=4, tmpdir="/scratch", aggregate=True, compress=True,
          keep_traj=True)),
    (f"grid {INPUTS}", dict(shard=None, cells=None)),
    (f"grid {INPUTS} --shard 1/3 -n 5", dict(shard=(1, 3), cells=5)),
    (f"scan {INPUTS}", dict(points=None, shard=None)),
    (f"scan {INPUTS} -p 1024 --shard 4/4", dict(points=1024, shard=(4, 4))),
    (f"profile {INPUTS}", dict(yaml="conf.yaml")),

    ("aggregate -s sim", dict(simu="sim", format=None, kmerus=None)),
    ("aggregate -s sim --format png -k km", dict(format="png", kmerus="km")),
    ("compress -s sim", dict(simu="sim", remove=False)),
    ("compress -s sim -r", dict(remove=True)),
    ("extract -b b1", dict(batch=["b1"], keep_tar=False, workers=None)),
    ("extract -b b1 -b b2 --keep-tar -w 4", dict(batch=["b1", "b2"], keep_tar=True, workers=4)),
    ("merge -o out -b b1 -b b2", dict(output="out", batch=["b1", "b2"])),

    ("importance -b batch",
     dict(batch="batch", output=None, workers=None, explain=False, recompute=False)),
    ("calibrate -b batch -N DLC_JS --dlc dlc.tsv --4c2h x.tsv",
     dict(batch="batch", name="DLC_JS", dlc="dlc.tsv", dle=None, stages="all",
          smoothing_dlc=None, sem=False, **{"4c2h": "x.tsv"})),
    ("compare -o out -c c1 -c c2", dict(calib=["c1", "c2"], p_point=5, set="all", donor=None)),
    ("compare -o out -c c1 c2", dict(calib=["c1", "c2"])),
    ("combine -o out -N L_LY -c c1 -c c2",
     dict(name="L_LY", calib=["c1", "c2"], min_common=30, top=10, same_y=False)),
])
def test_what_a_command_receives(line, received):
    args = vars(cli.build_parser().parse_args(line.split()))
    assert {key: args[key] for key in received} == received


@pytest.mark.parametrize("line", [
    "frobnicate",
    "run -f g.fa -k kmerus -o out", "grid -f g.fa -k kmerus -o out", "scan -f g.fa -k kmerus -o out",
    f"run {INPUTS} -n ten",
    f"run {INPUTS} --points 8", f"run {INPUTS} --shard 1/2", f"grid {INPUTS} --points 8",
    f"scan {INPUTS} --poin 8",                                       # no abbreviation
    f"scan {INPUTS} --shard 0/8", f"scan {INPUTS} --shard 9/8",
    *[f"{command} -w 0" for command in (f"run {INPUTS}", "extract -b b1", "importance -b b1")],
    f"grid {INPUTS} --shard 3", f"grid {INPUTS} --shard a/b", f"grid {INPUTS} --shard 1/0",
])
def test_a_wrong_line_is_refused(line, capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(line.split())
    assert exit_.value.code == 2
    assert "error" in capsys.readouterr().err


def test_an_option_means_the_same_in_every_command():
    """-w is the workers everywhere, -N the name...: one short option, one long name, and back."""
    parsers = cli.build_parser()._subparsers._group_actions[0].choices
    shorts, longs = {}, {}
    for parser in parsers.values():
        for option in parser._actions:
            if len(option.option_strings) == 2:
                short, long = option.option_strings
                assert shorts.setdefault(short, long) == long
                assert longs.setdefault(long, short) == short


@pytest.mark.parametrize("line, start", [
    ("--version", "sherpa "), *[(f"{command} --help", "usage") for command in cli.COMMANDS]])
def test_version_and_help(line, start, capsys):
    with pytest.raises(SystemExit) as exit_:
        cli.main(line.split())
    assert not exit_.value.code
    assert capsys.readouterr().out.lower().startswith(start)


# --- scan: points from the yaml, shards, nodes ------------------------------------

def scan_points(monkeypatch, tmp_path, block, options):
    """(points, block, shard, number of shards) that a scan reads from its yaml and its options."""
    monkeypatch.setattr("sherpa.cli.simulate.require", lambda path: None)
    path = tmp_path / "scan.yaml"
    path.write_text(f"{block}\nparameters: {{k_on: [1, 2]}}", encoding="utf-8")
    line = f"scan -f f -k k -o o -N name -y {path} {options}"
    command = Scan(cli.build_parser().parse_args(line.split()))
    command.check()
    return command.points


@pytest.mark.parametrize("block, options, expected", [
    ("scan: {points: 8192}", "", (8192, 0, 1, 1)),
    ("scan: {points: 8192, block: 1}", "", (8192, 1, 1, 1)),
    ("scan: {points: 8192}", "--shard 4/8", (8192, 0, 4, 8)),
    ("scan: {points: 8192, block: 2}", "-p 16", (16, 2, 1, 1)),
])
def test_scan_reads_points_and_block_in_the_yaml(monkeypatch, tmp_path, block, options, expected):
    assert scan_points(monkeypatch, tmp_path, block, options) == expected


@pytest.mark.parametrize("block, options, match", [
    ("", "", "no `scan: points:`"),
    ("scan: {points: 12000}", "", "8192 or 16384"),
    ("scan: {points: 8192}", "--shard 1/6", "4 or 8 shards"),
])
def test_scan_stops_before_writing_anything(monkeypatch, tmp_path, block, options, match):
    with pytest.raises(ValueError, match=match):
        scan_points(monkeypatch, tmp_path, block, options)


@pytest.mark.parametrize("command", ["run", "scan", "grid", "profile"])
def test_a_job_of_several_nodes_is_refused(monkeypatch, command):
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "4")
    with pytest.raises(ValueError, match="nodes=1"):
        _check_one_node(command)


def test_one_node_passes(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_NUM_NODES", raising=False)
    monkeypatch.delenv("SLURM_NNODES", raising=False)
    _check_one_node("run")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    _check_one_node("scan")
