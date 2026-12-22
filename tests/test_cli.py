"""The command line: what each command receives for a given line, as the cluster scripts write it."""

import pytest

import sherpa.cli as cli
from sherpa.cli.simulate import _check_one_node, _scan_block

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
    (f"grid {INPUTS}", dict(job=None, cells=None)),
    (f"grid {INPUTS} --job 1/3 -n 5", dict(job=(1, 3), cells=5)),
    (f"scan {INPUTS}", dict(points=None, job=None)),
    (f"scan {INPUTS} -p 1024 -j 4/4", dict(points=1024, job=(4, 4))),
    (f"profile {INPUTS}", dict(yaml="conf.yaml")),

    ("aggregate -s sim", dict(simu="sim", format="pdf", kmerus=None)),
    ("aggregate -s sim --format png -k km", dict(format="png", kmerus="km")),
    ("compress -s sim", dict(simu="sim", remove=False)),
    ("compress -s sim -r", dict(remove=True)),
    ("extract -b b1", dict(batch=["b1"], keep_tar=False, workers=None)),
    ("extract -b b1 -b b2 --keep-tar -w 4", dict(batch=["b1", "b2"], keep_tar=True, workers=4)),
    ("merge -o out -b b1 -b b2", dict(output="out", batch=["b1", "b2"])),

    ("importance -b batch",
     dict(batch="batch", output=None, workers=None, explain=False, recompute=False)),
    ("calibrate -b batch -N DLC_JS --dlc dlc.tsv --4c2h x.tsv",
     dict(batch="batch", name="DLC_JS", dlc="dlc.tsv", dle=None, exp_4c_2h="x.tsv", stages="all",
          smoothing_dlc=None, sem=False)),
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
    f"run {INPUTS} --points 8", f"run {INPUTS} --job 1/2", f"grid {INPUTS} --points 8",
    f"scan {INPUTS} --poin 8",                                       # no abbreviation
    f"scan {INPUTS} --job 0/8", f"scan {INPUTS} --job 9/8",
    *[f"{command} -w 0" for command in (f"run {INPUTS}", "extract -b b1", "importance -b b1")],
    f"grid {INPUTS} --job 3", f"grid {INPUTS} --job a/b", f"grid {INPUTS} --job 1/0",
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


# --- scan: points from the yaml, jobs, nodes --------------------------------------

def scan_block(tmp_path, block, options):
    """(points, block, first point) that a scan reads from its yaml and its options."""
    path = tmp_path / "scan.yaml"
    path.write_text(f"{block}\nparameters: {{k_on: [1, 2]}}", encoding="utf-8")
    return _scan_block(cli.build_parser().parse_args(f"scan -f f -k k -o o -y {path} {options}".split()))


@pytest.mark.parametrize("block, options, expected", [
    ("scan: {points: 8192}", "", (8192, 0, 0)),
    ("scan: {points: 8192, block: 1}", "", (8192, 1, 8192)),
    ("scan: {points: 8192}", "--job 4/8", (8192, 0, 3072)),
    ("scan: {points: 8192, block: 2}", "-p 16", (16, 2, 32)),
])
def test_scan_reads_points_and_block_in_the_yaml(tmp_path, block, options, expected):
    assert scan_block(tmp_path, block, options) == expected


@pytest.mark.parametrize("block, options, match", [
    ("", "", "no `scan: points:`"),
    ("scan: {points: 12000}", "", "8192 or 16384"),
    ("scan: {points: 8192}", "--job 1/6", "4 or 8 jobs"),
])
def test_scan_stops_before_writing_anything(tmp_path, block, options, match):
    with pytest.raises(ValueError, match=match):
        scan_block(tmp_path, block, options)


@pytest.mark.parametrize("nodes, command, n_jobs, match", [
    ("4", "run", 1, "--nodes=1"),
    ("4", "scan", 1, "one per node"),
    ("4", "grid", 8, "one per node"),
])
def test_several_nodes_need_one_job_per_node(monkeypatch, nodes, command, n_jobs, match):
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", nodes)
    with pytest.raises(ValueError, match=match):
        _check_one_node(command, n_jobs)


def test_one_node_or_one_job_per_node_passes(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_NUM_NODES", raising=False)
    monkeypatch.delenv("SLURM_NNODES", raising=False)
    _check_one_node("run", 1)
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "4")
    _check_one_node("scan", 4)
